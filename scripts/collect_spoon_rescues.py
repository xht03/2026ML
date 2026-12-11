#!/usr/bin/env python3
"""Branch matched teacher rollouts from failures on independent training states."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import cv2
import numpy as np
from transforms3d.axangles import axangle2mat
from transforms3d.euler import mat2euler, quat2euler

from collect_sim_demos import make_policy
from evaluate_openvla import episode_environment, get_image_from_maniskill2_obs_dict

TASK = "widowx_spoon_on_towel"


def observe(env):
    scene = env.unwrapped
    return dict(tcp=scene.tcp.pose.p.tolist(),
                source=scene.source_obj_pose.p.tolist(),
                target=scene.target_obj_pose.p.tolist())


def control_for(policy, env, obs, instruction):
    image = get_image_from_maniskill2_obs_dict(env, obs)
    _, act = policy.step(image, instruction)
    control = np.concatenate([act["world_vector"], act["rot_axangle"], act["gripper"]])
    if control.shape != (7,) or not np.isfinite(control).all():
        raise ValueError(f"Invalid action {control}")
    return image, control


def stall(history, carrying, step):
    if len(history) < 6 or step > 38:
        return ""
    before, current = history[-6], history[-1]
    t, s, g = map(np.asarray, (current["tcp"], current["source"], current["target"]))
    gap = np.linalg.norm(s[:2] - g[:2])
    previous_gap = np.linalg.norm(np.subtract(before["source"][:2], before["target"][:2]))
    if carrying and gap > .088 and previous_gap - gap < .012:
        return "carry"
    if (not carrying and step >= 24 and np.linalg.norm(t[:2] - s[:2]) < .043
            and abs(t[2] - s[2]) < .033
            and np.linalg.norm(t - before["tcp"]) < .013 and gap > .088):
        return "approach"
    return ""


def rollin(policy, cfg, state, early=False):
    import torch

    torch.manual_seed(state["model_seed"])
    path = []
    history = []
    handoff = None
    approach = []
    with episode_environment(cfg, state) as (env, obs):
        instruction = env.unwrapped.get_language_instruction()
        policy.reset(instruction)
        for step in range(1, cfg["max_episode_steps"] + 1):
            _, control = control_for(policy, env, obs, instruction)
            obs, _, done, truncated, info = env.step(control)
            path.append(control.tolist())
            pose = observe(env)
            history.append(pose)
            if early and 8 <= step <= 34 and not (done or truncated):
                grasp = bool(info["is_src_obj_grasped"])
                tcp, source = map(np.asarray, (pose["tcp"], pose["source"]))
                distance = np.linalg.norm(tcp - source)
                if step <= 20 or distance < .10:
                    # Prefer contact or a nearby close command. Favor earlier poses
                    # within a few millimeters to preserve the teacher's horizon.
                    rank = (not grasp, bool(control[-1] > 0), distance + step * .0012)
                    approach.append((rank, dict(reason="early_contact" if grasp else "pregrasp",
                                                prefix=list(path), pose=pose, grasp=grasp, step=step)))
            if handoff is None and not (done or truncated):
                carrying = bool(info["consecutive_grasp"])
                reason = stall(history, carrying, step)
                if reason == "approach" and info["is_src_obj_grasped"]:
                    reason = ""
                if reason:
                    handoff = dict(reason=reason, prefix=list(path), pose=pose,
                                   grasp=bool(info["is_src_obj_grasped"]), step=step)
            if done or truncated:
                break
    if early and not info["success"] and approach:
        candidate = min(approach, key=lambda option: option[0])[1]
        if handoff is None or (handoff["reason"] == "approach" and candidate["grasp"]):
            handoff = candidate
    return dict(state=state, student_success=bool(info["success"]), steps=step,
                instruction=instruction, handoff=handoff)


def preclose_handoff(cfg, row):
    """Recover an earlier matched state without rerunning the student policy."""
    trial = row["handoff"]
    branch = max(5, trial["step"] - 6)
    if branch >= trial["step"]:
        return row
    with episode_environment(cfg, row["state"]) as (env, _):
        for step, command in enumerate(trial["prefix"], start=1):
            _, _, done, truncated, info = env.step(np.asarray(command))
            if done or truncated:
                raise ValueError("Student prefix ended before the nominal handoff")
            if step == branch:
                earlier = dict(reason="preclose", prefix=trial["prefix"][:branch], pose=observe(env),
                               grasp=bool(info["is_src_obj_grasped"]), step=branch)
        actual = observe(env)
        error = max(np.linalg.norm(np.subtract(actual[key], value)) for key, value in trial["pose"].items())
        if error > .0015 or trial["grasp"] != bool(info["is_src_obj_grasped"]):
            raise ValueError(f"Original replay failed at episode {row['state']['episode']}: {error}")
    return dict(row, handoff=earlier)


def rescue(policy, cfg, row, clip_path, teacher_prompt=None, prime_history=False,
           require_stable=False, first_stable_by=None):
    trial = row["handoff"]
    images, actions, states = [], [], []
    with episode_environment(cfg, row["state"]) as (env, obs):
        instruction = env.unwrapped.get_language_instruction()
        if instruction != row["instruction"]:
            raise ValueError("Task instruction changed")
        prompt = teacher_prompt or instruction
        policy.reset(prompt)
        info = dict(is_src_obj_grasped=False, consecutive_grasp=False)
        for index, control in enumerate(trial["prefix"]):
            if prime_history and index >= trial["step"] - (policy.horizon - 1):
                previous_image = get_image_from_maniskill2_obs_dict(env, obs)
                policy._add_image_to_history(policy._resize_image(previous_image))
            obs, _, done, truncated, info = env.step(np.asarray(control))
            if done or truncated:
                raise ValueError("Replay terminated before the intervention")
        observed = observe(env)
        error = max(np.linalg.norm(np.subtract(observed[key], value))
                    for key, value in trial["pose"].items())
        if error > .0015 or trial["grasp"] != bool(info["is_src_obj_grasped"]):
            return dict(success=False, reason="handoff_replay_mismatch",
                        replay_error_m=error, steps=0, trajectory="")
        saw_grasp = bool(info["is_src_obj_grasped"])
        first_stable = 0 if info["consecutive_grasp"] else None
        source_before = observed["source"][2]
        peak_lift = 0.0
        for _ in range(cfg["max_episode_steps"] - trial["step"]):
            image, control = control_for(policy, env, obs, prompt)
            resized = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
            images.append(cv2.GaussianBlur(resized, (0, 0), 1.5))
            angle = np.linalg.norm(control[3:6])
            euler = mat2euler(axangle2mat(control[3:6] / angle, angle)) if angle else (0., 0., 0.)
            actions.append([*control[:3], *euler, (control[-1] + 1) / 2])
            robot = env.unwrapped
            pose = robot.tcp.pose
            states.append([*pose.p, *quat2euler(pose.q), 0., robot.agent.robot.get_qpos()[-1]])
            obs, _, done, truncated, info = env.step(control)
            saw_grasp |= bool(info["is_src_obj_grasped"])
            if first_stable is None and info["consecutive_grasp"]:
                first_stable = len(actions)
            peak_lift = max(peak_lift, float(env.unwrapped.source_obj_pose.p[2] - source_before))
            if done or truncated:
                break
        observe_at_end = observe(env)
    early = first_stable_by is None or (first_stable is not None and trial["step"] + first_stable <= first_stable_by)
    good = bool(info["success"] and saw_grasp and early and (not require_stable or first_stable is not None))
    if good:
        temporary = clip_path.with_suffix(".tmp")
        with temporary.open("wb") as f:
            np.savez_compressed(f, images=np.stack(images), actions=np.asarray(actions, dtype=np.float32),
                                states=np.asarray(states, dtype=np.float32))
        temporary.replace(clip_path)
    return dict(success=bool(info["success"]), saw_grasp=saw_grasp, replay_error_m=error,
                steps=len(actions), trajectory=str(clip_path) if good else "",
                reason=trial["reason"], final_pose=observe_at_end, teacher_prompt=prompt,
                primed_history=prime_history, first_stable_step=first_stable,
                peak_lift_m=peak_lift)


def main():
    run = argparse.ArgumentParser(description=__doc__)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--limit", type=int, required=True)
    run.add_argument("--mode", choices=["openvla", "octo", "base-detailed", "base-preclose", "octo-history"], required=True)
    run.add_argument("--student-adapter")
    run.add_argument("--early-handoff", action="store_true")
    run.add_argument("--skip", type=int, default=0)
    args = run.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "traces").mkdir(exist_ok=True)
    setup = json.loads(Path("configs/eval_states.json").read_text())
    cfg = dict(setup["tasks"][TASK], **{k:setup["simpler_env"][k] for k in ("control_freq", "sim_freq")})
    plan = json.loads(args.plan.read_text())[TASK][args.skip:args.limit]
    journal = "rollin" if args.mode == "openvla" else args.mode
    record_path = args.output / f"{journal}.jsonl"
    complete = set()
    if record_path.exists():
        complete = {json.loads(line)["state"]["episode"] for line in record_path.read_text().splitlines()}

    is_octo = args.mode.startswith("octo")
    teacher = "octo-small" if is_octo else "openvla"
    checkpoint = "third_party/octo_weights" if is_octo else "downloads/openvla-7b"
    policy, seed_policy = make_policy(argparse.Namespace(
        teacher=teacher, checkpoint=Path(checkpoint), adapter_path=args.student_adapter,
        norm_stats=None, blur_sigma=1.5, device="cuda:0",
    ))
    with record_path.open("a", encoding="utf-8", buffering=1) as log:
        for state in plan:
            i = state["episode"]
            if i in complete:
                continue
            if args.mode == "openvla":
                row = rollin(policy, cfg, state, args.early_handoff)
                if row["handoff"] and not row["student_success"]:
                    with policy.vla.disable_adapter():
                        row["base"] = rescue(policy, cfg, row, args.output / "traces" / f"base-{i:03d}.npz")
                log.write(json.dumps(row) + "\n")
                print(f"{i:02} layout={state['obj_episode_id']} student={row['student_success']} "
                      f"handoff={row['handoff']['reason'] if row['handoff'] else '-'} "
                      f"base={row.get('base',{}).get('success','-')}", flush=True)
                continue

            prefix_file = args.output / "rollin.jsonl"
            row = None
            for _ in range(360):
                if prefix_file.exists():
                    for line in prefix_file.read_text().split("\n")[:-1]:
                        candidate = json.loads(line)
                        if candidate["state"]["episode"] == i:
                            row = candidate
                            break
                if row is not None:
                    break
                time.sleep(10)
            if row is None:
                raise RuntimeError(f"Student replay {i} was not produced")
            record = dict(state=state, instruction=row["instruction"], student_success=row["student_success"])
            if row["handoff"] and not row["student_success"]:
                seed_policy(state["env_seed"])
                prompt = "place the blue spoon on the orange cloth" if args.mode == "base-detailed" else None
                clip = args.output / "traces" / f"{args.mode}-{i:03d}.npz"
                branch = preclose_handoff(cfg, row) if args.mode == "base-preclose" else row
                record[args.mode] = rescue(policy, cfg, branch, clip, teacher_prompt=prompt,
                                           prime_history=args.mode == "octo-history")
                record[args.mode]["branch_step"] = branch["handoff"]["step"]
            log.write(json.dumps(record) + "\n")
            result = record.get(args.mode, {}).get("success", "-")
            print(f"{i:02} layout={state['obj_episode_id']} {args.mode}={result}", flush=True)


if __name__ == "__main__":
    main()
