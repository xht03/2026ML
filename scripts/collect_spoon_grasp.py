#!/usr/bin/env python3
"""Collect one successful early correction per failed OpenVLA roll-in."""

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from collect_spoon_rescues import TASK, control_for, observe, rescue
from collect_sim_demos import make_policy
from evaluate_openvla import episode_environment


def read_rows(path):
    if not path.is_file():
        return {}
    rows = (json.loads(line) for line in path.read_text().split("\n")[:-1])
    return {row["state"]["episode"]: row for row in rows}


def rollin(policy, cfg, state, position_focus=False):
    import torch

    torch.manual_seed(state["model_seed"])
    path, poses, grasps = [], [], []
    first_close = first_stable = None
    with episode_environment(cfg, state) as (env, obs):
        instruction = env.unwrapped.get_language_instruction()
        policy.reset(instruction)
        poses.append(observe(env))
        grasps.append(False)
        for step in range(1, cfg["max_episode_steps"] + 1):
            _, action = control_for(policy, env, obs, instruction)
            obs, _, done, truncated, info = env.step(action)
            path.append(action.tolist())
            poses.append(observe(env))
            grasps.append(bool(info["is_src_obj_grasped"]))
            if first_close is None and action[-1] < 0:
                first_close = step
            if first_stable is None and info["consecutive_grasp"]:
                first_stable = step
            if done or truncated:
                break

    def branch(step, phase):
        return dict(step=step, reason=phase, prefix=path[:step], pose=poses[step], grasp=grasps[step])

    if info["success"]:
        handoff = None
    elif position_focus:
        # A teacher takes over before the student's first missed closure. Give it
        # the full approach when the student is still far from the spoon.
        last = min(12, len(path) - 1, max(0, first_close - 4) if first_close is not None else 12)
        distances = [float(np.linalg.norm(np.subtract(pose["tcp"], pose["source"])))
                     for pose in poses[:last+1]]
        closest = min(range(len(distances)), key=distances.__getitem__)
        step = closest if distances[closest] < .07 else 0
        handoff = branch(step,"align_position")
    elif first_stable is not None and first_stable <= 30:
        handoff = branch(first_stable, "carry")
    elif first_close is not None and first_close <= 24:
        handoff = branch(max(0, first_close - 4), "before_close")
    else:
        def approach_score(i):
            return np.linalg.norm(np.subtract(poses[i]["tcp"], poses[i]["source"])) + .002 * i

        handoff = branch(min(range(min(5, len(path) - 1), min(len(path), 22)), key=approach_score), "align")
    return dict(state=state, first_close=first_close, first_stable=first_stable,
                student_success=bool(info["success"]), steps=len(path), instruction=instruction,
                handoff=handoff, reset=branch(0, "reset_approach"))


def wait_for_rollin(path, episode):
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        if row := read_rows(path).get(episode):
            return row
        time.sleep(3)
    raise TimeoutError(f"Timed out waiting for student episode {episode}")


def teacher_attempt(policy, seed_policy, cfg, row, output, teacher, branch, seed_offset, first_stable_by=None):
    seed_policy(row["state"]["env_seed"] + seed_offset)
    attempt = dict(row, handoff=row[branch])
    trial = row[branch]
    result = rescue(policy, cfg, attempt, output, prime_history=teacher == "octo" and trial["step"] > 0,
                    require_stable=True, first_stable_by=first_stable_by)
    return dict(result, teacher=teacher, branch=branch, branch_step=trial["step"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=("student", "bridge", "octo-a", "octo-b"))
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--position-focus", action="store_true")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    traces = args.output / "traces"
    traces.mkdir(exist_ok=True)
    path = args.output / f"{args.role}.jsonl"
    lock = path.with_suffix(".lock")
    with lock.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, path, traces)


def run(args, path, traces):
    setup = json.loads(Path("configs/eval_states.json").read_text())
    cfg = dict(setup["tasks"][TASK], **{k: setup["simpler_env"][k] for k in ("control_freq", "sim_freq")})
    plan = json.loads(args.plan.read_text())[TASK][:args.limit]
    is_octo = args.role.startswith("octo")
    policy, seed_policy = make_policy(argparse.Namespace(
        teacher="octo-small" if is_octo else "openvla",
        checkpoint=Path("third_party/octo_weights" if is_octo else "downloads/openvla-7b"),
        adapter_path=str(args.adapter) if args.adapter else None,
        norm_stats=None, blur_sigma=1.5, device="cuda:0",
    ))
    completed = read_rows(path)
    first_stable_by = 34 if args.position_focus else None
    shard = {"bridge":0, "octo-a":1, "octo-b":2}
    with path.open("a", encoding="utf-8", buffering=1) as journal:
        for state in plan:
            index = state["episode"]
            if index in completed or (args.role != "student" and index % 3 != shard[args.role]):
                continue
            if args.role == "student":
                row = rollin(policy, cfg, state, args.position_focus)
                journal.write(json.dumps(row) + "\n")
                print(index, state["obj_episode_id"], row["student_success"], row["first_close"],
                      row["first_stable"], (row["handoff"] or {}).get("reason"),
                      (row["handoff"] or {}).get("step"), flush=True)
                continue

            student = wait_for_rollin(path.parent / "student.jsonl", index)
            if student["state"] != state:
                raise ValueError(f"Expected a matched student initial state for {index}")
            record = dict(state=state, attempts=[])
            if not student["student_success"]:
                clip = traces / f"spoon-{index:03d}.npz"
                if is_octo:
                    result = teacher_attempt(policy, seed_policy, cfg, student, clip, "octo", "handoff", 0, first_stable_by)
                else:
                    with policy.vla.disable_adapter():
                        result = teacher_attempt(policy, seed_policy, cfg, student, clip, "base", "handoff", 0, first_stable_by)
                record["attempts"].append(result)
                if not result["trajectory"]:
                    teacher = "octo" if is_octo else "v3"
                    record["attempts"].append(
                        teacher_attempt(policy, seed_policy, cfg, student, clip, teacher, "reset", 709, first_stable_by))
            journal.write(json.dumps(record) + "\n")
            print(index, state["obj_episode_id"], student["student_success"],
                  [(a["teacher"], a["branch"], a["success"], a.get("first_stable_step"))
                   for a in record["attempts"]], flush=True)


if __name__ == "__main__":
    main()
