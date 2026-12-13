"""Collect strictly isolated simulation trajectories in X-VLA ee6d base-pose format."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import evaluate_openvla as shared
from xvla_utils import (
    EGGPLANT,
    GRIPPER_THRESHOLDS,
    SPOON,
    obs_to_base_tcp_pose,
    quat_wxyz_to_xvla_rot6d,
    xvla_environment,
)


def collect_forbidden_seeds(*paths: Path) -> set[int]:
    seeds: set[int] = set()
    for p in paths:
        if not p.exists():
            continue
        cfg = json.loads(p.read_text(encoding="utf-8"))
        for tc in cfg.get("tasks", {}).values():
            for split_key in ("formal_episodes", "dev_episodes"):
                for ep in tc.get(split_key, []):
                    if "env_seed" in ep:
                        seeds.add(int(ep["env_seed"]))
    return seeds


def generate_train_states(task: str, max_attempts: int, seed_base: int, forbidden: set[int]) -> list[dict]:
    rng = random.Random(seed_base + 777)
    states = []
    for idx in range(max_attempts):
        env_seed = seed_base + idx
        if env_seed in forbidden:
            raise RuntimeError(f"Training seed {env_seed} collides with dev/formal eval seeds!")
        st = {
            "episode": idx,
            "obj_episode_id": idx % 24,
            "env_seed": env_seed,
            "model_seed": idx,
            "source_xy_offset": [round(rng.uniform(-0.01, 0.01), 6), round(rng.uniform(-0.01, 0.01), 6)],
        }
        if task == SPOON:
            st["target_xy_offset"] = [round(rng.uniform(-0.01, 0.01), 6), round(rng.uniform(-0.01, 0.01), 6)]
        states.append(st)
    return states


def save_trajectory(traj_dir: Path, frames: list[np.ndarray], tcp_p: np.ndarray,
                    rot6d: np.ndarray, grip_cmd: np.ndarray, meta: dict):
    fdir = traj_dir / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(frames):
        Image.fromarray(img).save(fdir / f"{i:04d}.png", compress_level=1)
    np.savez_compressed(
        traj_dir / "states.npz",
        tcp_rel_p=tcp_p.astype(np.float32),
        rot6d=rot6d.astype(np.float32),
        gripper_cmd=grip_cmd.astype(np.float32),
    )
    (traj_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=[SPOON, EGGPLANT])
    p.add_argument("--teacher", required=True, choices=["openvla_v8", "xvla_base"])
    p.add_argument("--target-success", type=int, required=True)
    p.add_argument("--max-attempts", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    formal_cfg_path = Path("results/course-pure-v8-20261212/eval_states.json")
    dev_cfg_path = Path("results/course-xvla-dev/development_states.json")
    forbidden = collect_forbidden_seeds(formal_cfg_path, dev_cfg_path)

    base_cfg = json.loads(formal_cfg_path.read_text(encoding="utf-8"))
    task_cfg = base_cfg["tasks"][args.task]
    settings = {**task_cfg, **{k: base_cfg["simpler_env"][k] for k in ("sim_freq", "control_freq")}}

    seed_base = 26200000 if args.task == SPOON else 26201000
    train_states = generate_train_states(args.task, args.max_attempts, seed_base, forbidden)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.teacher == "openvla_v8":
        from openvla_policy import OpenVLAInference

        adapter = Path("results/course-pure-v8-20261212/final.adapter").read_text().strip()
        policy = OpenVLAInference(
            saved_model_path="downloads/openvla-7b",
            unnorm_key="bridge_orig",
            policy_setup="widowx_bridge",
            action_scale=1.0,
            adapter_path=adapter,
            blur_sigma=1.5,
            device=args.device,
        )
        teacher_desc = {"model": "openvla/openvla-7b", "adapter": adapter, "blur_sigma": 1.5}
    else:
        from xvla_utils import XvlaPolicy

        ckpt = str(Path.home() / "MLwork/downloads/xvla-widowx")
        policy = XvlaPolicy(ckpt, device=args.device)
        teacher_desc = {"model": "2toINF/X-VLA-WidowX", "revision": "8d7ea1aaa948665d44129a3ff488629b955fc0f9"}

    attempts = []
    retained = []
    t_start = time.monotonic()

    for st in train_states:
        if len(retained) >= args.target_success:
            break
        t0 = time.monotonic()
        torch.manual_seed(st["model_seed"])
        torch.cuda.manual_seed_all(st["model_seed"])
        ep_num = st["episode"]

        env_ctx = (
            shared.episode_environment(settings, st)
            if args.teacher == "openvla_v8"
            else xvla_environment(settings, st)
        )
        with env_ctx as (env, obs):
            instr = env.unwrapped.get_language_instruction()
            if args.teacher == "openvla_v8":
                policy.reset(instr)
            else:
                policy.reset(obs, instr, GRIPPER_THRESHOLDS[args.task])

            frames: list[np.ndarray] = []
            tcp_ps: list[np.ndarray] = []
            rot6ds: list[np.ndarray] = []
            grip_cmds: list[float] = []

            pose0 = obs_to_base_tcp_pose(obs)
            prev_r6 = quat_wxyz_to_xvla_rot6d(pose0.q, None)
            frames.append(shared.get_image_from_maniskill2_obs_dict(env, obs).copy())
            tcp_ps.append(pose0.p.copy())
            rot6ds.append(prev_r6.copy())

            success = False
            steps = 0
            for _ in range(settings["max_episode_steps"]):
                rgb = frames[-1]
                if args.teacher == "openvla_v8":
                    _, act_dict = policy.step(rgb, instr)
                    control = np.concatenate(
                        [act_dict["world_vector"], act_dict["rot_axangle"], act_dict["gripper"]]
                    )
                else:
                    control, _ = policy.step(rgb)

                grip_val = 1.0 if float(control[-1]) < 0.0 else 0.0
                grip_cmds.append(grip_val)

                obs, _, done, truncated, info = env.step(control)
                steps += 1
                pose_t = obs_to_base_tcp_pose(obs)
                prev_r6 = quat_wxyz_to_xvla_rot6d(pose_t.q, prev_r6)
                frames.append(shared.get_image_from_maniskill2_obs_dict(env, obs).copy())
                tcp_ps.append(pose_t.p.copy())
                rot6ds.append(prev_r6.copy())

                success = bool(info["success"])
                if done or truncated:
                    break

        elapsed = round(time.monotonic() - t0, 2)
        rec = {
            "attempt_idx": ep_num,
            "obj_episode_id": st["obj_episode_id"],
            "env_seed": st["env_seed"],
            "success": success,
            "steps": steps,
            "elapsed_s": elapsed,
        }
        attempts.append(rec)

        if success and steps >= 10:
            traj_id = f"traj_{len(retained):03d}"
            traj_dir = args.output_dir / traj_id
            meta = {
                "traj_id": traj_id,
                "task": args.task,
                "instruction": instr,
                "teacher": teacher_desc,
                "state": st,
                "steps": steps,
                "num_frames": len(frames),
                "final_gripper_cmd": grip_cmds[-1],
            }
            save_trajectory(
                traj_dir,
                frames,
                np.stack(tcp_ps, axis=0),
                np.stack(rot6ds, axis=0),
                np.asarray(grip_cmds, dtype=np.float32),
                meta,
            )
            retained.append({"traj_id": traj_id, "steps": steps, "state": st})
            print(
                f"[{args.task}] attempt {ep_num:02d} -> SUCCESS ({len(retained)}/{args.target_success}) "
                f"steps={steps} ({elapsed}s)",
                flush=True,
            )
        else:
            print(
                f"[{args.task}] attempt {ep_num:02d} -> failure steps={steps} ({elapsed}s)",
                flush=True,
            )

    n_ret = len(retained)
    n_val = max(1, int(round(n_ret * args.val_ratio)))
    split_rng = random.Random(20261213 + (0 if args.task == SPOON else 1))
    indices = list(range(n_ret))
    split_rng.shuffle(indices)
    val_set = set(indices[:n_val])
    train_ids = [retained[i]["traj_id"] for i in range(n_ret) if i not in val_set]
    val_ids = [retained[i]["traj_id"] for i in range(n_ret) if i in val_set]

    n_att = len(attempts)
    n_suc = sum(1 for a in attempts if a["success"])
    summary = {
        "task": args.task,
        "teacher": teacher_desc,
        "seed_range": [seed_base, seed_base + args.max_attempts - 1],
        "isolated_from": [str(formal_cfg_path), str(dev_cfg_path)],
        "attempted_episodes": n_att,
        "successful_episodes": n_suc,
        "collection_success_rate": round(n_suc / max(1, n_att), 4),
        "retained_trajectories": n_ret,
        "retained_success_trajectories": n_ret,
        "retained_failure_trajectories": 0,
        "discarded_trajectories": n_att - n_ret,
        "total_transition_steps": sum(r["steps"] for r in retained),
        "train_trajectories": train_ids,
        "val_trajectories": val_ids,
        "elapsed_total_s": round(time.monotonic() - t_start, 1),
        "attempts": attempts,
    }
    (args.output_dir / "collection_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    pct = summary["collection_success_rate"] * 100.0
    print(
        f"[{args.task}] DONE: retained={n_ret}/{n_att} ({pct:.1f}%) "
        f"train={len(train_ids)} val={len(val_ids)} total_time={summary['elapsed_total_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
