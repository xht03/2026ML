#!/usr/bin/env python3
"""在 SimplerEnv WidowX 上评测 OpenVLA（Base / Final）。

单独一个进程运行；初始状态来自 configs/eval_states.json。
用法:
  CUDA_VISIBLE_DEVICES=0 venv_openvla/bin/python scripts/evaluate_openvla.py \
    --model-label base --checkpoint downloads/openvla-7b --split formal
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

# mediapy 通过 PATH 查找 ffmpeg；venv_openvla/bin 里有链接好的二进制
os.environ["PATH"] = (
    str(Path(__file__).resolve().parents[1] / "venv_openvla" / "bin")
    + os.pathsep
    + os.environ.get("PATH", "")
)

os.environ.setdefault("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json")
os.environ.setdefault("VK_DRIVER_FILES", "/etc/vulkan/icd.d/nvidia_icd.json")
os.environ["DISPLAY"] = ""

import numpy as np  # noqa: E402

from simpler_env.utils.env.env_builder import (  # noqa: E402
    build_maniskill2_env,
    get_robot_control_mode,
)
from simpler_env.utils.env.observation_utils import (  # noqa: E402
    get_image_from_maniskill2_obs_dict,
)
from simpler_env.utils.visualization import write_video  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SIMPLER_ROOT = REPO_ROOT / "third_party" / "SimplerEnv"
OFFSET_FIELDS = ("source_xy_offset", "target_xy_offset")


@contextmanager
def episode_environment(task_cfg, episode_cfg, *, obs_mode="rgbd"):
    """Initialize one episode from an explicit layout and optional XY offsets."""
    control_mode = get_robot_control_mode(task_cfg["robot"], "openvla")
    env = build_maniskill2_env(
        task_cfg["env_name"],
        obs_mode=obs_mode,
        robot=task_cfg["robot"],
        sim_freq=task_cfg["sim_freq"],
        control_mode=control_mode,
        control_freq=task_cfg["control_freq"],
        max_episode_steps=task_cfg["max_episode_steps"],
        scene_name=task_cfg["scene_name"],
        camera_cfgs={"add_segmentation": True},
        rgb_overlay_path=str(SIMPLER_ROOT / task_cfg["rgb_overlay_path"]),
    )
    try:
        random.seed(episode_cfg["env_seed"])
        np.random.seed(episode_cfg["env_seed"])
        episode_id = int(episode_cfg["obj_episode_id"])
        if any(key in episode_cfg for key in OFFSET_FIELDS):
            scene = env.unwrapped
            layouts = [np.array(xy, copy=True) for xy in scene._xy_configs]
            layout = (episode_id % (len(layouts) * len(scene._quat_configs))
                      // len(scene._quat_configs))
            for index, key in enumerate(OFFSET_FIELDS):
                if key not in episode_cfg:
                    continue
                if index == 1 and task_cfg["env_name"] == "PutEggplantInBasketScene-v0":
                    raise ValueError("The basket must stay aligned with the rendered overlay")
                offset = np.asarray(episode_cfg[key], dtype=float)
                if offset.shape != (2,) or not np.isfinite(offset).all():
                    raise ValueError(f"Invalid XY offset in {key}: {offset}")
                layouts[layout][index] += offset
            scene._xy_configs = layouts
        obs, _ = env.reset(
            seed=episode_cfg["env_seed"],
            options={
                "robot_init_options": {
                    "init_xy": np.array(
                        [task_cfg["robot_init"]["x"], task_cfg["robot_init"]["y"]]
                    ),
                    "init_rot_quat": np.array(
                        task_cfg["robot_init"]["quat_center"], dtype=np.float64
                    ),
                },
                "obj_init_options": {
                    "episode_id": episode_id
                },
            },
        )
        yield env, obs
    finally:
        env.close()


STAGE_KEYS = ("moved_wrong_obj", "is_src_obj_grasped", "consecutive_grasp", "src_on_target")
TIMING_KEYS = ("first_close", "first_grasp", "first_stable_grasp",
               "max_source_lift_m", "min_source_target_xy_m")


def run_episode(policy, task_cfg, episode_cfg, video_dir: Path | None, *, record=False, diagnostics=False):
    track_timing = record or diagnostics
    stages = dict.fromkeys(STAGE_KEYS, False)
    images, actions, states = [], [], []
    with episode_environment(task_cfg, episode_cfg) as (env, obs):
        instruction = env.unwrapped.get_language_instruction()
        if instruction != task_cfg["instruction"]:
            raise ValueError(f"State config instruction {task_cfg['instruction']!r} != {instruction!r}")
        policy.reset(instruction)
        scene = env.unwrapped
        shifted = any(key in episode_cfg for key in OFFSET_FIELDS)
        if track_timing or shifted:
            source_init = scene.source_obj_pose.p.copy()
            target_init = scene.target_obj_pose.p.copy()
        if track_timing:
            first_close = first_grasp = first_stable_grasp = None
            max_lift = 0.0
            min_target_distance = float(np.linalg.norm(source_init[:2] - target_init[:2]))
        success = False
        steps = 0
        done = truncated = False
        for _ in range(task_cfg["max_episode_steps"]):
            image = get_image_from_maniskill2_obs_dict(env, obs)
            _, action = policy.step(image, instruction)
            control = np.concatenate(
                [action["world_vector"], action["rot_axangle"], action["gripper"]]
            )
            if control.shape != (7,) or not np.all(np.isfinite(control)):
                raise ValueError(f"Invalid policy action: {control}")
            if record:
                from transforms3d.axangles import axangle2mat
                from transforms3d.euler import mat2euler, quat2euler

                pose = env.unwrapped.tcp.pose
                angle = np.linalg.norm(control[3:6])
                rotation = mat2euler(axangle2mat(control[3:6] / angle, angle)) if angle else (0, 0, 0)
                opened = (control[6] + 1) / 2
                actions.append([*control[:3], *rotation, opened])
                gripper_qpos = float(env.unwrapped.agent.robot.get_qpos()[-1])
                states.append([*pose.p, *quat2euler(pose.q), 0, gripper_qpos])
            if record or video_dir is not None:
                images.append(image)
            obs, _, done, truncated, info = env.step(control)
            # Keep task scoring tied to the environment's native success criterion.
            success = bool(info["success"])
            for key in stages:
                stages[key] |= bool(info.get(key, False))
            steps += 1
            if track_timing:
                if first_close is None and control[-1] < 0:
                    first_close = steps
                if first_grasp is None and info.get("is_src_obj_grasped"):
                    first_grasp = steps
                if first_stable_grasp is None and info.get("consecutive_grasp"):
                    first_stable_grasp = steps
                source = scene.source_obj_pose.p
                target = scene.target_obj_pose.p
                max_lift = max(max_lift, float(source[2] - source_init[2]))
                min_target_distance = min(min_target_distance,
                                          float(np.linalg.norm(source[:2] - target[:2])))
            if done or truncated:
                break

        video_path, video_error = "", ""
        if video_dir is not None:
            final_image = get_image_from_maniskill2_obs_dict(env, obs)
            path = (video_dir / task_cfg["short_name"]
                    / f"episode_{episode_cfg['episode']:02d}_{'success' if success else 'failure'}.mp4")
            try:
                write_video(str(path), images + [final_image], fps=task_cfg["control_freq"])
                video_path = str(path)
            except Exception:
                video_error = traceback.format_exc().replace("\n", " | ")

    result = dict(success=success, steps=steps, instruction=instruction,
                  video=video_path, video_error=video_error, **stages)
    if track_timing or shifted:
        result.update(source_init_xyz=source_init.tolist(), target_init_xyz=target_init.tolist())
    if track_timing:
        result.update(first_close=first_close, first_grasp=first_grasp,
                      first_stable_grasp=first_stable_grasp, max_source_lift_m=max_lift,
                      min_source_target_xy_m=min_target_distance)
    if record:
        result["trajectory"] = images, actions, states
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--adapter-path", default=None,
                        help="LoRA adapter 目录；Base 评测时不传")
    parser.add_argument("--norm-stats", default=None,
                        help="Final 评测时传入训练 run_dir 下的 dataset_statistics.json")
    parser.add_argument("--unnorm-key", default="bridge_orig")
    parser.add_argument("--action-scale", type=float, default=1.0)
    parser.add_argument("--invert-gripper", action="store_true")
    parser.add_argument("--no-preresize", action="store_true")
    parser.add_argument("--blur-sigma", type=float, default=0.0)
    parser.add_argument("--split", default="formal", choices=["formal", "dev"])
    parser.add_argument(
        "--tasks",
        default="widowx_spoon_on_towel,widowx_put_eggplant_in_basket",
    )
    parser.add_argument("--config", default="configs/eval_states.json")
    parser.add_argument("--episodes-csv", default="results/dev/episodes.csv")
    parser.add_argument("--summary-csv", default="results/dev/results.csv")
    parser.add_argument("--video-dir", default="results/dev/videos")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--stage-timing", action="store_true", help="Log first close, grasp, and stable grasp")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    sim = cfg["simpler_env"]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error("--max-episodes must be positive")
    video_dir = None if args.no_video else Path(args.video_dir) / args.model_label
    episodes_csv = Path(args.episodes_csv)
    episodes_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not episodes_csv.exists() or episodes_csv.stat().st_size == 0
    fields = [
        "model", "task", "episode", "obj_episode_id", "env_seed", "model_seed",
        "success", "steps", "instruction", "error", "video", *STAGE_KEYS, "video_error",
    ]
    if args.stage_timing or any(any(key in ep for key in OFFSET_FIELDS)
           for task in tasks for ep in cfg["tasks"][task][f"{args.split}_episodes"]):
        fields.extend([*OFFSET_FIELDS, "source_init_xyz", "target_init_xyz"])
    if args.stage_timing:
        fields.extend(TIMING_KEYS)
    if not write_header:
        with episodes_csv.open(newline="", encoding="utf-8") as f:
            if next(csv.reader(f)) != fields:
                parser.error("Use a new --episodes-csv for the expanded diagnostic fields")
        with episodes_csv.open(newline="", encoding="utf-8") as f:
            if any(row["model"] == args.model_label and row["task"] in tasks
                   for row in csv.DictReader(f)):
                parser.error("This model/task already has rows. Use new output paths for a rerun.")

    import torch
    from openvla_policy import OpenVLAInference

    print(f"[{args.model_label}] loading OpenVLA {args.checkpoint} ...", flush=True)
    policy = OpenVLAInference(
        saved_model_path=args.checkpoint,
        policy_setup="widowx_bridge",
        unnorm_key=args.unnorm_key,
        action_scale=args.action_scale,
        adapter_path=args.adapter_path,
        norm_stats_path=args.norm_stats,
        invert_gripper=args.invert_gripper,
        pre_resize=not args.no_preresize,
        blur_sigma=args.blur_sigma,
        device=args.device,
    )

    summary = []
    with open(episodes_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()

        for task_name in tasks:
            task_cfg = dict(cfg["tasks"][task_name])
            task_cfg.update(
                {
                    "short_name": task_name.replace("widowx_", ""),
                    "control_freq": sim["control_freq"],
                    "sim_freq": sim["sim_freq"],
                }
            )
            episodes = task_cfg[f"{args.split}_episodes"]
            if args.max_episodes:
                episodes = episodes[: args.max_episodes]

            successes = 0
            for ep in episodes:
                t0 = time.time()
                error = ""
                torch.manual_seed(ep["model_seed"])
                try:
                    result = run_episode(policy, task_cfg, ep, video_dir, diagnostics=args.stage_timing)
                except Exception:
                    error = traceback.format_exc().replace("\n", " | ")
                    print(f"[ERROR] {task_name} ep {ep['episode']}: {error}", flush=True)
                    result = dict(success=False, steps=0, instruction=task_cfg["instruction"])
                successes += int(result["success"])
                writer.writerow({
                    **ep, **result, "success": int(result["success"]),
                    "model": args.model_label, "task": task_name, "error": error,
                })
                f.flush()
                print(
                    f"[{args.model_label}] {task_name} ep {ep['episode']:02d} "
                    f"success={result['success']} steps={result['steps']} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            summary.append((task_name, successes, len(episodes)))

    print("\n=== summary ===")
    for task_name, successes, n in summary:
        print(f"{task_name}: {successes}/{n} = {100*successes/n:.1f}%")
    if len(summary) == 2:
        score = 100 * sum(s / n for _, s, n in summary) / len(summary)
        print(f"B-SimplerScore: {score:.1f}")

    summary_path = Path(args.summary_csv)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_summary_header = not summary_path.exists()
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_summary_header:
            writer.writerow(["model", "task", "successes", "episodes", "success_rate"])
        for task_name, successes, n in summary:
            writer.writerow(
                [args.model_label, task_name, successes, n, f"{successes/n:.4f}"]
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
