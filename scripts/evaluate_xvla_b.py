"""Independent-process B-class SimplerEnv evaluator for X-VLA-WidowX (Base and LoRA Final)."""
from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from simpler_env.utils.visualization import write_video

import evaluate_openvla as shared
from xvla_utils import GRIPPER_THRESHOLDS, XvlaPolicy, xvla_environment


def run_episode(policy: XvlaPolicy, task: str, settings: dict, state: dict, video_dir: Path | None) -> dict:
    started = time.monotonic()
    error_msg = ""
    video_path = ""
    success = False
    steps = 0
    first_close = first_grasp = first_stable = None
    max_lift = 0.0
    stages = {k: False for k in ("moved_correct_obj", "is_src_obj_grasped", "consecutive_grasp", "src_on_target")}

    try:
        with xvla_environment(settings, state) as (env, obs):
            instruction = env.unwrapped.get_language_instruction()
            if instruction != settings["instruction"]:
                raise RuntimeError(f"Instruction mismatch: {instruction!r} != {settings['instruction']!r}")
            scene = env.unwrapped
            src0 = scene.source_obj_pose.p.copy()
            torch.manual_seed(int(state["model_seed"]))
            torch.cuda.manual_seed_all(int(state["model_seed"]))
            policy.reset(obs, instruction, GRIPPER_THRESHOLDS[task])

            images = []
            for step in range(1, int(settings["max_episode_steps"]) + 1):
                rgb = shared.get_image_from_maniskill2_obs_dict(env, obs)
                if video_dir is not None:
                    images.append(rgb.copy())
                action, _ = policy.step(rgb)
                if first_close is None and action[-1] < 0:
                    first_close = step
                obs, _, done, truncated, info = env.step(action)
                steps = step
                success = bool(info["success"])
                for k in stages:
                    stages[k] |= bool(info.get(k, False))
                if first_grasp is None and info.get("is_src_obj_grasped"):
                    first_grasp = step
                if first_stable is None and info.get("consecutive_grasp"):
                    first_stable = step
                max_lift = max(max_lift, float(scene.source_obj_pose.p[2] - src0[2]))
                if done or truncated:
                    break

            if video_dir is not None:
                final_rgb = shared.get_image_from_maniskill2_obs_dict(env, obs)
                vpath = (
                    video_dir
                    / settings.get("short_name", task.replace("widowx_", ""))
                    / f"episode_{int(state['episode']):02d}_{'success' if success else 'failure'}.mp4"
                )
                vpath.parent.mkdir(parents=True, exist_ok=True)
                write_video(str(vpath), images + [final_rgb], fps=int(settings["control_freq"]))
                video_path = str(vpath)
    except Exception:
        error_msg = traceback.format_exc().replace("\n", " | ")

    return {
        "task": task,
        "episode": int(state["episode"]),
        "obj_episode_id": int(state["obj_episode_id"]),
        "env_seed": int(state["env_seed"]),
        "model_seed": int(state["model_seed"]),
        "success": success,
        "steps": steps,
        "first_close": first_close if first_close is not None else "",
        "first_grasp": first_grasp if first_grasp is not None else "",
        "first_stable_grasp": first_stable if first_stable is not None else "",
        "max_source_lift_m": round(max_lift, 5),
        "moved_correct_obj": stages["moved_correct_obj"],
        "is_src_obj_grasped": stages["is_src_obj_grasped"],
        "consecutive_grasp": stages["consecutive_grasp"],
        "src_on_target": stages["src_on_target"],
        "policy_requests": policy.requests,
        "elapsed_s": round(time.monotonic() - started, 3),
        "video": video_path,
        "error": error_msg,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-label", required=True)
    p.add_argument("--checkpoint", default=str(Path.home() / "MLwork/downloads/xvla-widowx"))
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tasks", default="widowx_spoon_on_towel,widowx_put_eggplant_in_basket")
    p.add_argument("--denoising-steps", type=int, default=10)
    p.add_argument("--action-horizon", type=int, default=None)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sim = cfg["simpler_env"]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = None if args.no_video else (args.output_dir / "videos")

    policy = XvlaPolicy(
        checkpoint=args.checkpoint,
        device=args.device,
        adapter_path=args.adapter_path,
        denoising_steps=args.denoising_steps,
        action_horizon=args.action_horizon,
    )

    ep_rows = []
    summary_rows = []
    for task in tasks:
        task_cfg = cfg["tasks"][task]
        settings = {**task_cfg, "sim_freq": sim["sim_freq"], "control_freq": sim["control_freq"]}
        episodes = task_cfg["formal_episodes"]
        n_suc = 0
        suc_steps = []
        for state in episodes:
            rec = run_episode(policy, task, settings, state, video_dir)
            rec["model"] = args.model_label
            ep_rows.append(rec)
            if rec["success"]:
                n_suc += 1
                suc_steps.append(rec["steps"])
            print(
                f"[{args.model_label}] {task} ep={rec['episode']:02d} obj={rec['obj_episode_id']:02d} "
                f"success={rec['success']} steps={rec['steps']} lift={rec['max_source_lift_m']:.3f}m ({rec['elapsed_s']}s)",
                flush=True,
            )
        rate = 100.0 * n_suc / max(1, len(episodes))
        avg_s = round(float(np.mean(suc_steps)), 2) if suc_steps else ""
        summary_rows.append({
            "model": args.model_label,
            "task": task,
            "successes": n_suc,
            "episodes": len(episodes),
            "success_rate_pct": round(rate, 2),
            "avg_success_steps": avg_s,
        })

    b_score = round(float(np.mean([r["success_rate_pct"] for r in summary_rows])), 2)
    summary_rows.append({
        "model": args.model_label,
        "task": "B-SimplerScore",
        "successes": sum(r["successes"] for r in summary_rows),
        "episodes": sum(r["episodes"] for r in summary_rows),
        "success_rate_pct": b_score,
        "avg_success_steps": "",
    })

    ep_fields = [
        "model", "task", "episode", "obj_episode_id", "env_seed", "model_seed",
        "success", "steps", "first_close", "first_grasp", "first_stable_grasp",
        "max_source_lift_m", "moved_correct_obj", "is_src_obj_grasped",
        "consecutive_grasp", "src_on_target", "policy_requests", "elapsed_s", "video", "error",
    ]
    with (args.output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ep_fields)
        w.writeheader()
        w.writerows(ep_rows)

    res_fields = ["model", "task", "successes", "episodes", "success_rate_pct", "avg_success_steps"]
    with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=res_fields)
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\n=== [{args.model_label}] B-SimplerScore = {b_score:.2f} ===", flush=True)
    for r in summary_rows:
        print(f"  {r['task']}: {r['successes']}/{r['episodes']} ({r['success_rate_pct']}%)", flush=True)


if __name__ == "__main__":
    main()
