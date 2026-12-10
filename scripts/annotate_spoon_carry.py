#!/usr/bin/env python3
"""Identify lift-and-carry frames by replaying successful training-only traces."""

import argparse
import json
from pathlib import Path

import numpy as np
from transforms3d.euler import euler2axangle

from evaluate_openvla import episode_environment

TASK = "widowx_spoon_on_towel"


def replay(task_cfg, settings, trace):
    with np.load(trace, allow_pickle=False) as demo:
        actions = demo["actions"]
        expected_tcp = demo["states"][:, :3]
    with episode_environment(task_cfg, settings, obs_mode="state") as (env, _):
        scene = env.unwrapped
        source_init = scene.source_obj_pose.p.copy()
        target_init = scene.target_obj_pose.p.copy()
        states = []
        deviations = []
        for step, action in enumerate(actions):
            deviations.append(float(np.linalg.norm(scene.tcp.pose.p - expected_tcp[step])))
            axis, angle = euler2axangle(*action[3:6])
            control = np.concatenate([action[:3], axis * angle, [2 * action[6] - 1]])
            _, _, done, truncated, info = env.step(control)
            source = scene.source_obj_pose.p
            target = scene.target_obj_pose.p
            states.append(dict(
                close=bool(action[6] < .5),
                grasp=bool(info["is_src_obj_grasped"]),
                stable=bool(info["consecutive_grasp"]),
                success=bool(info["success"]),
                lift_m=float(source[2] - source_init[2]),
                remaining_m=float(np.linalg.norm(source[:2] - target[:2])),
            ))
            if done or truncated:
                break
    return dict(
        initial_distance_m=float(np.linalg.norm(source_init[:2] - target_init[:2])),
        max_tcp_replay_error_m=max(deviations, default=0.0), steps=states
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(Path("configs/eval_states.json").read_text())
    task_cfg = dict(cfg["tasks"][TASK], control_freq=cfg["simpler_env"]["control_freq"],
                    sim_freq=cfg["simpler_env"]["sim_freq"])
    rows = json.loads(args.manifest.read_text())
    selected = [r for r in rows if r["split"] == "train" and r["training_group"] in ("sim_t1", "sim_t1_added")]
    if not selected:
        raise ValueError("No training-only spoon demos")
    journals = {}
    completed = set()
    if args.output.exists():
        completed = {json.loads(line)["episode_index"] for line in args.output.read_text().splitlines()}
    with args.output.open("a", encoding="utf-8", buffering=1) as sink:
        for row in selected:
            if row["episode_index"] in completed:
                continue
            trace = Path(row["sim_path"])
            collection = trace.parent.parent
            if collection not in journals:
                journals[collection] = {
                    r["trajectory"]: r for line in (collection / "episodes.jsonl").read_text().splitlines()
                    if (r := json.loads(line))["trajectory"]
                }
            record = journals[collection][str(trace.relative_to(collection))]
            if record["task"] != TASK or not record["success"]:
                raise ValueError(f"Unexpected source demonstration in {trace}")
            result = replay(task_cfg, record, trace)
            result.update(episode_index=row["episode_index"], sim_path=row["sim_path"])
            sink.write(json.dumps(result) + "\n")
            print(f"{row['episode_index']} n={len(result['steps'])} "
                  f"valid={result['steps'][-1]['success']} "
                  f"tcp_error={result['max_tcp_replay_error_m']:.4g}", flush=True)


if __name__ == "__main__":
    main()
