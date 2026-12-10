#!/usr/bin/env python3
"""Collect successful WidowX demonstrations from a VLA on separate training layouts."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_openvla import run_episode


def make_policy(args):
    if args.teacher == "octo-small":
        import jax
        from octo.model.octo_model import OctoModel
        from simpler_env.policies.octo.octo_model import OctoInference

        policy = OctoInference(model=OctoModel.load_pretrained(str(args.checkpoint.resolve())))
        return policy, lambda seed: setattr(policy, "rng", jax.random.PRNGKey(seed))

    import torch
    from openvla_policy import OpenVLAInference

    policy = OpenVLAInference(
        saved_model_path=str(args.checkpoint),
        adapter_path=args.adapter_path,
        norm_stats_path=args.norm_stats,
        blur_sigma=args.blur_sigma,
        device=args.device,
    )
    return policy, torch.manual_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--teacher", choices=["octo-small", "openvla"], required=True)
    parser.add_argument("--checkpoint-version", required=True)
    parser.add_argument("--adapter-path")
    parser.add_argument("--norm-stats")
    parser.add_argument("--blur-sigma", type=float, default=1.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", type=Path, default=Path("configs/eval_states.json"))
    parser.add_argument("--episodes-per-task", type=int, default=20)
    parser.add_argument("--states", type=Path, help="Explicit collection states grouped by task")
    parser.add_argument("--seed", type=int, default=2601210)
    args = parser.parse_args()
    if args.episodes_per_task < 1:
        parser.error("--episodes-per-task must be positive")

    config = json.loads(args.config.read_text())
    states_by_task = json.loads(args.states.read_text()) if args.states else None
    if states_by_task is not None:
        if not states_by_task or set(states_by_task) - config["tasks"].keys():
            parser.error("Unknown or empty collection tasks")
        for task, states in states_by_task.items():
            if not states or len({ep["episode"] for ep in states}) != len(states):
                parser.error(f"Empty or duplicate episode IDs for {task}")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "traces").mkdir(exist_ok=True)
    config_path = args.output / "collection.json"
    settings = dict(
        teacher=args.teacher, version=args.checkpoint_version,
        checkpoint=str(args.checkpoint), adapter=args.adapter_path,
        norm_stats=args.norm_stats, student_blur_sigma=args.blur_sigma,
        state_config=config, episodes_per_task=args.episodes_per_task, seed=args.seed,
        keep="native success and at least one verified grasp of the source object",
    )
    if states_by_task is not None:
        settings["collection_states"] = states_by_task
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        parser.error("Collection configuration changed. Use a new output directory.")
    config_path.write_text(json.dumps(settings, indent=2) + "\n")

    journal = args.output / "episodes.jsonl"
    completed = set()
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            completed.add((row["task"], row["episode"]))
    policy, seed_policy = make_policy(args)
    with journal.open("a", encoding="utf-8", buffering=1) as rows:
        for task_idx, (task, task_cfg) in enumerate(config["tasks"].items()):
            short = task.removeprefix("widowx_")
            task_cfg.update(short_name=short, control_freq=config["simpler_env"]["control_freq"],
                            sim_freq=config["simpler_env"]["sim_freq"])
            if states_by_task is None:
                planned_states = []
                for episode in range(args.episodes_per_task):
                    seed = args.seed + task_idx * 10000 + episode
                    rng = np.random.default_rng(seed)
                    # Shift the source by 3–7 mm while keeping the target fixed.
                    offset = rng.uniform(0.003, 0.007, 2) * rng.choice([-1, 1], 2)
                    planned_states.append(dict(episode=episode, obj_episode_id=int(rng.integers(24)),
                                               env_seed=seed, model_seed=seed,
                                               source_xy_offset=offset.tolist()))
            else:
                planned_states = states_by_task.get(task, [])
            for state in planned_states:
                episode = state["episode"]
                if (task, episode) in completed:
                    continue
                seed_policy(state["model_seed"])
                record = dict(task=task, **state)
                result = run_episode(policy, task_cfg, state, None, record=True)
                images, actions, states = result.pop("trajectory")
                record.update(result)
                record["trajectory"] = ""
                if result["success"] and result["is_src_obj_grasped"]:
                    images = [cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
                              for image in images]
                    if args.blur_sigma > 0:
                        images = [cv2.GaussianBlur(image, (0, 0), args.blur_sigma) for image in images]
                    path = Path("traces") / f"{short}-{episode:03d}.npz"
                    tmp = (args.output / path).with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        np.savez_compressed(f, images=np.stack(images), actions=np.asarray(actions, dtype=np.float32),
                                            states=np.asarray(states, dtype=np.float32))
                    tmp.replace(args.output / path)
                    record["trajectory"] = str(path)
                rows.write(json.dumps(record) + "\n")
                print(f"{task} {episode:02}: success={record['success']} kept={bool(record['trajectory'])} "
                      f"steps={record['steps']}", flush=True)


if __name__ == "__main__":
    main()
