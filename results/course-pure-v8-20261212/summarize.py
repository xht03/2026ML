"""Summarize paired Base/Final logs, with rows matched on the locked initial states."""

import argparse
import csv
import json
from pathlib import Path


def read_episodes(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    reference = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", default=reference)
    parser.add_argument("--adapter", default=(reference / "final.adapter").read_text().strip())
    args = parser.parse_args()

    config = json.loads((reference / "eval_states.json").read_text())
    models = {name: read_episodes(args.run_dir / name / "episodes.csv") for name in ("base", "final")}
    keys = ("episode", "obj_episode_id", "env_seed", "model_seed", "source_xy_offset",
            "target_xy_offset", "source_init_xyz", "target_init_xyz")
    scores = {}
    for task, settings in config["tasks"].items():
        rows = [[row for row in models[name] if row["task"] == task] for name in ("base", "final")]
        base, final = [[tuple(row[key] for key in keys) for row in group] for group in rows]
        if base != final or len(base) != len(settings["formal_episodes"]):
            raise ValueError(f"Initial states do not match for {task}")
        if any(row["success"] not in ("0", "1") for group in rows for row in group):
            raise ValueError(f"Missing success status for {task}")
        pairs = [(int(a["success"]), int(b["success"])) for a, b in zip(*rows)]
        n = len(pairs)
        baseline = sum(a for a, _ in pairs)
        tuned = sum(b for _, b in pairs)
        scores[task] = dict(
            episodes_each=n, base=baseline, final=tuned,
            percentage_points=100 * (tuned - baseline) / n,
            only_final=pairs.count((0, 1)), only_base=pairs.count((1, 0)),
        )

    total = sum(len(rows) for rows in models.values())
    if total != 2 * sum(task["episodes_each"] for task in scores.values()):
        raise ValueError("Episode logs contain unexpected tasks")
    averages = {
        name: sum(100 * task[name] / task["episodes_each"] for task in scores.values()) / len(scores)
        for name in models
    }
    print(json.dumps(dict(
        tasks=scores,
        b_simpler_score={**averages, "percentage_points": averages["final"] - averages["base"]},
        checkpoint=args.adapter,
        episodes_total=total,
        evaluation="Unmodified OpenVLA-7B vs OpenVLA-7B plus V8 step-100 LoRA. Both models generate all actions.",
    ), indent=2))


if __name__ == "__main__":
    main()
