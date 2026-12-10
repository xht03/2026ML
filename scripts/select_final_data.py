#!/usr/bin/env python3
"""Build a manifest for exact T1, labeled T2 auxiliary, and successful sim demos."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re

SPOON = re.compile(
    r"^(?:put|place|move|pick up)\s+(?:(?:the|a|blue|grey|green|red|yellow|plastic|ladle|and)\s+)*spoon\s+"
    r"(?:(?:and\s*)?(?:put|place)(?:\s+it)?\s+)?"
    r"(?:on|onto)\b[^,.]*(?:towel|cloth)\b",
    re.I,
)
EGGPLANT_AUX = re.compile(
    r"^(?:put|place)\s+(?:the\s+)?eggplant\s+(?:in|into|inside)\s+"
    r"(?:the\s+)?(?:silver\s+|metal\s+)?(?:pot|pan)\b",
    re.I,
)
UNRELATED_END_GOAL = re.compile(
    r"\b(?:beside|near|next to|off|under|above|then|in front of|on the side of|"
    r"on (?:the )?(?:left|right) of|on to of|burner and)\b", re.I
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/bridge_subset/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sim-dir", type=Path)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--aux-count", type=int, default=120)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    groups = defaultdict(list)
    for row in json.loads((args.raw / "selected_episodes.json").read_text()):
        language = row["tasks"][0].strip()
        if row["category"] == "spoon_towel" and SPOON.search(language) and not UNRELATED_END_GOAL.search(language):
            groups["real_t1"].append(row)
        elif row["category"] == "eggplant" and EGGPLANT_AUX.search(language):
            groups["real_t2_aux"].append(row)

    rng.shuffle(groups["real_t2_aux"])
    groups["real_t2_aux"] = groups["real_t2_aux"][:args.aux_count]
    if args.sim_dir is not None:
        with (args.sim_dir / "episodes.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        keys = set()
        for idx, row in enumerate(rows):
            key = row["task"], row["episode"], row["env_seed"], tuple(row["source_xy_offset"])
            if key in keys:
                raise ValueError(f"Duplicate simulated episode {key}")
            keys.add(key)
            if not row["success"] or not row.get("trajectory"):
                continue
            group = "sim_t1" if row["task"] == "widowx_spoon_on_towel" else "sim_t2"
            trajectory = args.sim_dir / row["trajectory"]
            if not trajectory.is_file():
                raise FileNotFoundError(trajectory)
            groups[group].append({
                "episode_index": 1_000_000 + idx,
                "length": row["steps"],
                "tasks": [row["instruction"]],
                "sim_path": str(trajectory),
            })

    counts = {split: {"trajectories": 0, "transitions": 0} for split in ("train", "val")}
    selected = []
    for name, rows in sorted(groups.items()):
        rng.shuffle(rows)
        if len(rows) < 2:
            if rows:
                print(f"Excluded {name}: need at least two episodes for train/validation.")
            continue
        val_count = max(1, round(len(rows) * 0.10))
        group_counts = {split: {"trajectories": 0, "transitions": 0}
                        for split in counts}
        for i, row in enumerate(rows):
            split = "val" if i < val_count else "train"
            steps = row["length"] - int("sim_path" not in row)
            for tally in (counts[split], group_counts[split]):
                tally["trajectories"] += 1
                tally["transitions"] += steps
            selected.append(dict(row, split=split, training_group=name))
        print(name, json.dumps(group_counts))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n")
    (args.output / "sample_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print("All subsets", json.dumps(counts))


if __name__ == "__main__":
    main()
