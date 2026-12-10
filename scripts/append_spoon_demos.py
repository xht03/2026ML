#!/usr/bin/env python3
"""Append verified spoon traces to a frozen comparison manifest."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

TASK = "widowx_spoon_on_towel"


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def sample_counts(rows):
    counts = {split: {"trajectories": 0, "transitions": 0} for split in ("train", "val")}
    for row in rows:
        tally = counts[row["split"]]
        tally["trajectories"] += 1
        tally["transitions"] += row["length"] - int("sim_path" not in row)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--collection", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    holdout = json.loads(args.holdout.read_text())["tasks"][TASK]["formal_episodes"]

    def state_key(row):
        return row["obj_episode_id"], tuple(row["source_xy_offset"]), tuple(row["target_xy_offset"])

    occupied = {state_key(row) for row in holdout}
    added = []
    attempts = Counter()
    accepted = Counter()
    pose_counts = Counter()
    carry = []
    for collection in args.collection:
        settings = json.loads((collection / "collection.json").read_text())
        plan = settings["collection_states"]
        if set(plan) != {TASK}:
            raise ValueError(f"Collection {collection} includes other tasks")
        expected = {r["episode"]: r for r in plan[TASK]}
        for line in (collection / "episodes.jsonl").read_text().splitlines():
            record = json.loads(line)
            for field, value in expected.pop(record["episode"]).items():
                if record[field] != value:
                    raise ValueError(f"Executed state differs from plan in {collection}")
            key = state_key(record)
            if key in occupied:
                raise ValueError(f"Repeated or held-out state {key} in {collection}")
            occupied.add(key)
            if record["task"] != TASK:
                raise ValueError(f"Unexpected task in {collection}: {record['task']}")
            attempts[collection.name] += 1
            if not record["trajectory"]:
                continue
            if not record["success"] or not record["is_src_obj_grasped"]:
                raise ValueError(f"Invalid successful trajectory in {collection}")
            traj = collection / record["trajectory"]
            with np.load(traj, allow_pickle=False) as example:
                images, actions, states = (example[k] for k in ("images", "actions", "states"))
                length = record["steps"]
                if (images.shape != (length, 224, 224, 3) or actions.shape != (length, 7)
                        or states.shape != (length, 8) or not np.isfinite(actions).all()
                        or not np.isin(actions[:, -1], [0.0, 1.0]).all()):
                    raise ValueError(f"Malformed trajectory {traj}")
            accepted[collection.name] += 1
            layout = record["obj_episode_id"]
            pose_counts[f"{layout // 6}:{90 * (layout % 2)}"] += 1
            carry.append(record["max_source_lift_m"])
            added.append(dict(
                episode_index=2_000_000 + len(added), length=length,
                tasks=[record["instruction"]], sim_path=str(traj),
                split="train", training_group="sim_t1_added",
            ))
        if expected:
            raise ValueError(f"Incomplete attempts in {collection}: {list(expected)}")
    if not added:
        raise ValueError("No valid spoon traces were collected")
    rows = baseline + added
    if len({r["episode_index"] for r in rows}) != len(rows):
        raise ValueError("Duplicate dataset episode ID")
    eggplant = [r for r in baseline if r["training_group"] in ("real_t2_aux", "sim_t2")]
    validation = [r for r in baseline if r["split"] == "val"]
    assert eggplant == [r for r in rows if r["training_group"] in ("real_t2_aux", "sim_t2")]
    assert validation == [r for r in rows if r["split"] == "val"]
    original_counts = sample_counts(baseline)
    updated_counts = sample_counts(rows)
    audit = dict(
        baseline_manifest=str(args.baseline), baseline_sha256=digest(baseline),
        eggplant_sha256=digest(eggplant), validation_sha256=digest(validation),
        original=original_counts, augmented=updated_counts, eggplant=sample_counts(eggplant),
        attempts=dict(attempts), accepted=dict(accepted),
        new_pose_counts=dict(sorted(pose_counts.items())), new_lift_median_m=float(np.median(carry)),
        collection_manifests=[str(path / "collection.json") for path in args.collection],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("manifest.json", rows), ("sample_counts.json", updated_counts),
                       ("dataset_audit.json", audit)):
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
