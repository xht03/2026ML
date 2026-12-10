#!/usr/bin/env python3
"""Trade real spoon post-grasp transitions for verified simulator carry windows."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from append_spoon_demos import digest, sample_counts


def available_tail_cuts(rows, raw):
    for row in rows:
        ep = row["episode_index"]
        parquet = raw / f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet"
        command = np.asarray(pd.read_parquet(parquet, columns=["action"])["action"].tolist())[:, -1]
        if len(command) != row["length"]:
            raise ValueError(f"Action count changed for real trajectory {ep}")
        closed = command < 0.05
        first = next((i for i in range(len(closed) - 4) if closed[i:i+5].all()), None)
        if first is None:
            continue
        # End at a known gripper state to preserve the original backward binarization.
        # Keep the approach and first closure commands in every shortened episode.
        choices = [
            len(command) - stop
            for stop in range(first + 4, len(command))
            if command[stop - 1] < 0.05 or command[stop - 1] > 0.95
        ]
        if choices:
            yield ep, choices


def exact_reallocation(rows, raw, budget):
    ways = {0: ()}
    for episode, choices in available_tail_cuts(rows, raw):
        earlier = list(ways.items())
        for size, cuts in earlier:
            for amount in choices:
                total = size + amount
                if total <= budget and total not in ways:
                    ways[total] = cuts + ((episode, amount),)
        if budget in ways:
            return dict(ways[budget])
    raise ValueError(f"No exact post-grasp frame match for the {budget} replay transitions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--annotated", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=Path("data/bridge_subset/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copies", type=int, default=3)
    args = parser.parse_args()
    if args.copies < 1:
        parser.error("--copies must be positive")
    baseline = json.loads(args.baseline.read_text())
    by_id = {r["episode_index"]: r for r in baseline}
    annotations = [json.loads(line) for line in args.annotated.read_text().splitlines()]
    expected = {r["episode_index"] for r in baseline if r["split"] == "train"
                and r["training_group"] in ("sim_t1", "sim_t1_added")}
    if {r["episode_index"] for r in annotations} != expected or len(annotations) != len(expected):
        raise ValueError("Training replay is incomplete or contains repeated IDs")

    windows = []
    excluded = Counter()
    for audit in sorted(annotations, key=lambda r: r["episode_index"]):
        original = by_id[audit["episode_index"]]
        steps = audit["steps"]
        if not steps or not steps[-1]["success"] or audit["max_tcp_replay_error_m"] > .005:
            excluded["replay_mismatch"] += 1
            continue
        first_stable = next((i for i, s in enumerate(steps) if s["stable"]), None)
        if first_stable is None:
            excluded["no_stable_grasp"] += 1
            continue
        # The native flag first becomes true after five contact steps.
        # Include the first contact transition and one observation immediately before it.
        start = max(0, first_stable - 5)
        if (max(s["lift_m"] for s in steps[start:]) < .02
                or audit["initial_distance_m"] - min(s["remaining_m"] for s in steps[start:]) < .03):
            excluded["little_lift_or_transport"] += 1
            continue
        end = len(steps)
        windows.append(dict(episode_index=original["episode_index"], start=start, end=end,
                            sim_path=original["sim_path"], tasks=original["tasks"]))
    unique = sum(w["end"] - w["start"] for w in windows)
    if unique == 0:
        raise ValueError("No verified carry windows")
    budget = unique * args.copies
    real = [row for row in baseline if row["split"] == "train" and row["training_group"] == "real_t1"]
    cuts = exact_reallocation(real, args.raw, budget)

    args.output.mkdir(parents=True, exist_ok=True)
    clips = args.output / "carry-clips"
    clips.mkdir(exist_ok=True)
    updated = []
    for row in baseline:
        amount = cuts.get(row["episode_index"], 0)
        if amount:
            stop = row["length"] - amount
            row = dict(row, frame_stop=stop, length=stop)
        updated.append(row)
    added = 0
    for window in windows:
        start, end = window["start"], window["end"]
        path = clips / f"{window['episode_index']}.npz"
        with np.load(window["sim_path"], allow_pickle=False) as source:
            assert end <= len(source["actions"])
            np.savez_compressed(path, **{k: source[k][start:end] for k in ("images", "actions", "states")})
        for _ in range(args.copies):
            updated.append(dict(episode_index=3_000_000 + added, sim_path=str(path),
                                length=end-start, tasks=window["tasks"],
                                training_group="sim_t1_carry", split="train"))
            added += 1

    def locked(rows):
        return [r for r in rows if r["split"] == "val" or r["training_group"] in ("sim_t2", "real_t2_aux")]
    assert locked(baseline) == locked(updated)
    assert sample_counts(baseline)["train"]["transitions"] == sample_counts(updated)["train"]["transitions"]
    assert len({r["episode_index"] for r in updated}) == len(updated)
    result = dict(
        original=sample_counts(baseline), augmented=sample_counts(updated),
        unchanged_rows_sha256=digest(locked(baseline)),
        eggplant_train_transitions=sum(r["length"] - int("sim_path" not in r)
                                      for r in locked(updated) if r["split"] == "train"),
        annotated_trajectories=len(annotations), skipped=dict(excluded),
        carry_windows=len(windows), unique_carry_transitions=unique, copies=args.copies,
        reassigned_transitions=budget, real_post_closure_cuts=cuts, windows=windows,
    )
    for name, data in (("manifest.json", updated), ("sample_counts.json", sample_counts(updated)),
                       ("dataset_audit.json", result)):
        (args.output / name).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("windows", "real_post_closure_cuts")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
