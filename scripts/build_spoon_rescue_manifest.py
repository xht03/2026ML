#!/usr/bin/env python3
"""Verify teacher interventions and create the three anchored-training inputs."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from append_spoon_demos import TASK, digest, sample_counts


def read_journal(path):
    return [json.loads(line) for line in path.read_text().split("\n")[:-1]]


def state_key(row):
    return row["obj_episode_id"], tuple(row["source_xy_offset"]), tuple(row["target_xy_offset"])


def validate_clip(result):
    path = Path(result["trajectory"])
    n = result["steps"]
    if not result["success"] or not result["saw_grasp"] or result["replay_error_m"] > .0015 or n < 1:
        raise ValueError(f"Unverified correction {path}")
    with np.load(path, allow_pickle=False) as archive:
        images, actions, states = (archive[key] for key in ("images", "actions", "states"))
        if (images.shape != (n, 224, 224, 3) or images.dtype != np.uint8
                or actions.shape != (n, 7) or states.shape != (n, 8)
                or not np.isfinite(actions).all() or not np.isfinite(states).all()
                or not np.isin(actions[:, -1], (0, 1)).all()):
            raise ValueError(f"Invalid executed trajectory {path}")
    return path, n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spoon", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--rollin", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", required=True)
    parser.add_argument("--collection", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-states", type=int, default=3)
    args = parser.parse_args()
    plan = {row["episode"]: row for row in json.loads(args.rollin.read_text())[TASK]}
    frozen = {state_key(row) for path in args.exclude
              for row in json.loads(path.read_text())["tasks"][TASK]["formal_episodes"]}
    old = json.loads(args.initial.read_text())
    carry = json.loads(args.spoon.read_text())
    eggplant_groups = {"sim_t2", "real_t2_aux"}
    eggplant = [row for row in old if row["training_group"] in eggplant_groups]
    if eggplant != [row for row in carry if row["training_group"] in eggplant_groups]:
        raise ValueError("Eggplant rows must match the initial adapter's dataset")
    spoon = [row for row in carry if row["training_group"] not in eggplant_groups]
    accepted = set()
    selected = []
    files = set()
    audits = {}
    for collection in args.collection:
        audited = Counter()
        audits[str(collection)] = audited
        rollin = {}
        for row in read_journal(collection / "rollin.jsonl"):
            state = row["state"]
            episode = state["episode"]
            if episode in rollin or state != plan[episode] or state_key(state) in frozen:
                raise ValueError(f"Repeated, mismatched, or held-out state {state}")
            rollin[episode] = row
            audited["rollins"] += 1
            if row["student_success"]:
                audited["student_successes"] += 1
            else:
                audited["student_failures"] += 1
                if row["handoff"]:
                    audited["handoffs"] += 1
        candidates = [(row, "base", row["base"]) for row in rollin.values() if "base" in row]
        for mode in ("octo", "base-detailed", "base-preclose", "octo-history"):
            journal = collection / f"{mode}.jsonl"
            if not journal.is_file():
                continue
            for row in read_journal(journal):
                matched = rollin[row["state"]["episode"]]
                if any(matched[key] != row[key] for key in ("state", "instruction", "student_success")):
                    raise ValueError(f"{mode} and OpenVLA logs disagree on the student's initial state")
                if mode in row:
                    candidates.append((matched, mode, row[mode]))
        for row, teacher, result in candidates:
            audited[f"{teacher}_attempts"] += 1
            if not result["trajectory"]:
                continue
            if result["steps"] < 2:
                audited["too_short_for_rlds"] += 1
                continue
            if row["student_success"] or not row["handoff"]:
                raise ValueError("Correction came from an unverified student failure")
            path, length = validate_clip(result)
            if path in files:
                raise ValueError(f"Repeated teacher clip {path}")
            files.add(path)
            audited[f"{teacher}_accepted"] += 1
            accepted.add(state_key(row["state"]))
            selected.append(dict(episode_index=4_000_000 + len(selected), length=length,
                                 tasks=[row["instruction"]], sim_path=str(path), split="train",
                                 training_group=f"sim_t1_rescue_{teacher}"))

    if len(accepted) < args.min_states:
        raise SystemExit(f"Only {len(accepted)} distinct states rescued; minimum {args.min_states}. {audits}")
    groups = {
        "spoon": spoon,
        "corrective": selected + [row for row in spoon if row["split"] == "val"],
        "eggplant": eggplant,
    }
    audit = dict(collections=audits, distinct_rescued_states=len(accepted),
                 correction_trajectories=len(selected), eggplant_manifest_sha256=digest(eggplant),
                 counts={key: sample_counts(rows) for key, rows in groups.items()})
    for key, rows in groups.items():
        destination = args.output / key
        destination.mkdir(parents=True, exist_ok=True)
        for name, payload in (("manifest.json", rows), ("sample_counts.json", sample_counts(rows))):
            (destination / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    (args.output / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
