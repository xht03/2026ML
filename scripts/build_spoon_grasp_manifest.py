#!/usr/bin/env python3
"""Build the single-teacher grasp-correction dataset from verified collections."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from append_spoon_demos import TASK, digest, sample_counts
from build_spoon_rescue_manifest import state_key, validate_clip

def read_rows(path):
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {row["state"]["episode"]: row for row in rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--collection", type=Path, default=Path("data/spoon-grasp-demo"))
    p.add_argument("--output", type=Path, default=Path("data/spoon-grasp"))
    p.add_argument("--config-dir", type=Path, default=Path("configs/spoon-grasp"))
    p.add_argument("--example-base", type=int, default=5_000_000)
    p.add_argument("--reuse-early-demos", type=Path)
    args = p.parse_args()
    plan_root = args.config_dir
    plan = json.loads((plan_root / "rollin.json").read_text())[TASK][:args.limit]
    holdout_paths = [plan_root / "development.json", plan_root / "heldout.json",
                     Path("configs/spoon-rescue/development.json"), Path("configs/spoon-rescue/heldout.json"),
                     Path("configs/spoon-carry-holdout.json")]
    if args.config_dir != Path("configs/spoon-grasp"):
        holdout_paths.extend(path for path in (plan_root / "diagnostic.json",
                             Path("configs/spoon-grasp/development.json"),
                             Path("configs/spoon-grasp/heldout.json")) if path.is_file())
    heldout = {state_key(state) for path in holdout_paths
               for state in json.loads(path.read_text())["tasks"][TASK]["formal_episodes"]}
    student = read_rows(args.collection / "student.jsonl")
    teachers = [read_rows(args.collection / f"{role}.jsonl") for role in ("bridge", "octo-a", "octo-b")]
    counts, signatures, details = Counter(), set(), []
    spoon = json.loads(Path("data/spoon-rescue/spoon/manifest.json").read_text())
    eggplant = json.loads(Path("data/spoon-rescue/eggplant/manifest.json").read_text())
    original = json.loads(Path("data/spoon-control/manifest.json").read_text())
    assert eggplant == [row for row in original if row["training_group"] in {"sim_t2", "real_t2_aux"}]
    assert len({state_key(state) for state in plan}) == len(plan)
    rows = [row for row in spoon if row["split"] == "val"]
    reused = 0
    if args.reuse_early_demos:
        earlier = args.reuse_early_demos
        earlier_audit = json.loads((earlier / "dataset_audit.json").read_text())
        earlier_rows = {row["episode_index"]:row for row in json.loads((earlier/"manifest.json").read_text())
                        if row["split"] == "train"}
        for item in earlier_audit["examples"]:
            if (item["stage"] == "carry" or item["handoff_step"] + item["first_stable_step"] > 30
                    or item["start_image_sha256"] in signatures):
                continue
            episode = 5_000_000 + item["episode"]
            rows.append(earlier_rows[episode])
            signatures.add(item["start_image_sha256"])
            reused += 1
    for state in plan:
        i = state["episode"]
        episode = student[i]
        guide = teachers[i % 3][i]
        if episode["state"] != state or guide["state"] != state or state_key(state) in heldout:
            raise ValueError(f"Unmatched or reserved state {state}")
        counts["rollins"] += 1
        if episode["student_success"]:
            counts["student_successes"] += 1
            assert not guide["attempts"]
            continue
        counts["student_failures"] += 1
        kept = [attempt for attempt in guide["attempts"] if attempt["trajectory"]]
        if len(kept) > 1:
            raise ValueError(f"Multiple demonstrations for initial state {state}")
        if not kept:
            continue
        result, = kept
        branch = episode[result["branch"]]
        assert branch["step"] == result["branch_step"]
        path, length = validate_clip(result)
        stable = result["first_stable_step"]
        assert stable is not None and 0 <= stable <= length
        with np.load(path,allow_pickle=False) as data:
            signature = hashlib.sha256(data["images"][0].tobytes()).hexdigest()
        if signature in signatures:
            counts["duplicate_start_image"] += 1
            continue
        signatures.add(signature)
        # Keep complete lifts and carries for about one in three early examples,
        # plus every verified correction that began with a stable grasp.
        full = branch["reason"] == "carry" or len(details) % 3 == 0
        budget = length if full else min(length, stable + 6)
        if budget < 2:
            counts["too_short"] += 1
            continue
        row = dict(episode_index=args.example_base+i, length=budget, tasks=[episode["instruction"]],
                   training_group="sim_t1_grasp_corrective", split="train", sim_path=str(path))
        if budget < length:
            row["frame_stop"] = budget
        rows.append(row)
        details.append(dict(episode=i, layout=state["obj_episode_id"], stage=branch["reason"],
                            handoff_step=branch["step"], first_stable_step=stable, teacher=result["teacher"],
                            verified_steps=length, training_steps=budget, start_image_sha256=signature))

    if not details:
        raise SystemExit("No verified unique demonstrations in this collection")
    if len({row["episode_index"] for row in rows}) != len(rows):
        raise ValueError("Training records have overlapping episode IDs")
    audit = dict(collection=dict(counts), corrected_initial_states=len(details), reused_early_demos=reused,
                 rescued_nominal_layouts=sorted({t["layout"] for t in details}),
                 early_demos=sum(t["stage"]!="carry" for t in details),
                 teacher_counts=dict(Counter(t["teacher"] for t in details)),
                 handoff_counts=dict(Counter(t["stage"] for t in details)),
                 correction_counts=sample_counts(rows), eggplant=sample_counts(eggplant),
                 eggplant_manifest_sha256=digest(eggplant), examples=details)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, payload in (("manifest.json", rows), ("sample_counts.json", sample_counts(rows)),
                          ("dataset_audit.json", audit)):
        (args.output / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k:v for k,v in audit.items() if k!="examples"},indent=2),flush=True)


if __name__ == "__main__":
    main()
