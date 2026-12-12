"""Try phase-specific prompts on uniquely matched, unresolved training states."""

import argparse
import json
from pathlib import Path
import time

from collect import DATA,OUT,STRATUM,TASK,journal_rows,ready,suffix
from collect_sim_demos import make_policy

roles=("bridge","octo-a","octo-b")
options=json.loads(Path("configs/spoon-transport/heldout.json").read_text())
cfg=dict(options["tasks"][TASK],**{k:options["simpler_env"][k] for k in ("control_freq","sim_freq")})
plan=json.loads(Path("configs/spoon-transport/rollin.json").read_text())[TASK]
refs=json.loads((OUT/"reference_map.json").read_text())
path=DATA/"backup.jsonl"
completed=journal_rows(path)
adapter=Path("results/spoon-grasp-v5/selected.adapter").read_text().strip()
policy,seed=make_policy(argparse.Namespace(
    teacher="openvla",checkpoint=Path("downloads/openvla-7b"),adapter_path=adapter,
    device="cuda:0",blur_sigma=1.5,norm_stats=None,
))
guides=[
    ("carry the spoon in the gripper above the towel","lower the spoon onto the towel"),
    ("move the held spoon over the towel while keeping it in the gripper","put the spoon on the towel"),
]
with path.open("a",buffering=1) as log:
    for state in plan:
        i=state["episode"]
        if i in completed: continue
        if len(completed)>=8 or len(list((DATA/"traces").glob("spoon-*.npz")))>=14: break
        student=ready(DATA/"student.jsonl",i)
        if not student["status"]["grip_and_lift"] or student["model_success"]:continue
        earlier=ready(DATA/f"{roles[i%3]}.jsonl",i)
        if earlier["state"]!=state: raise ValueError("Unexpected training pose")
        if any(r["trace"] for r in earlier["attempts"]): continue
        clip=DATA/"traces"/f"spoon-{i:03d}.npz"
        if clip.exists():
            raise FileExistsError(f"Unregistered correction trace for {i}")
        ref=refs[STRATUM(state["obj_episode_id"])]
        def attempt(name,guide):
            return suffix(policy,seed,cfg,state,ref,name,clip=clip,
                          expected=student["handoff"],guide=guide)
        with policy.vla.disable_adapter():
            result=[attempt("base-phase-prompts",guides[0])]
        if not clip.exists():
            result.append(attempt("v5-phase-prompts",guides[1]))
        record=dict(state=state,attempts=result)
        completed[i]=record
        log.write(json.dumps(record)+"\n")
        print(i,state["obj_episode_id"],[(a["teacher"],a["retained"],a["steps"]) for a in result],flush=True)
