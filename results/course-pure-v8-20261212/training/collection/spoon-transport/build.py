"""Prepare lifted-spoon corrections and preserve earlier spoon behavior."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from append_spoon_demos import TASK,digest,sample_counts
from build_spoon_rescue_manifest import state_key

data=Path("data/spoon-transport-demo")
root=Path("data/spoon-transport")
out=Path("results/spoon-transport-v8")
cfg=Path("configs/spoon-transport")
plan=json.loads((cfg/"rollin.json").read_text())[TASK]
students={r["state"]["episode"]:r for r in map(json.loads,(data/"student.jsonl").read_text().splitlines())}
teacher_rows=[
    {r["state"]["episode"]:r for r in map(json.loads,(data/f"{role}.jsonl").read_text().splitlines())}
    for role in ("bridge","octo-a","octo-b")
]
assert len(students)==len(plan)==32 and sum(map(len,teacher_rows))==len(plan)
fallback=data/"backup.jsonl"
backup={r["state"]["episode"]:r for r in map(json.loads,fallback.read_text().splitlines())} if fallback.exists() else {}

reserved=set()
for path in (*cfg.glob("*.json"),out/"paired_handoff_states.json",
             Path("configs/spoon-factors/heldout.json"),Path("configs/spoon-factors/development.json")):
    obj=json.loads(path.read_text())
    if "tasks" in obj:
        reserved.update(state_key(r) for r in obj["tasks"][TASK]["formal_episodes"])
base=json.loads(Path("data/spoon-rescue/spoon/manifest.json").read_text())
prior=[r for r in json.loads(Path("data/spoon-factors/manifest.json").read_text()) if r["split"]=="train"]
egg=json.loads(Path("data/spoon-rescue/eggplant/manifest.json").read_text())
reference=json.loads(Path("data/spoon-control/manifest.json").read_text())
assert egg == [r for r in reference if r["training_group"] in {"sim_t2","real_t2_aux"}]
accepted=[]
seen=set()
notes=[]
tally=Counter()
for state in plan:
    i=state["episode"]
    s=students[i];teacher=teacher_rows[i%3][i]
    assert s["state"]==teacher["state"]==state and state_key(state) not in reserved
    if s["status"]["grip_and_lift"]:
        tally["ready_spoon_grip_and_lift"]+=1
    if s["model_success"]:
        tally["current_policy_success"]+=1
    else:
        tally["current_policy_failure"]+=1
    outcome=[a for a in teacher["attempts"] if a["trace"]]
    if i in backup:
        assert backup[i]["state"]==state and not outcome
        outcome=[a for a in backup[i]["attempts"] if a["trace"]]
    assert len(outcome)<=1
    if not outcome: continue
    r,=outcome
    assert r["retained"] and r["model_success"] and r["status"]["grip_and_lift"]
    assert r["descent_m"]>=.006 and not r["premature_open"] and r["entry_step"]
    assert not s["model_success"]
    path=Path(r["trace"])
    length=r["steps"]
    with np.load(path,allow_pickle=False) as clip:
        images,actions,states=[clip[key] for key in ("images","actions","states")]
        assert (images.shape,actions.shape,states.shape)==((length,224,224,3),(length,7),(length,8))
        assert np.isfinite(actions).all() and np.isfinite(states).all()
        assert np.isin(actions[:,-1],(0.,1.)).all()
        key=hashlib.sha256(images[0].tobytes()).hexdigest()
    if key in seen:
        tally["duplicate_start_image"]+=1
        continue
    seen.add(key)
    accepted.append(dict(episode_index=7_000_000+i,length=length,
                         tasks=["put the spoon on the towel"],training_group="sim_t1_transport_correction",
                         split="train",sim_path=str(path)))
    notes.append(dict(episode=i,layout=state["obj_episode_id"],teacher=r["teacher"],steps=length,
                      descends_m=r["descent_m"],handoff_height_m=r["status"]["height_at_handoff_m"],
                      first_target_entry_step=r["entry_step"],image_sha256=key))
assert accepted, "No successful teacher transport to train on"
early_replay=base+prior
validation=[r for r in base if r["split"]=="val"]
for name,records in (("rehearsal",early_replay),("corrective",accepted+validation)):
    folder=root/name
    folder.mkdir(parents=True,exist_ok=True)
    assert len({r["episode_index"] for r in records})==len(records)
    for filename,payload in (("manifest.json",records),("sample_counts.json",sample_counts(records))):
        (folder/filename).write_text(json.dumps(payload,indent=2)+"\n")
report=dict(collection=tally,accepted_trajectories=len(accepted),
            teacher_counts=Counter(a["teacher"] for a in notes),
            new_correction_train=sample_counts(accepted)["train"],
            prior_spoon_corrections_reused=len(prior),
            eggplant=sample_counts(egg),eggplant_manifest_sha256=digest(egg),examples=notes)
(out/"dataset_audit.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2),flush=True)
