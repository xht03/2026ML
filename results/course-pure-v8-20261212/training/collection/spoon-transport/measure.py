"""Measure held-spoon transport and eggplant retention with an explicit adapter."""

import argparse
import json
from pathlib import Path

import torch

from collect_spoon_rescues import TASK
from evaluate_openvla import run_episode
from openvla_policy import OpenVLAInference
from run import STRATUM,execute

OUT=Path("results/spoon-transport-v8")
EGGPLANT="widowx_put_eggplant_in_basket"

p=argparse.ArgumentParser()
p.add_argument("kind",choices=("development","paired_handoff"))
p.add_argument("label")
p.add_argument("adapter")
p.add_argument("--shard",type=int,choices=(0,1))
args=p.parse_args()
bench=args.kind=="paired_handoff"
if bench and args.shard is None:
    p.error("paired_handoff requires a shard")
path=(OUT/"paired_handoff_states.json" if bench else Path("configs/spoon-transport/development.json"))
setup=json.loads(path.read_text())
references=json.loads((OUT/"reference_map.json").read_text())
policy=OpenVLAInference(saved_model_path="downloads/openvla-7b",adapter_path=args.adapter,blur_sigma=1.5,device="cuda:0")
directory=OUT/args.kind
directory.mkdir(exist_ok=True)
output=directory/(f"{args.label}-{args.shard}.jsonl" if bench else f"{args.label}.jsonl")
known=set()
if output.is_file():
    known={(x["task"],x["state"]["episode"]) for x in map(json.loads,output.read_text().splitlines())}
with output.open("a",buffering=1) as out:
    for task in ((TASK,) if bench else (TASK,EGGPLANT)):
        cfg=dict(setup["tasks"][task],**{k:setup["simpler_env"][k] for k in ("control_freq","sim_freq")})
        for state in cfg["formal_episodes"]:
            i=state["episode"]
            if (bench and i%2!=args.shard) or (task,i) in known: continue
            if task==TASK:
                ref=references[STRATUM(state["obj_episode_id"])]
                record=execute(policy,cfg,state,"lift",ref)
                if not bench: record.pop("trace")
            else:
                torch.manual_seed(state["model_seed"])
                stats=run_episode(policy,cfg,state,None,diagnostics=True)
                record=dict(state=state,success=bool(stats["success"]),steps=stats["steps"],start={
                    "spoon":stats["source_init_xyz"],"towel":stats["target_init_xyz"]})
            record.update(task=task,label=args.label,adapter=args.adapter)
            out.write(json.dumps(record)+"\n")
            print(args.kind,args.label,task,i,state["obj_episode_id"],record["success"],record["steps"],
                  record.get("intervention",{}).get("grip_and_lift"),flush=True)
