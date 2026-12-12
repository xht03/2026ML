"""Paired grasp handovers scored by autonomous completion."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from sapien.core import Pose
import torch

from baseline import snapshot
from collect_spoon_rescues import TASK,control_for
from evaluate_openvla import episode_environment
from factorial import aim_command,angle,as_pose,interpolate
from openvla_policy import OpenVLAInference


OUT=Path("results/spoon-handoff-v7")
STRATUM=lambda layout: f"{layout//6}-{layout%2}"
PROTOCOL=json.loads((OUT/"protocol.json").read_text())
HANDOVER=PROTOCOL["handoff_step"]
MODES=("native","pose","lift")


def config(name):
    value=json.loads((OUT/f"{name}.json").read_text())
    return dict(value["tasks"][TASK],**{k:value["simpler_env"][k] for k in ("control_freq","sim_freq")})


def approach(env,obs,reference,mode):
    scene=env.unwrapped
    arm=scene.agent.controller.controllers["arm"]
    initial=scene.source_obj_pose.p.copy()
    start=scene.tcp.pose
    desired=scene.source_obj_pose*as_pose(reference["rel"])
    above_z=max(start.p[2],desired.p[2]+.064,initial[2]+.065)
    trace=[]
    done=truncated=False

    def drive(target,grip):
        nonlocal obs,done,truncated
        if done or truncated:
            return
        obs,_,done,truncated,info=env.step(aim_command(arm,target,grip))
        trace.append(snapshot(scene,info))

    waypoints=((Pose([*start.p[:2],above_z],start.q),4),
               (Pose([*desired.p[:2],above_z],desired.q),5),(desired,5))
    for waypoint,n in waypoints:
        for target in interpolate(scene.tcp.pose,waypoint,n):
            drive(target,1.)
    for _ in range(2):
        drive(desired,1.)
    error=float(np.linalg.norm(scene.tcp.pose.p-desired.p))
    rotation=float(np.rad2deg(angle(scene.tcp.pose.q,desired.q)))
    spoon_motion=float(np.linalg.norm(scene.source_obj_pose.p-initial))
    before_close=dict(tcp_error_m=error,angle_error_deg=rotation,source_motion_m=spoon_motion,
                      valid=bool(error<=.007 and rotation<=8 and spoon_motion<=.008))
    if mode=="pose":
        for _ in range(HANDOVER-16):
            drive(desired,1.)
    else:
        for _ in range(7):
            drive(desired,-1.)
        raised=Pose(desired.p+np.array([0.,0.,PROTOCOL["lift_goal_m"]]),desired.q)
        for target in interpolate(desired,raised,4):
            drive(target,-1.)
        for _ in range(HANDOVER-27):
            drive(raised,-1.)
    lift=float(scene.source_obj_pose.p[2]-initial[2])
    held=bool(trace and trace[-1]["stable"] and trace[-1]["grasp"] and lift>=PROTOCOL["valid_lift_m"])
    status=dict(reference=reference["episode"],before_close=before_close,
                grip_and_lift=held,height_at_handoff_m=lift,
                prefix_stable=any(p["stable"] for p in trace),handoff_steps=len(trace),
                prefix_terminal=bool(done or truncated))
    return obs,trace,status


def execute(policy,cfg,state,mode,reference):
    torch.manual_seed(state["model_seed"])
    with episode_environment(cfg,state) as (env,obs):
        scene=env.unwrapped
        first=snapshot(scene,{})
        policy.reset(cfg["instruction"])
        instruction=scene.get_language_instruction()
        assert instruction==cfg["instruction"]
        if mode=="native":
            prefix,status=[],dict(handoff_steps=0,prefix_terminal=False)
        else:
            obs,prefix,status=approach(env,obs,reference,mode)
        trace=list(prefix)
        success=False
        model_steps=0
        if not status["prefix_terminal"]:
            for _ in range(cfg["max_episode_steps"]-len(prefix)):
                _,action=control_for(policy,env,obs,instruction)
                obs,_,done,truncated,info=env.step(action)
                mark=snapshot(scene,info);mark["control"]=action.tolist()
                trace.append(mark)
                model_steps+=1
                success=bool(info["success"])
                if done or truncated: break
    return dict(state=state,mode=mode,start=first,success=success,steps=len(trace),
                model_steps=model_steps,intervention=status,
                first_stable_step=next((i for i,p in enumerate(trace,1) if p["stable"]),None),
                peak_lift_m=max([0.,*(p["spoon"][2]-first["spoon"][2] for p in trace)]),trace=trace)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("shard",type=int,choices=(0,1))
    args=p.parse_args()
    cfg=config("states")
    assert cfg["max_episode_steps"]==PROTOCOL["budget"]
    limit_states=[state for state in cfg["formal_episodes"] if state["episode"]%2==args.shard]
    adapter=(OUT/"adapter.txt").read_text().strip()
    policy=OpenVLAInference(saved_model_path="downloads/openvla-7b",adapter_path=adapter,blur_sigma=1.5,device="cuda:0")
    path=OUT/f"episodes-{args.shard}.jsonl"
    previous=[json.loads(l) for l in path.read_text().splitlines()] if path.is_file() else []
    complete={(r["state"]["episode"],r["mode"]) for r in previous}
    refs=None
    with path.open("a",buffering=1) as out:
        for mode in MODES:
            if mode!="native" and refs is None:
                ready=OUT/"reference_map.json"
                deadline=time.monotonic()+900
                while not ready.is_file() and time.monotonic()<deadline:
                    time.sleep(5)
                refs=json.loads(ready.read_text())
            for state in limit_states:
                i=state["episode"]
                if (i,mode) in complete: continue
                reference=refs[STRATUM(state["obj_episode_id"])] if mode!="native" else None
                row=execute(policy,cfg,state,mode,reference)
                out.write(json.dumps(row)+"\n")
                print(mode,i,state["obj_episode_id"],row["success"],row["steps"],row["intervention"],flush=True)


if __name__=="__main__":
    main()
