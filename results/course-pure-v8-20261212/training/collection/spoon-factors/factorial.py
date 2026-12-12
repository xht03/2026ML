import argparse
import json
from pathlib import Path
import time

import numpy as np
from sapien.core import Pose
from scipy.spatial.transform import Rotation, Slerp

from collect_spoon_rescues import TASK
from evaluate_openvla import episode_environment

OUT=Path("results/dev/spoon-factors")


def as_pose(data):
    return Pose(data[:3],data[3:])


def as_rotation(q):
    return Rotation.from_quat(np.asarray(q)[[1,2,3,0]])


def angle(a,b):
    return float((as_rotation(a).inv()*as_rotation(b)).magnitude())


def aim_command(arm, world_pose, grip):
    desired=arm.articulation.pose.inv()*world_pose
    current=arm.compute_fk(arm.qpos)
    pivot=Pose(p=current.p)
    delta=pivot.inv()*desired*arm._target_pose.inv()*pivot
    return np.r_[delta.p,as_rotation(delta.q).as_rotvec(),grip]


def interpolate(start,goal,count):
    all_rots=Rotation.from_quat(np.stack((start.q,goal.q))[:,[1,2,3,0]])
    slerp=Slerp([0,1],all_rots)
    for t in np.arange(1,count+1)/count:
        yield Pose((1-t)*start.p+t*goal.p,slerp(t).as_quat()[[3,0,1,2]])


def recorded_replay(cfg,row,mode,when=None):
    with episode_environment(cfg,row["state"],obs_mode="state") as (env,_):
        scene=env.unwrapped
        from baseline import snapshot
        trace=[snapshot(scene,{})]
        for step,action in enumerate(row["actions"],1):
            cmd=np.asarray(action,dtype=float)
            if mode=="open":
                cmd[-1]=1
                if step>34: break
            elif mode in ("timing","hold"):
                cmd[-1]=1 if step<=when else -1
            _,_,done,truncated,info=env.step(cmd)
            trace.append(snapshot(scene,info))
            if done or truncated: break
    return trace


def choose_pose(open_trace,refs,layout):
    nearby=[r for r in refs if r["layout"]//6==layout//6 and r["layout"]%2==layout%2]
    if not nearby:
        nearby=[r for r in refs if r["layout"]//6==layout//6] or refs
    first=np.array(open_trace[0]["spoon"][:3])
    choices=[]
    for idx,step in enumerate(open_trace[:29]):
        if idx<4 or np.linalg.norm(np.array(step["spoon"][:3])-first)>.008:
            continue
        spoon,tcp=map(as_pose,(step["spoon"],step["tcp"]))
        relative=spoon.inv()*tcp
        for ref in nearby:
            target=as_pose(ref["rel"])
            distance=np.linalg.norm(relative.p-target.p)
            diff=angle(relative.q,target.q)
            choices.append((distance+.019*diff+.00025*idx,idx,ref,distance,diff))
    if not choices:
        idx=min(5,len(open_trace)-1)
        ref=nearby[0]
        t=as_pose(open_trace[idx]["spoon"]).inv()*as_pose(open_trace[idx]["tcp"])
        target=as_pose(ref["rel"])
        return idx,ref,float(np.linalg.norm(t.p-target.p)),angle(t.q,target.q)
    _,idx,ref,distance,diff=min(choices,key=lambda choice:choice[0])
    return idx,ref,float(distance),float(diff)


def precise_clamp(cfg,row,idx,reference,open_trace,mode):
    with episode_environment(cfg,row["state"],obs_mode="state") as (env,_):
        scene=env.unwrapped
        arm=scene.agent.controller.controllers["arm"]
        for ctrl in row["actions"][:idx]:
            _,_,done,truncated,_=env.step(np.r_[ctrl[:6],1.])
            if done or truncated:
                raise RuntimeError("Common branch ended before the intervention")
        assert np.linalg.norm(scene.tcp.pose.p-open_trace[idx]["tcp"][:3]) < .0015
        assert np.linalg.norm(scene.source_obj_pose.p-open_trace[idx]["spoon"][:3]) < .0015
        origin=scene.source_obj_pose.p.copy()
        baseline=scene.tcp.pose
        oracle=scene.source_obj_pose*as_pose(reference["rel"])
        pos=baseline.p.copy()
        if "P" in mode or "X" in mode:
            pos[:2]=oracle.p[:2]
        if "P" in mode or "Z" in mode:
            pos[2]=oracle.p[2]
        desired=Pose(pos,oracle.q if "A" in mode else baseline.q)
        above_z=max(baseline.p[2],desired.p[2],origin[2])+.06
        stage1=Pose([*baseline.p[:2],above_z],baseline.q)
        stage2=Pose([*desired.p[:2],above_z],desired.q)
        history=[]
        def step(pose,grip):
            _,_,_,_,info=env.step(aim_command(arm,pose,grip))
            history.append(info)
        for goal, count in ((stage1,4),(stage2,5),(desired,5)):
            for endpoint in interpolate(scene.tcp.pose,goal,count):
                step(endpoint,1)
        for _ in range(2):
            step(desired,1)
        error=float(np.linalg.norm(scene.tcp.pose.p-desired.p))
        yaw_error=angle(scene.tcp.pose.q,desired.q)
        displacement=float(np.linalg.norm(scene.source_obj_pose.p-origin))
        valid=error<=.007 and yaw_error<=.13 and displacement<=.008
        for _ in range(7):
            step(desired,-1)
        raised=Pose(desired.p+np.array([0,0,.035]),desired.q)
        peak=0.
        for endpoint in [*interpolate(desired,raised,5), *([raised]*4)]:
            step(endpoint,-1)
            peak=max(peak,float(scene.source_obj_pose.p[2]-origin[2]))
        stable=any(p["consecutive_grasp"] for p in history)
        return dict(valid=valid,stable=stable,stable_lift=bool(stable and peak>=.015 and history[-1]["is_src_obj_grasped"]),
                    native_success=any(p["success"] for p in history), tcp_error_m=error,
                    angle_error_deg=float(np.rad2deg(yaw_error)), before_close_spoon_move_m=displacement,
                    lift_m=peak, grasp_at_end=bool(history[-1]["is_src_obj_grasped"]))


def run_one(cfg,row,refs):
    control=recorded_replay(cfg,row,"native")
    replay_same=(len(control)==len(row["trace"]) and all(
        np.linalg.norm(np.subtract(a["tcp"][:3],b["tcp"][:3]))<.0015
        and np.linalg.norm(np.subtract(a["spoon"][:3],b["spoon"][:3]))<.0015
        and a["stable"]==b["stable"] and a["success"]==b["success"]
        for a,b in zip(control,row["trace"])))
    if not replay_same:
        raise ValueError(f"Native replay disagrees for {row['state']}")
    opened=recorded_replay(cfg,row,"open")
    idx,ref,dx,dr=choose_pose(opened,refs,row["state"]["obj_episode_id"])
    timed=recorded_replay(cfg,row,"timing",idx)
    outcomes={mode:precise_clamp(cfg,row,idx,ref,opened,mode)
              for mode in ("C","P","A","PA")}
    first_close=next((i for i,a in enumerate(row["actions"],1) if a[-1]<0),None)
    held=recorded_replay(cfg,row,"hold",(first_close-1) if first_close is not None else len(row["actions"]))
    def stable_lift(trace):
        return any(r["stable"] and r["spoon"][2] >= trace[0]["spoon"][2]+.015 for r in trace)

    return dict(episode=row["state"]["episode"],layout=row["state"]["obj_episode_id"],
                native_success=control[-1]["success"],native_stable=any(r["stable"] for r in control),
                native_close=first_close,timing_step=idx+1,timing_stable=any(r["stable"] for r in timed),
                timing_success=timed[-1]["success"],ref_case=ref["episode"],pos_delta_m=dx,
                replay_error_m=max(float(np.linalg.norm(np.subtract(a["tcp"][:3],b["tcp"][:3])))
                                   for a,b in zip(control,row["trace"])),
                native_stable_lift=stable_lift(control),timing_stable_lift=stable_lift(timed),
                hold_stable_lift=stable_lift(held),
                rot_delta_deg=float(np.rad2deg(dr)),outcomes=outcomes)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--limit",type=int,default=16)
    p.add_argument("--output",default="factors")
    args=p.parse_args()
    config=json.loads(Path("configs/spoon-factors/diagnostic.json").read_text())
    cfg=dict(config["tasks"][TASK],**{k:config["simpler_env"][k] for k in ("control_freq","sim_freq")})
    while not (OUT/"references.json").exists(): time.sleep(2)
    refs=json.loads((OUT/"references.json").read_text())
    with (OUT/f"{args.output}.jsonl").open("a",buffering=1) as log:
        for i in range(args.limit):
            source=OUT/f"native-{i%2}.jsonl"
            while True:
                rows={json.loads(line)["state"]["episode"]:json.loads(line)
                      for line in source.read_text().split("\n")[:-1]} if source.exists() else {}
                if i in rows: break
                time.sleep(3)
            result=run_one(cfg,rows[i],refs)
            log.write(json.dumps(result)+"\n")
            print(i,result["layout"],result["native_stable"],result["timing_stable"],
                  {mode:(r["valid"],r["stable"],r["stable_lift"])
                   for mode,r in result["outcomes"].items()},flush=True)
