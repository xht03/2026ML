"""Collect VLA corrections only after a verified, matched lift."""

import argparse
import fcntl
import json
from pathlib import Path
import time

import cv2
import numpy as np
from transforms3d.axangles import axangle2mat
from transforms3d.euler import mat2euler, quat2euler

from collect_sim_demos import make_policy
from collect_spoon_rescues import TASK, control_for
from evaluate_openvla import episode_environment
from run import STRATUM, approach

OUT=Path("results/spoon-transport-v8")
DATA=Path("data/spoon-transport-demo")
TOOL_HEIGHT_THRESHOLD=.006


def journal_rows(path):
    if not path.is_file():
        return {}
    return {r["state"]["episode"]:r for r in map(json.loads,path.read_text().split("\n")[:-1])}


def ready(path,index):
    deadline=time.monotonic()+3600
    while time.monotonic()<deadline:
        if item:=journal_rows(path).get(index):
            return item
        time.sleep(3)
    raise TimeoutError(f"Missing student rollout {index}")


def suffix(policy,seed,cfg,state,reference,teacher,prompt=None,clip=None,expected=None,guide=None):
    seed(state["env_seed"])
    images,actions,states,steps=[],[],[],[]
    with episode_environment(cfg,state) as (env,obs):
        scene=env.unwrapped
        instruction=scene.get_language_instruction()
        obs,prefix,status=approach(env,obs,reference,"lift")
        handoff=dict(tcp=[*scene.tcp.pose.p.tolist(),*scene.tcp.pose.q.tolist()],
                     spoon=[*scene.source_obj_pose.p.tolist(),*scene.source_obj_pose.q.tolist()],
                     towel=scene.target_obj_pose.p.tolist(),height=status["height_at_handoff_m"])
        result=dict(status=status,handoff=handoff,teacher=teacher,
                    model_success=False,retained=False,steps=0,trace="")
        if expected is not None:
            for key in ("tcp","spoon","towel"):
                if np.linalg.norm(np.subtract(handoff[key],expected[key]))>=.0015:
                    raise RuntimeError(f"Unmatched handoff for {state['episode']}/{teacher}/{key}")
        if status["prefix_terminal"] or not status["grip_and_lift"]:
            return result
        policy.reset(guide[0] if guide else prompt or instruction)
        radius=float(np.linalg.norm(scene.episode_target_obj_bbox_world[:2]/2)+.003)
        height_start=float(scene.source_obj_pose.p[2])
        entered=False
        premature_open=False
        lost_count=0
        peak=height_start
        first_entry=None
        for index in range(cfg["max_episode_steps"]-len(prefix)):
            command = guide[int(entered)] if guide else prompt or instruction
            image,action=control_for(policy,env,obs,command)
            if clip is not None:
                resized=cv2.resize(image,(224,224),interpolation=cv2.INTER_AREA)
                images.append(cv2.GaussianBlur(resized,(0,0),1.5))
                theta=np.linalg.norm(action[3:6])
                rotation=mat2euler(axangle2mat(action[3:6]/theta,theta)) if theta else (0.,0.,0.)
                actions.append([*action[:3],*rotation,(action[-1]+1)/2])
                tcp=scene.tcp.pose
                states.append([*tcp.p,*quat2euler(tcp.q),0.,scene.agent.robot.get_qpos()[-1]])
            prior_xy=np.linalg.norm(scene.source_obj_pose.p[:2]-scene.target_obj_pose.p[:2])
            premature_open |= bool(not entered and prior_xy>radius and action[-1]>0)
            obs,_,done,truncated,info=env.step(action)
            xyz=scene.source_obj_pose.p
            distance=float(np.linalg.norm(xyz[:2]-scene.target_obj_pose.p[:2]))
            peak=max(peak,float(xyz[2]))
            if not entered:
                lost_count=0 if info["is_src_obj_grasped"] else lost_count+1
            if distance<=radius and not entered:
                first_entry=index+1
                entered=True
            steps.append(dict(gap=distance,z=float(xyz[2]),grip=float(action[-1]),
                              grasp=bool(info["is_src_obj_grasped"]),stable=bool(info["consecutive_grasp"])))
            if done or truncated or (clip is not None and (premature_open or lost_count>=3)):
                break
        success=bool(info["success"])
        final_height=float(scene.source_obj_pose.p[2])
        descent=peak-final_height
        keep=bool(success and entered and not premature_open and lost_count<3
                  and descent>=TOOL_HEIGHT_THRESHOLD and len(steps)>=2)
        result.update(model_success=success,retained=keep,steps=len(steps),entry_step=first_entry,
                      premature_open=premature_open,descent_m=descent,min_gap_m=min(r["gap"] for r in steps),
                      terminal_gap_m=steps[-1]["gap"],last_control=steps[-1]["grip"],prompt=guide or prompt or instruction)
    if keep and clip is not None:
        path=clip.with_suffix(".tmp")
        with path.open("wb") as fd:
            np.savez_compressed(fd,images=np.stack(images),actions=np.asarray(actions,dtype=np.float32),
                                states=np.asarray(states,dtype=np.float32))
        path.replace(clip)
        result["trace"]=str(clip)
    return result


def run(args):
    old=json.loads(Path("configs/spoon-transport/heldout.json").read_text())
    cfg=dict(old["tasks"][TASK],**{k:old["simpler_env"][k] for k in ("control_freq","sim_freq")})
    plan=json.loads(Path("configs/spoon-transport/rollin.json").read_text())[TASK]
    refs=json.loads((OUT/"reference_map.json").read_text())
    mode=args.role
    is_octo=mode.startswith("octo")
    path=DATA/f"{mode}.jsonl"
    adapter=Path(args.adapter) if args.adapter else None
    policy,seed=make_policy(argparse.Namespace(teacher="octo-small" if is_octo else "openvla",
              checkpoint=Path("third_party/octo_weights" if is_octo else "downloads/openvla-7b"),
              adapter_path=str(adapter) if adapter else None,device="cuda:0",blur_sigma=1.5,norm_stats=None))
    completed=journal_rows(path)
    role_id={"bridge":0,"octo-a":1,"octo-b":2}
    start_time=time.monotonic()
    with path.open("a",buffering=1) as out:
        for state in plan:
            index=state["episode"]
            if index in completed or (mode!="student" and index%3!=role_id[mode]):
                continue
            ref=refs[STRATUM(state["obj_episode_id"])]
            record=dict(state=state,attempts=[])
            if mode=="student":
                record.update(suffix(policy,seed,cfg,state,ref,"openvla-v6"))
                print(index,state["obj_episode_id"],record["status"]["grip_and_lift"],
                      record["model_success"],record["steps"],flush=True)
            else:
                student=ready(DATA/"student.jsonl",index)
                assert student["state"]==state
                if student["status"]["grip_and_lift"] and not student["model_success"]:
                    clip=DATA/"traces"/f"spoon-{index:03d}.npz"
                    def attempt(label,prompt=None):
                        return suffix(policy,seed,cfg,state,ref,label,prompt,clip,student["handoff"])
                    if is_octo:
                        record["attempts"].append(attempt("octo"))
                        if not clip.exists():
                            record["attempts"].append(attempt("octo-guided","place the spoon already in the gripper on the towel"))
                    else:
                        with policy.vla.disable_adapter():
                            record["attempts"].append(attempt("openvla-base"))
                        if not clip.exists():
                            record["attempts"].append(attempt("openvla-v5","place the spoon already in the gripper on the towel"))
                print(index,state["obj_episode_id"],student["model_success"],
                      [(x["teacher"],x["model_success"],x["retained"],x["steps"])
                       for x in record["attempts"]],flush=True)
            out.write(json.dumps(record)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=("student","bridge","octo-a","octo-b"))
    p.add_argument("--adapter")
    args=p.parse_args()
    (DATA/"traces").mkdir(parents=True,exist_ok=True)
    with (DATA/f"{args.role}.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
