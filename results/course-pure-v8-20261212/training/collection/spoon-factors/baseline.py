import json
from pathlib import Path
import sys

import torch

from collect_spoon_rescues import TASK, control_for
from evaluate_openvla import episode_environment
from openvla_policy import OpenVLAInference


def snapshot(scene, info):
    def pose(entity):
        return [*map(float, entity.p), *map(float, entity.q)]

    return dict(tcp=pose(scene.tcp.pose), spoon=pose(scene.source_obj_pose),
                towel=pose(scene.target_obj_pose), gripper=scene.agent.robot.get_qpos()[-2:].tolist(),
                grasp=bool(info.get("is_src_obj_grasped")), stable=bool(info.get("consecutive_grasp")),
                success=bool(info.get("success")))


if __name__ == "__main__":
    config=json.loads(Path("configs/spoon-factors/diagnostic.json").read_text())
    cfg=dict(config["tasks"][TASK],**{k:config["simpler_env"][k] for k in ("control_freq","sim_freq")})
    shard=int(sys.argv[1])
    adapter=Path("results/spoon-grasp-v5/selected.adapter").read_text().strip()
    policy=OpenVLAInference(saved_model_path="downloads/openvla-7b",adapter_path=adapter,
                            blur_sigma=1.5,device="cuda:0")
    dest=Path(f"results/dev/spoon-factors/native-{shard}.jsonl")
    existing={json.loads(line)["state"]["episode"] for line in dest.read_text().splitlines()} if dest.exists() else set()
    with dest.open("a",buffering=1) as log:
        for state in cfg["formal_episodes"]:
            i=state["episode"]
            if i%2!=shard or i in existing:
                continue
            torch.manual_seed(state["model_seed"])
            with episode_environment(cfg,state) as (env,obs):
                scene=env.unwrapped
                policy.reset(cfg["instruction"])
                trace=[snapshot(scene,{})]
                actions=[]
                for _ in range(cfg["max_episode_steps"]):
                    _,action=control_for(policy,env,obs,cfg["instruction"])
                    actions.append(action.tolist())
                    obs,_,done,truncated,info=env.step(action)
                    trace.append(snapshot(scene,info))
                    if done or truncated:
                        break
            row=dict(state=state,actions=actions,trace=trace)
            log.write(json.dumps(row)+"\n")
            print(i,state["obj_episode_id"],len(actions),trace[-1]["success"],
                  next((t for t,s in enumerate(trace) if s["stable"]),None),flush=True)
