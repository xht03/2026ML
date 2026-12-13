"""Shared utilities for X-VLA-WidowX evaluation, pose encoding, and SimplerEnv control."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from sapien.core import Pose
from mani_skill2_real2sim.agents.configs.widowx.defaults import WidowXDefaultConfig

import evaluate_openvla as shared

SPOON = "widowx_spoon_on_towel"
EGGPLANT = "widowx_put_eggplant_in_basket"
GRIPPER_THRESHOLDS = {SPOON: 0.7, EGGPLANT: 0.8}
DELTA_CTRL = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"
ABSOLUTE_CTRL = "arm_pd_ee_target_base_pose_gripper_pd_joint_pos"
INIT_ROT6D = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)


def wrap_pi(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def obs_to_base_tcp_pose(obs: dict) -> Pose:
    base = obs["agent"]["base_pose"]
    tcp = obs["extra"]["tcp_pose"]
    return Pose(base[:3], base[3:]).inv() * Pose(tcp[:3], tcp[3:])


_RY_NEG90 = Rotation.from_euler("y", -np.pi / 2.0).as_matrix()


def quat_wxyz_to_xvla_rot6d(q_wxyz: np.ndarray, prev_rot6d: np.ndarray | None = None) -> np.ndarray:
    """Convert base-frame quaternion [w, x, y, z] to smooth gimbal-lock-free X-VLA 6D rotation."""
    q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
    r_env = Rotation.from_quat(q_xyzw).as_matrix()
    r_xvla = r_env @ _RY_NEG90
    return r_xvla[:, :2].reshape(6).astype(np.float32)


def commands_to_control(raw: np.ndarray, threshold: float) -> np.ndarray:
    """Decode X-VLA 20-D ee6d command to 7-D SimplerEnv absolute base-pose control."""
    first = raw[3:9:2]
    second = raw[4:9:2]
    first = first / np.linalg.norm(first)
    second = second - np.dot(first, second) * first
    second = second / np.linalg.norm(second)
    matrix = np.column_stack((first, second, np.cross(first, second)))
    angles = Rotation.from_matrix(matrix).as_euler("xyz") + np.array([0.0, np.pi / 2.0, 0.0])
    rotvec = Rotation.from_euler("xyz", angles).as_rotvec()
    return np.r_[raw[:3], rotvec, 1.0 if raw[9] < threshold else -1.0]


@contextmanager
def xvla_environment(settings: dict, state: dict):
    """Unmodified SimplerEnv WidowX scene with only absolute base-pose controller registered."""
    fget = WidowXDefaultConfig.controllers.fget

    def controllers(config):
        options = fget(config)
        original = options[DELTA_CTRL]
        options[ABSOLUTE_CTRL] = dict(
            arm=replace(original["arm"], frame="base", use_delta=False, use_target=True),
            gripper=original["gripper"],
        )
        return options

    with patch.object(WidowXDefaultConfig, "controllers", property(controllers)), patch.object(
        shared, "get_robot_control_mode", return_value=ABSOLUTE_CTRL
    ), shared.episode_environment(settings, state) as (env, obs):
        if env.action_space.shape != (7,):
            raise RuntimeError(f"Expected 7-D WidowX action, got {env.action_space}")
        active = env.unwrapped.agent.controller.controllers["arm"].config
        if active.frame != "base" or active.use_delta or active.normalize_action:
            raise RuntimeError(f"Unexpected controller config: {active}")
        yield env, obs


class XvlaPolicy:
    """X-VLA-WidowX inference policy supporting optional PEFT LoRA adapter."""

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda:0",
        adapter_path: str | None = None,
        denoising_steps: int = 10,
        action_horizon: int | None = None,
    ):
        from transformers import AutoModel, AutoProcessor

        self.device = torch.device(device)
        self.denoising_steps = int(denoising_steps)
        self.action_horizon = action_horizon
        self.processor = AutoProcessor.from_pretrained(
            checkpoint, trust_remote_code=True, local_files_only=True
        )
        model = AutoModel.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()
            print(f"*** merged X-VLA LoRA adapter: {adapter_path} ***", flush=True)
        self.model = model.to(self.device).eval()
        self.domain = torch.tensor([0], dtype=torch.long, device=self.device)
        self.proprio = np.zeros(20, dtype=np.float32)
        self.actions: deque = deque()
        self.instruction = ""
        self.threshold = 0.7
        self.requests = 0

    def reset(self, obs: dict, instruction: str, threshold: float):
        pose = obs_to_base_tcp_pose(obs)
        self.proprio = np.asarray(
            [*pose.p, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, *([0.0] * 10)],
            dtype=np.float32,
        )
        self.actions = deque()
        self.instruction = instruction
        self.threshold = float(threshold)
        self.requests = 0

    @torch.inference_mode()
    def step(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.actions:
            data = self.processor([Image.fromarray(image)], self.instruction)
            inputs = {
                k: v.to(
                    device=self.device,
                    dtype=torch.float32 if v.is_floating_point() else v.dtype,
                )
                for k, v in data.items()
            }
            inputs["proprio"] = torch.as_tensor(self.proprio[None], device=self.device)
            inputs["domain_id"] = self.domain
            batch = self.model.generate_actions(
                **inputs, steps=self.denoising_steps
            )[0].float().cpu().numpy()
            if batch.ndim != 2 or batch.shape[1] != 20 or not np.isfinite(batch).all():
                raise RuntimeError(f"Invalid action batch shape {batch.shape}")
            if self.action_horizon is not None:
                batch = batch[: self.action_horizon]
            self.actions.extend(batch)
            self.requests += 1
        raw = self.actions.popleft()
        self.proprio[:10] = raw[:10]
        action = commands_to_control(raw, self.threshold)
        if not np.isfinite(action).all():
            raise RuntimeError(f"Invalid decoded action {action}")
        return action, raw


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
