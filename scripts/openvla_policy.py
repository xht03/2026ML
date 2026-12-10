from typing import Optional
import json
import os
import numpy as np
from transforms3d.euler import euler2axangle
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch
import cv2 as cv


class OpenVLAInference:
    def __init__(
        self,
        saved_model_path: str = "openvla/openvla-7b",
        unnorm_key: Optional[str] = None,
        policy_setup: str = "widowx_bridge",
        image_size: list[int] = [224, 224],
        action_scale: float = 1.0,
        adapter_path: Optional[str] = None,
        norm_stats_path: Optional[str] = None,
        invert_gripper: bool = False,
        pre_resize: bool = True,
        blur_sigma: float = 0.0,
        device: str = "cuda:0",
    ) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        if policy_setup != "widowx_bridge":
            raise ValueError(f"Unsupported policy setup {policy_setup!r}")
        unnorm_key = "bridge_orig" if unnorm_key is None else unnorm_key
        self.unnorm_key = unnorm_key

        print(f"*** policy_setup: {policy_setup}, unnorm_key: {unnorm_key} ***")
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(saved_model_path, trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(
            saved_model_path,
            attn_implementation="sdpa",  # [Optional] Requires `flash_attn`
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(self.device)

        # 可选：加载 LoRA adapter，并用训练子集的统计量覆盖反归一化参数
        if adapter_path:
            from peft import PeftModel

            self.vla = PeftModel.from_pretrained(self.vla, adapter_path)
            print(f"*** loaded LoRA adapter: {adapter_path} ***")
        if norm_stats_path is not None:
            with open(norm_stats_path, encoding="utf-8") as f:
                stats = json.load(f)
            # 训练脚本把统计量存成 {"bridge_subset": {...}}；这里取出扁平统计量
            if self.unnorm_key in stats:
                stats = stats[self.unnorm_key]
            elif len(stats) == 1:
                stats = next(iter(stats.values()))
            base_model = self.vla.base_model.model if adapter_path else self.vla
            base_model.norm_stats[self.unnorm_key] = stats
            print(f"*** overrode norm stats from {norm_stats_path} ***")

        self.vla.eval()
        self.image_size = image_size
        self.action_scale = action_scale
        self.invert_gripper = invert_gripper
        self.pre_resize = pre_resize
        self.blur_sigma = blur_sigma


        self.task_description = None

    def reset(self, task_description: str) -> None:
        self.task_description = task_description


    @torch.inference_mode()
    def step(
        self, image: np.ndarray, task_description: Optional[str] = None, *args, **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Input:
            image: np.ndarray of shape (H, W, 3), uint8
            task_description: Optional[str], task description; if different from previous task description, policy state is reset
        Output:
            raw_action: dict; raw policy action output
            action: dict; processed action to be sent to the maniskill2 environment, with the following keys:
                - 'world_vector': np.ndarray of shape (3,), xyz translation of robot end-effector
                - 'rot_axangle': np.ndarray of shape (3,), axis-angle representation of end-effector rotation
                - 'gripper': np.ndarray of shape (1,), gripper action
                - 'terminate_episode': np.ndarray of shape (1,), 1 if episode should be terminated, 0 otherwise
        """
        if task_description is not None:
            if task_description != self.task_description:
                self.reset(task_description)

        task_description = self.task_description
        assert image.dtype == np.uint8
        if self.pre_resize:
            image = self._resize_image(image)
        if self.blur_sigma > 0:
            image = cv.GaussianBlur(image, (0, 0), self.blur_sigma)

        image: Image.Image = Image.fromarray(image)
        # OpenVLA 训练时的 prompt 模板；缺少它会造成明显的分布外输入
        prompt = (
            f"In: What action should the robot take to {task_description}?\nOut:"
        )

        # predict action (7-dof; un-normalize for bridgev2)
        inputs = self.processor(prompt, image).to(self.device, dtype=torch.bfloat16)
        raw_actions = self.vla.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)[None]

        raw_action = {
            "world_vector": np.array(raw_actions[0, :3]),
            "rotation_delta": np.array(raw_actions[0, 3:6]),
            "open_gripper": np.array(raw_actions[0, 6:7]),  # range [0, 1]; 1 = open; 0 = close
        }
        if os.environ.get("OPENVLA_DEBUG_ACTIONS"):
            print(
                "DEBUG_ACTION",
                "prompt=", repr(prompt),
                "world=", np.round(raw_action["world_vector"], 4).tolist(),
                "rot=", np.round(raw_action["rotation_delta"], 4).tolist(),
                "grip=", np.round(raw_action["open_gripper"], 4).tolist(),
                flush=True,
            )

        # process raw_action to obtain the action to be sent to the maniskill2 environment
        action = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale
        action_rotation_delta = np.asarray(raw_action["rotation_delta"], dtype=np.float64)
        roll, pitch, yaw = action_rotation_delta
        action_rotation_ax, action_rotation_angle = euler2axangle(roll, pitch, yaw)
        action_rotation_axangle = action_rotation_ax * action_rotation_angle
        action["rot_axangle"] = action_rotation_axangle * self.action_scale

        action["gripper"] = 2.0 * (raw_action["open_gripper"] > 0.5) - 1.0
        if self.invert_gripper:
            action["gripper"] = -action["gripper"]

        action["terminate_episode"] = np.array([0.0])

        return raw_action, action

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = cv.resize(image, tuple(self.image_size), interpolation=cv.INTER_AREA)
        return image
