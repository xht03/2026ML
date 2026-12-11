"""
finetune.py

Simple script for parameter-efficient fine-tuning of OpenVLA models loaded through the HuggingFace AutoClasses, using
HuggingFace PEFT library for low-rank adaptation (LoRA).

Notes & Benchmarks:
    - Requires PEFT (`pip install peft==0.11.1`)
    - LoRA fine-tuning (see parameters below -- no quantization, LoRA rank = 32, target_modules = all-linear):
        + One 48 GB GPU can fit a Batch Size of 12
        + One 80 GB GPU can fit a Batch Size of 24

Run with:
    - [Single Node Multi-GPU (= $K) ]: torchrun --standalone --nnodes 1 --nproc-per-node $K vla-scripts/finetune.py
    - [Override Config Values]: torchrun --standalone --nnodes 1 --nproc-per-node $K vla-scripts/finetune.py \
                                    --data_root_dir <PATH/TO/RLDS/DATASETS/DIRECTORY> \
                                    --dataset_name <DATASET_NAME> \
                                    --run_root_dir <PATH/TO/LOGS/DIR> \
                                    ...
"""

import os
import random
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import draccus
import torch
import torch.distributed as dist
import tqdm
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from transformers import AutoConfig, AutoImageProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast

import wandb
from prismatic.models.backbones.llm.prompting import PurePromptBuilder, VicunaV15ChatPromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets import RLDSBatchTransform
from openvla_data import FixedActionBinsDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# # === Utilities ===
# # fmt: off
# def create_vision_transform(vla: nn.Module, input_size: int) -> Callable[[Image.Image], torch.Tensor]:
#     """Gets image transform for the vision encoder."""
#     data_cfg = timm.data.resolve_model_data_config(vla.vision_backbone)
#     data_cfg["input_size"] = (3, input_size, input_size)
#     return timm.data.create_transform(
#         input_size=data_cfg["input_size"],
#         interpolation=data_cfg["interpolation"],
#         mean=data_cfg["mean"],
#         std=data_cfg["std"],
#         crop_pct=1.0,           # Set to 1.0 to disable cropping
#         crop_mode="center",     # Default crop mode --> no-op when `crop_pct == 1.0`
#         is_training=False,      # Disable image_aug when loading transform; handled by RLDS dataloader
#     )
#
# # fmt: on


@dataclass
class FinetuneConfig:
    # fmt: off
    vla_path: str = "openvla/openvla-7b"                            # Path to OpenVLA model (on HuggingFace Hub)

    # Directory Paths
    data_root_dir: Path = Path("datasets/open-x-embodiment")        # Path to Open-X dataset directory
    dataset_name: str = "droid_wipe"                                # Name of fine-tuning dataset (e.g., `droid_wipe`)
    run_root_dir: Path = Path("runs")                               # Path to directory to store logs & checkpoints
    adapter_tmp_dir: Path = Path("adapter-tmp")                     # Temporary directory for LoRA weights before fusing

    # Fine-tuning Parameters
    batch_size: int = 16                                            # Fine-tuning batch size
    max_steps: int = 200_000                                        # Max number of fine-tuning steps
    save_steps: int = 5000                                          # Interval for checkpoint saving
    learning_rate: float = 5e-4                                     # Fine-tuning learning rate
    grad_accumulation_steps: int = 1                                # Gradient accumulation steps
    image_aug: bool = True                                          # Whether to train with image augmentations
    shuffle_buffer_size: int = 100_000                              # Dataloader shuffle buffer size (can reduce if OOM)
    save_latest_checkpoint_only: bool = True                        # Whether to save only one checkpoint per run and
                                                                    #   continually overwrite the latest checkpoint
                                                                    #   (If False, saves all checkpoints)

    # LoRA Arguments
    use_lora: bool = True                                           # Whether to use LoRA fine-tuning
    lora_rank: int = 32                                             # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                                       # Dropout applied to LoRA weights
    use_quantization: bool = False                                  # Whether to 4-bit quantize VLA for LoRA fine-tuning
                                                                    #   => CAUTION: Reduces memory but hurts performance

    use_base_action_bins: bool = False
    gradient_checkpointing: bool = False
    seed: int = 0

    initial_adapter: Optional[Path] = None
    eggplant_reference_adapter: Optional[Path] = None
    corrective_data_root_dir: Optional[Path] = None
    eggplant_data_root_dir: Optional[Path] = None
    anchor_kl_weight: float = 1.0
    anchor_label_weight: float = 0.2
    corrective_axis_weights: str = ""
    extra_save_steps: str = ""

    # Tracking Parameters
    wandb_project: str = "openvla"                                  # Name of W&B project to log to (use default!)
    wandb_entity: str = "stanford-voltron"                          # Name of entity to log under
    run_id_note: Optional[str] = None                               # Extra note for logging, Weights & Biases

    # fmt: on


@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    print(f"Fine-tuning OpenVLA Model `{cfg.vla_path}` on `{cfg.dataset_name}`")

    if min(cfg.max_steps, cfg.save_steps, cfg.batch_size, cfg.grad_accumulation_steps) < 1:
        raise ValueError("Step counts and batch sizes must be positive")

    anchored = cfg.corrective_data_root_dir is not None or cfg.eggplant_data_root_dir is not None
    if anchored and not (cfg.initial_adapter and cfg.corrective_data_root_dir and cfg.eggplant_data_root_dir
                         and cfg.use_lora and cfg.use_base_action_bins and cfg.grad_accumulation_steps == 4):
        raise ValueError("Anchored training needs all three data roots, a LoRA starting point, fixed bins, and 4 microbatches")
    if cfg.eggplant_reference_adapter is not None and not anchored:
        raise ValueError("A separate reference adapter requires anchored training")
    if cfg.initial_adapter and not cfg.use_lora:
        raise ValueError("An initial adapter requires LoRA")
    save_at = {int(value) for value in cfg.extra_save_steps.split(",") if value.strip()}
    axis_weights = tuple(map(float, cfg.corrective_axis_weights.split(","))) if cfg.corrective_axis_weights else ()
    if axis_weights and (not anchored or len(axis_weights) != 7
                         or any(not np.isfinite(value) or value <= 0 for value in axis_weights)):
        raise ValueError("Corrective axis weights require anchored training and seven positive finite weights")

    # [Validate] Ensure GPU Available & Set Device / Distributed Context
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"
    distributed_state = PartialState()
    torch.cuda.set_device(device_id := distributed_state.local_process_index)
    torch.cuda.empty_cache()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    tf.random.set_seed(cfg.seed)

    # Configure Unique Experiment ID & Log Directory
    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"

    # Start =>> Build Directories
    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)

    # Quantization Config =>> only if LoRA fine-tuning
    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    # Load OpenVLA Processor and Model using HF AutoClasses
    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # Device Placement =>> note that BitsAndBytes automatically handles for quantized training
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device_id)

    if cfg.gradient_checkpointing:
        vla.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # [LoRA] Wrap Model w/ PEFT `LoraConfig` =>> by default we set `target_modules=all-linear`
    if cfg.initial_adapter:
        vla = PeftModel.from_pretrained(vla, str(cfg.initial_adapter), is_trainable=True)
        print(f"Initialized LoRA from {cfg.initial_adapter}", flush=True)
        if anchored:
            reference_adapter = cfg.eggplant_reference_adapter or cfg.initial_adapter
            vla.load_adapter(str(reference_adapter), adapter_name="eggplant_reference", is_trainable=False)
            vla.set_adapter("default")
            print(f"Frozen eggplant reference adapter: {reference_adapter}", flush=True)
        vla.print_trainable_parameters()
    elif cfg.use_lora:
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=min(cfg.lora_rank, 16),
            lora_dropout=cfg.lora_dropout,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        vla = get_peft_model(vla, lora_config)
        vla.print_trainable_parameters()

    # A single GPU needs no parameter synchronization.
    distributed = distributed_state.num_processes > 1
    model = vla
    if distributed:
        model = DDP(vla, device_ids=[device_id], find_unused_parameters=True, gradient_as_bucket_view=True)

    # Create Optimizer =>> note that we default to a simple constant learning rate!
    trainable_params = [param for param in vla.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate)

    # Create Action Tokenizer
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    # Load Fine-tuning Dataset =>> note that we use an RLDS-formatted dataset following Open X-Embodiment by default.
    #   =>> If you want to use a non-RLDS dataset (e.g., a standard PyTorch Dataset) see the following commented block.
    #   =>> Note that our training code does not loop over epochs because the RLDS loader does this implicitly; if using
    #       your own Dataset, make sure to add the appropriate logic to the training loop!
    #
    # ---
    # from prismatic.vla.datasets import DummyDataset
    #
    # vla_dataset = DummyDataset(
    #     action_tokenizer,
    #     processor.tokenizer,
    #     image_transform=processor.image_processor.apply_transform,
    #     prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
    # )
    # ---
    batch_transform = RLDSBatchTransform(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
    )
    # Create Collator and DataLoaders
    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    roots = [cfg.data_root_dir]
    if anchored:
        roots.extend([cfg.corrective_data_root_dir, cfg.eggplant_data_root_dir])
    loaders = []
    for index, root in enumerate(roots):
        dataset = FixedActionBinsDataset(
            root, cfg.dataset_name, batch_transform,
            resize_resolution=tuple(vla.config.image_sizes),
            shuffle_buffer_size=cfg.shuffle_buffer_size,
            image_aug=cfg.image_aug,
            base_config=Path(cfg.vla_path) / "config.json" if cfg.use_base_action_bins else None,
        )
        if index == 0:
            vla_dataset = dataset
        loaders.append(DataLoader(dataset, batch_size=cfg.batch_size, collate_fn=collator, num_workers=0))

    # Save the same action bins shared by all streams.
    if distributed_state.is_main_process:
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)

    def anchored_batches():
        streams = [iter(loader) for loader in loaders]
        while True:
            # Two spoon updates and two eggplant updates per optimizer step.
            for index in (0, 1, 2, 2):
                yield index, next(streams[index])

    # Initialize Logging =>> W&B
    if distributed_state.is_main_process:
        wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=f"ft+{exp_id}")

    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=cfg.grad_accumulation_steps)

    # Train!
    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        model.train()
        optimizer.zero_grad()
        completed_steps = 0
        patch_count = vla.vision_backbone.featurizer.patch_embed.num_patches
        batches = anchored_batches() if anchored else ((0, batch) for batch in loaders[0])
        weights = torch.tensor(axis_weights, device=device_id) if axis_weights else None
        per_step_kl = []
        for batch_idx, (stream, batch) in enumerate(batches):
            is_eggplant = stream == 2
            inputs = dict(
                input_ids=batch["input_ids"].to(device_id),
                attention_mask=batch["attention_mask"].to(device_id),
                pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device_id),
            )
            labels = batch["labels"].to(device_id)
            action_mask = labels[:, 1:] > action_tokenizer.action_token_begin_idx
            if is_eggplant:
                # The frozen adapter sees identical observations and action prefixes.
                vla.set_adapter("eggplant_reference")
                model.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    reference_output = vla(**inputs, use_cache=False)
                    reference = reference_output.logits[:, patch_count:-1][action_mask].float().softmax(-1)
                del reference_output
                vla.set_adapter("default")
                model.train()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output: CausalLMOutputWithPast = model(**inputs, labels=labels)
                loss = output.loss
                if is_eggplant:
                    prediction = output.logits[:, patch_count:-1][action_mask].float().log_softmax(-1)
                    kl = torch.nn.functional.kl_div(prediction, reference, reduction="batchmean")
                    loss = cfg.anchor_label_weight * loss + cfg.anchor_kl_weight * kl
                    per_step_kl.append(kl.detach().item())
                    del reference, prediction
                elif stream == 1 and weights is not None:
                    if not (action_mask.sum(dim=1) == weights.numel()).all().item():
                        raise ValueError("Expected one token for each of the seven corrective action components")
                    action_labels = labels[:, 1:][action_mask]
                    action_output = output.logits[:, patch_count:-1][action_mask]
                    per_component = torch.nn.functional.cross_entropy(
                        action_output.float(), action_labels, reduction="none"
                    ).reshape(-1, weights.numel())
                    weighted = (per_component * weights).sum(dim=-1).mean() / weights.sum()
                    loss = 0.25 * loss + 0.75 * weighted

            # Normalize loss to account for gradient accumulation
            normalized_loss = loss / cfg.grad_accumulation_steps

            # Backward pass
            normalized_loss.backward()

            # Compute Accuracy and L1 Loss for Logging
            action_logits = output.logits[:, patch_count:-1]
            action_preds = action_logits.argmax(dim=2)
            action_gt = batch["labels"][:, 1:].to(action_preds.device)
            mask = action_gt > action_tokenizer.action_token_begin_idx

            # Compute Accuracy
            correct_preds = (action_preds == action_gt) & mask
            action_accuracy = correct_preds.sum().float() / mask.sum().float()

            # Compute L1 Loss on Predicted (Continuous) Actions
            continuous_actions_pred = torch.tensor(
                action_tokenizer.decode_token_ids_to_actions(action_preds[mask].cpu().numpy())
            )
            continuous_actions_gt = torch.tensor(
                action_tokenizer.decode_token_ids_to_actions(action_gt[mask].cpu().numpy())
            )
            action_l1_loss = torch.nn.functional.l1_loss(continuous_actions_pred, continuous_actions_gt)

            # Store recent train metrics
            recent_losses.append(loss.item())
            recent_action_accuracies.append(action_accuracy.item())
            recent_l1_losses.append(action_l1_loss.item())

            # Compute smoothened train metrics
            #   =>> Equal to current step metrics when not using gradient accumulation
            #   =>> Otherwise, equal to the average of metrics observed over micro-batches used for gradient accumulation
            smoothened_loss = sum(recent_losses) / len(recent_losses)
            smoothened_action_accuracy = sum(recent_action_accuracies) / len(recent_action_accuracies)
            smoothened_l1_loss = sum(recent_l1_losses) / len(recent_l1_losses)

            if (batch_idx + 1) % cfg.grad_accumulation_steps != 0:
                continue
            optimizer.step()
            optimizer.zero_grad()
            completed_steps += 1
            progress.update()

            if distributed_state.is_main_process and (completed_steps == 1 or completed_steps % 10 == 0):
                kl_note = f" eggplant_kl {sum(per_step_kl) / len(per_step_kl):.5f}" if per_step_kl else ""
                print(
                    f"[train] step {completed_steps} loss {smoothened_loss:.5f} "
                    f"action_acc {smoothened_action_accuracy:.4f} l1 {smoothened_l1_loss:.4f}{kl_note}",
                    flush=True,
                )
                wandb.log(
                    {
                        "train_loss": smoothened_loss,
                        "action_accuracy": smoothened_action_accuracy,
                        "l1_loss": smoothened_l1_loss,
                    },
                    step=completed_steps,
                )

            per_step_kl.clear()

            should_save = completed_steps % cfg.save_steps == 0 or completed_steps in save_at
            if should_save and completed_steps < cfg.max_steps:
                if distributed_state.is_main_process:
                    save_dir = adapter_dir if cfg.use_lora else run_dir
                    if not cfg.save_latest_checkpoint_only:
                        save_dir = save_dir / f"step-{completed_steps}"
                    if anchored:
                        vla.save_pretrained(save_dir, selected_adapters=["default"])
                    else:
                        vla.save_pretrained(save_dir)
                if distributed:
                    dist.barrier()

            if completed_steps == cfg.max_steps:
                break

    if completed_steps != cfg.max_steps:
        raise RuntimeError(f"Expected {cfg.max_steps} optimizer steps, got {completed_steps}")

    # LoRA uses its own adapter directory. A full fine-tune saves its model in the run directory.
    if distributed_state.is_main_process:
        save_dir = adapter_dir if cfg.use_lora else run_dir
        if anchored:
            vla.save_pretrained(save_dir, selected_adapters=["default"])
        else:
            vla.save_pretrained(save_dir)
        processor.save_pretrained(run_dir)
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)
        print(f"Saved final checkpoint at: {save_dir}")
    if distributed:
        dist.barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    finetune()
