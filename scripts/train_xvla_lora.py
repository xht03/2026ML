"""LoRA fine-tuning script for 2toINF/X-VLA-WidowX on isolated SimplerEnv trajectories."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoProcessor
from peft import LoraConfig, get_peft_model

from xvla_utils import EGGPLANT, INIT_ROT6D, SPOON


class XvlaTrajectoryDataset(Dataset):
    """Frame-level 30-step action-chunk dataset built from complete-trajectory splits."""

    def __init__(
        self,
        data_root: Path,
        split: str,
        num_actions: int = 30,
        proprio_noise_std: float = 0.0,
        t0_weight: float = 2.0,
        task_weights: dict[str, float] | None = None,
    ):
        assert split in ("train", "val")
        self.num_actions = num_actions
        self.proprio_noise_std = proprio_noise_std
        self.trajs: list[dict] = []
        self.samples: list[tuple[int, int]] = []
        self.sample_weights: list[float] = []
        self.task_frame_counts: dict[str, int] = {}
        self.task_traj_counts: dict[str, int] = {}

        tw = task_weights or {EGGPLANT: 1.0, SPOON: 1.0}
        for task in (EGGPLANT, SPOON):
            task_dir = data_root / task
            summary = json.loads((task_dir / "collection_summary.json").read_text(encoding="utf-8"))
            traj_ids = summary[f"{split}_trajectories"]
            self.task_traj_counts[task] = len(traj_ids)
            n_frames = 0
            for tid in traj_ids:
                tdir = task_dir / tid
                meta = json.loads((tdir / "meta.json").read_text(encoding="utf-8"))
                st = np.load(tdir / "states.npz")
                T = int(meta["steps"])
                traj_rec = {
                    "task": task,
                    "traj_id": tid,
                    "instruction": meta["instruction"],
                    "frames_dir": tdir / "frames",
                    "tcp_rel_p": st["tcp_rel_p"],
                    "rot6d": st["rot6d"],
                    "gripper_cmd": st["gripper_cmd"],
                    "steps": T,
                }
                idx = len(self.trajs)
                self.trajs.append(traj_rec)
                for t in range(T):
                    self.samples.append((idx, t))
                    w = tw.get(task, 1.0) * (t0_weight if t == 0 else 1.0)
                    self.sample_weights.append(w)
                    n_frames += 1
            self.task_frame_counts[task] = n_frames

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int) -> dict:
        traj_idx, t = self.samples[item]
        tr = self.trajs[traj_idx]
        T = tr["steps"]
        img = Image.open(tr["frames_dir"] / f"{t:04d}.png").convert("RGB")

        proprio = np.zeros(20, dtype=np.float32)
        proprio[0:3] = tr["tcp_rel_p"][t]
        if self.proprio_noise_std > 0.0:
            proprio[0:3] += np.random.normal(0.0, self.proprio_noise_std, size=3).astype(np.float32)
        if t == 0:
            proprio[3:9] = INIT_ROT6D
        else:
            proprio[3:9] = tr["rot6d"][t]
        proprio[9] = 0.0

        action = np.zeros((self.num_actions, 20), dtype=np.float32)
        for k in range(self.num_actions):
            pose_idx = min(t + 1 + k, T)
            action[k, 0:3] = tr["tcp_rel_p"][pose_idx]
            action[k, 3:9] = tr["rot6d"][pose_idx]
            action[k, 9] = tr["gripper_cmd"][t + k] if (t + k) < T else 0.0

        return {
            "image": img,
            "instruction": tr["instruction"],
            "proprio": proprio,
            "action": action,
            "task": tr["task"],
        }


def make_collate_fn(processor):
    def collate(batch: list[dict]) -> dict:
        images = [[b["image"]] for b in batch]
        texts = [b["instruction"] for b in batch]
        proc_out = processor(images=images, language_instruction=texts)
        return {
            "input_ids": proc_out["input_ids"],
            "image_input": proc_out["image_input"],
            "image_mask": proc_out["image_mask"],
            "proprio": torch.from_numpy(np.stack([b["proprio"] for b in batch], axis=0)),
            "action": torch.from_numpy(np.stack([b["action"] for b in batch], axis=0)),
            "domain_id": torch.zeros(len(batch), dtype=torch.long),
        }
    return collate


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_val(model, val_loader, device, val_seed: int = 20261213) -> dict[str, float]:
    model.eval()
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state(device)
    torch.manual_seed(val_seed)
    torch.cuda.manual_seed_all(val_seed)

    totals = {"position_loss": 0.0, "rotate6D_loss": 0.0, "gripper_loss": 0.0, "total_loss": 0.0}
    n_samples = 0
    for batch in val_loader:
        bsz = batch["input_ids"].size(0)
        inp = {
            k: v.to(device, dtype=torch.float32 if v.is_floating_point() else v.dtype)
            for k, v in batch.items()
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            losses = model(**inp)
            total = sum(losses.values())
        for k in ("position_loss", "rotate6D_loss", "gripper_loss"):
            totals[k] += float(losses[k].item()) * bsz
        totals["total_loss"] += float(total.item()) * bsz
        n_samples += bsz

    torch.set_rng_state(rng_cpu)
    torch.cuda.set_rng_state(rng_cuda, device)
    model.train()
    return {k: round(v / max(1, n_samples), 5) for k, v in totals.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default=str(Path.home() / "MLwork/downloads/xvla-widowx"))
    p.add_argument("--data-root", type=Path, default=Path("data/xvla_sim"))
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/xvla_lora/run1"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--proprio-noise-std", type=float, default=0.002)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-steps", default="200,400,600")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_cfg).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total_params:,} ({100.0*trainable/total_params:.2f}%)", flush=True)

    train_ds = XvlaTrajectoryDataset(
        args.data_root,
        split="train",
        proprio_noise_std=args.proprio_noise_std,
        t0_weight=2.0,
        task_weights={EGGPLANT: 1.0, SPOON: 1.0},
    )
    val_ds = XvlaTrajectoryDataset(args.data_root, split="val", proprio_noise_std=0.0)
    print(
        f"Train trajs={train_ds.task_traj_counts} frames={train_ds.task_frame_counts} (total {len(train_ds)}) | "
        f"Val trajs={val_ds.task_traj_counts} frames={val_ds.task_frame_counts} (total {len(val_ds)})",
        flush=True,
    )

    collate = make_collate_fn(processor)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(train_ds.sample_weights, dtype=torch.double),
        num_samples=args.steps * args.batch_size * args.grad_accum + args.batch_size * 4,
        replacement=True,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2, collate_fn=collate, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate, pin_memory=True
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    save_steps = {int(s.strip()) for s in args.save_steps.split(",") if s.strip()}
    config_record = {
        "base_model": "2toINF/X-VLA-WidowX",
        "base_revision": "8d7ea1aaa948665d44129a3ff488629b955fc0f9",
        "trainable_params": trainable,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable / total_params, 4),
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "target_modules": "all-linear"},
        "optimizer": {"type": "AdamW", "lr": args.lr, "min_lr": args.min_lr, "warmup_steps": args.warmup_steps, "weight_decay": args.weight_decay},
        "steps": args.steps,
        "micro_batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "proprio_noise_std": args.proprio_noise_std,
        "seed": args.seed,
        "train_trajs": train_ds.task_traj_counts,
        "train_frames": train_ds.task_frame_counts,
        "val_trajs": val_ds.task_traj_counts,
        "val_frames": val_ds.task_frame_counts,
        "gpu": torch.cuda.get_device_name(device),
    }
    (args.output_dir / "train_config.json").write_text(json.dumps(config_record, indent=2) + "\n", encoding="utf-8")

    log_jsonl = args.output_dir / "train_log.jsonl"
    log_txt = args.output_dir / "train_log.txt"

    def log_entry(entry: dict, line: str):
        print(line, flush=True)
        with log_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        with log_txt.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    val0 = evaluate_val(model, val_loader, device)
    log_entry({"step": 0, "event": "val", **val0}, f"step=0000 [VAL] {val0}")
    best_val = val0["total_loss"]

    train_iter = iter(train_loader)
    model.train()
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        lr_now = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        acc_losses = {"position_loss": 0.0, "rotate6D_loss": 0.0, "gripper_loss": 0.0, "total_loss": 0.0}
        for _ in range(args.grad_accum):
            batch = next(train_iter)
            inp = {
                k: v.to(device, dtype=torch.float32 if v.is_floating_point() else v.dtype)
                for k, v in batch.items()
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                losses = model(**inp)
                total = sum(losses.values())
                scaled = total / args.grad_accum
            scaled.backward()
            for k in ("position_loss", "rotate6D_loss", "gripper_loss"):
                acc_losses[k] += float(losses[k].item()) / args.grad_accum
            acc_losses["total_loss"] += float(total.item()) / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()

        if step % 20 == 0 or step == 1:
            elapsed = round(time.monotonic() - t0, 1)
            rounded = {k: round(v, 5) for k, v in acc_losses.items()}
            log_entry(
                {"step": step, "event": "train", "lr": round(lr_now, 7), "grad_norm": round(grad_norm, 3), "elapsed_s": elapsed, **rounded},
                f"step={step:04d}/{args.steps} lr={lr_now:.2e} loss={rounded['total_loss']:.4f} "
                f"(pos={rounded['position_loss']:.4f} rot={rounded['rotate6D_loss']:.4f} grip={rounded['gripper_loss']:.4f}) "
                f"gnorm={grad_norm:.2f} elapsed={elapsed}s",
            )

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_val(model, val_loader, device)
            elapsed = round(time.monotonic() - t0, 1)
            is_best = val_m["total_loss"] < best_val
            if is_best:
                best_val = val_m["total_loss"]
                model.save_pretrained(args.output_dir / "best_val")
                (args.output_dir / "best_val_meta.json").write_text(
                    json.dumps({"step": step, **val_m}, indent=2) + "\n", encoding="utf-8"
                )
            tag = "*BEST*" if is_best else ""
            log_entry(
                {"step": step, "event": "val", "is_best": is_best, "elapsed_s": elapsed, **val_m},
                f"step={step:04d} [VAL] total={val_m['total_loss']:.4f} "
                f"(pos={val_m['position_loss']:.4f} rot={val_m['rotate6D_loss']:.4f} grip={val_m['gripper_loss']:.4f}) {tag}",
            )

        if step in save_steps:
            model.save_pretrained(args.output_dir / f"step-{step:04d}")

    total_elapsed = round(time.monotonic() - t0, 1)
    print(f"Training complete in {total_elapsed}s. Best val total_loss={best_val:.5f}", flush=True)


if __name__ == "__main__":
    main()
