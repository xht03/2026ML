# X-VLA-WidowX LoRA B-Class Formal Evaluation

## Summary

- **Base model**: `2toINF/X-VLA-WidowX` (HF revision `8d7ea1aaa948665d44129a3ff488629b955fc0f9`, 879.48M params)
- **Fine-tuning**: LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `all-linear`; 16.38M / 895.86M trainable, 1.83%), 600 steps (`best_val` at step 400, val loss `0.2972`, 14.9 min on single RTX 5090, `<10 GB` VRAM)
- **Simulation environment**: Standard unmodified `SimplerEnv` WidowX Visual Matching (`widowx_sink_camera_setup` unchanged; absolute pose controller registered in `scripts/xvla_utils.py`)
- **Evaluation protocol**: Independent processes, locked formal states (`formal/eval_states.json`, identical to OpenVLA V8), `action_horizon=8`, `denoising_steps=10`, gripper thresholds `T1=0.7 / T2=0.8`

| Model | T1 (`widowx_spoon_on_towel`) | T2 (`widowx_put_eggplant_in_basket`) | B-SimplerScore | Delta |
| --- | ---: | ---: | ---: | ---: |
| Base (`2toINF/X-VLA-WidowX`) | 9 / 10 (90.0%) | 0 / 10 (0.0%) | 45.0 | — |
| Final (`X-VLA + LoRA step-400`) | 7 / 10 (70.0%) | 10 / 10 (100.0%) | 85.0 | +40.0 pp |

## Weights Download

- Final LoRA adapter archive (`58 MB`, SHA-256 `2017dc052ff46c254e0db8539e338799f06c4413c5bddef53a06db71304719db`):
  `https://media.githubusercontent.com/media/xht03/2026ML/course-xvla-weights/xvla-widowx-lora-r16-step400.zip`

## Reproduction

1. Download the base model `2toINF/X-VLA-WidowX` (revision `8d7ea1aaa948665d44129a3ff488629b955fc0f9`) and extract `xvla-widowx-lora-r16-step400.zip` into `checkpoints/xvla_lora/run2/best_val`.
2. Install X-VLA isolated dependencies (`transformers==4.51.3`, `timm==1.0.12`, `einops==0.8.1`) into `third_party/xvla_deps`.
3. Run formal evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 bash results/course-xvla-b/formal/reproduce.sh \
  results/dev/course-xvla-b-rerun <base_model_dir> checkpoints/xvla_lora/run2/best_val
```

## Key Scripts

- `scripts/xvla_utils.py`: Gimbal-lock-free 6D rotation encoding (`R_xvla = R_env @ Ry(-pi/2)`), absolute-pose controller registration, and `XvlaPolicy` wrapper
- `scripts/collect_xvla_data.py`: Seed-isolated simulation trajectory collection (`train/val` disjoint from `dev` and `formal`)
- `scripts/train_xvla_lora.py`: Native Flow Matching LoRA training and validation checkpointing
- `scripts/evaluate_xvla_b.py`: Independent-process B-Class evaluation with full MP4 recording and CSV/JSON logging
