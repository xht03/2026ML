# B 类期末评测 · OpenVLA V8 step-100

## 成绩与证据

| 任务 | Base | Final | 配对变化 |
| --- | ---: | ---: | --- |
| T1 勺子放到毛巾 | 2/10 | 2/10 | 2 个由失败转成功，2 个由成功转失败 |
| T2 茄子放进篮子 | 2/10 | 8/10 | 6 个由失败转成功，2 个双双成功 |
| B-SimplerScore | 20 | 50 | +30 分 |

[配对总表](paired_report.json) · [Base 逐回合 CSV](base/episodes.csv) · [Final 逐回合 CSV](final/episodes.csv) · [锁定初态](eval_states.json) · [期末报告](../../report/FINAL-V8.pdf)

| 代表回合 | Base | Final |
| --- | --- | --- |
| T1 第 05 回合 | [成功](base/videos/base/spoon_on_towel/episode_05_success.mp4) | [失败](final/videos/final/spoon_on_towel/episode_05_failure.mp4) |
| T2 第 02 回合 | [失败](base/videos/base/put_eggplant_in_basket/episode_02_failure.mp4) | [成功](final/videos/final/put_eggplant_in_basket/episode_02_success.mp4) |

两版每任务各 10 段视频位于 [Base](base/videos/base/) 和 [Final](final/videos/final/) 目录。逐回合表中的 `video` 路径相对于仓库根目录。表中回合号从 0 开始。

## 复现闭环评测

在具备 NVIDIA GPU 与 Vulkan 驱动的 Linux 环境中，按[仓库第 4 节](../../README.md#4-环境)安装 Python 3.10 及依赖。将 SimplerEnv 和 ManiSkill2_real2sim 检出到下列位置与版本，按相应版本的上游说明准备仿真资产。脚本从 `third_party/SimplerEnv/ManiSkill2_real2sim/data/real_inpainting` 读取 WidowX 背景图。

| 组件 | 本实验版本 |
| --- | --- |
| SimplerEnv | `eddb5690749a1e34267807c0f7b5eede323918d7` |
| ManiSkill2_real2sim | `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682` |
| OpenVLA 源码 | `c8f03f48af692657d3060c19588038c7220e9af9` |
| dlimp_openvla | `040105d256bd28866cc6620621a3d5f7b6b91b46` |

```bash
git clone https://github.com/simpler-env/SimplerEnv.git third_party/SimplerEnv
git -C third_party/SimplerEnv checkout eddb5690749a1e34267807c0f7b5eede323918d7
git -C third_party/SimplerEnv submodule update --init ManiSkill2_real2sim
git clone https://github.com/openvla/openvla.git third_party/openvla
git -C third_party/openvla checkout c8f03f48af692657d3060c19588038c7220e9af9
git clone https://github.com/moojink/dlimp_openvla.git third_party/dlimp_openvla
git -C third_party/dlimp_openvla checkout 040105d256bd28866cc6620621a3f7b6b91b46
```

[权重下载及解压](../../checkpoint_link.txt)提供 V8 step-100 和基座模型说明。安装 FFmpeg 并确保它在 PATH 上。若驱动的 NVIDIA ICD 文件位于不同位置，在运行前将 `VK_ICD_FILENAMES` 与 `VK_DRIVER_FILES` 指向该文件。

```bash
CUDA_VISIBLE_DEVICES=0 bash results/course-pure-v8-20261212/reproduce.sh \
  results/dev/course-v8-rerun downloads/openvla-7b checkpoints/course-v8-step100
```

脚本在同一块 GPU 上先后运行 Base、Final，检查锁定配置和 adapter 文件的 SHA-256，以及回合初态、日志和视频。使用当前目录下的新输出路径。Python 默认取 `venv_openvla/bin/python`，可用 `PYTHON_BIN` 指定其他环境的解释器。仅复核现有成绩可直接运行 `python3 results/course-pure-v8-20261212/summarize.py`。

两版共用原生 `bridge_orig` 动作区间、224×224 RGB、同样的提示词和高斯模糊（σ=1.5）。动作尺度为 1，旋转由欧拉角转换为轴角，夹爪输出阈值 0.5 映射至环境的 −1/+1。仿真频率 500 Hz，控制频率 5 Hz，放勺/茄子的上限分别为 60/120 步。T1 的勺子与毛巾及 T2 的茄子使用清单中的固定 XY 偏移。

## V8 训练

[V8 训练参数](training/training_args.txt) · [训练日志](training/train.log) · [数据清单与样本统计](training/) · [开发评测](training/development_results.json)

V8 从 V6 LoRA 继续训练，三个数据流分别为放勺回放、放勺搬运纠正和固定的茄子轨迹。茄子流在训练时使用冻结 V2 的动作 token 分布作为约束。具体数据构建使用 [RLDS 转换器](../../scripts/build_rlds.py)，轻量微调使用 [LoRA 训练入口](../../scripts/train_openvla.py)。训练所用的放勺搬运纠正采集、筛选脚本和对应配置也在 [training](training/) 中。

复训需要清单引用的原始 BridgeData V2 帧、仿真轨迹以及训练起点 V6 和冻结 V2 adapter。归档清单与配置记录了这些输入，评测权重包提供 V8 step-100。拿到原始训练输入后，按以下命令构建数据并复训。将清单指向可访问的素材路径后再运行。

```bash
source scripts/env.sh
T=results/course-pure-v8-20261212/training
for stream in rehearsal corrective eggplant; do
  case "$stream" in
    eggplant) target=data/spoon-rescue/eggplant/tfds ;;
    *) target=data/spoon-transport/$stream/tfds ;;
  esac
  CUDA_VISIBLE_DEVICES="" venv_openvla/bin/python scripts/build_rlds.py \
    --raw data/bridge_subset/raw --manifest "$PWD/$T/$stream/manifest.json" --tfds-dir "$target"
done
mapfile -t options < "$T/training_args.txt"
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=0 venv_openvla/bin/python -u \
  scripts/train_openvla.py "${options[@]}" \
  --run_root_dir checkpoints/course-v8-retrain/runs \
  --adapter_tmp_dir checkpoints/course-v8-retrain/adapters
```

训练记录保留了原运行目录。准备复训环境时，将 [OpenVLA 数据适配补丁](../../patches/openvla-bridge.patch) 应用到 `third_party/openvla`。
