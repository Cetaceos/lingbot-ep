# LingBot-VLA 2.0 双 GPU 专家并行实验

本项目使用 PyTorch Distributed 和 NCCL，为 LingBot-VLA 2.0 动作专家实现双 GPU Token Dispatch/Combine、训练反向传播和梯度同步。实验在两张 RTX 3090 上完成，涵盖合成路由、真实激活回放和 RoboTwin 原生动作损失。

## 实测结果

| 实验 | 观测结果 |
| --- | --- |
| 真实单层推理 | FP32 Layer 0 从逐专家计算切换到批量专家计算，408 token 的 P50 为 `2.624 → 1.274 ms`，51 token 的 P50 为 `2.507 → 1.008 ms` |
| 36 层训练正确性 | 单卡参考与双卡 EP 的 action loss 均为 `0.014965384267270565`。36 层前向输出逐元素一致，最大梯度相对 L2 误差 `7.57e-7`，一次 SGD 更新后的参数最大绝对差 `3.73e-9` |
| 训练通信计算重叠 | 四轮交错采集中，异步路由计数可与共享专家计算重叠。训练步 P50 从 `788.39 ms` 到 `802.45 ms`，两次配对差值方向相反，因此默认保留同步计数 |

36 层训练验证固定一个 RoboTwin 样本和噪声，冻结视觉语言主干，只训练动作 MoE 参数，以原生 action loss 做对照。训练速度使用较慢 rank 的每步耗时。两轮 A、两轮 B 各测五步，其中一轮 B 的多步 loss 轨迹出现差异，两个 rank 在各轮内部一致。

[36 层数值验收](results/public/native_ep_validation.json) · [训练重叠 A/B](results/public/training_overlap_ab.json)

脚本按用途放在 `scripts/moe/`、`scripts/checks/`、`scripts/inputs/`、`scripts/benchmarks/`、`scripts/training/` 和 `scripts/profiling/`。Python 命令从仓库根目录以模块方式运行。[目录说明与旧名对照](docs/script-layout.md)

## CPU 快速验证

在 Linux 仓库根目录运行。Python 3.12 和 PyTorch 2.8.0 对应原实验环境。这两项检查使用合成输入。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

python -B -m scripts.checks.check_reference --device cpu
python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module scripts.checks.check_inference_ep --device cpu --ep-local-compute both
```

## 双 GPU 实验入口

完整策略实验使用 Linux、PyTorch `2.8.0+cu128` 和 NCCL，采集用 Nsight Systems `2025.3.2`。按上游安装说明配置独立环境，准备以下路径。

上游可从提交 `be969b8fd117fb70550c5d4bf4bc328211b5b1b6` 开始复现。服务器的策略入口、动作专家、VLA 模型定义及 RoboTwin 归一化配置共四个文件与该公开提交逐字节一致。服务器副本的完整 Git 提交号仍待确认。两套运行环境的实际包版本及脚本指纹见 [服务器复现记录](docs/server-reproduction.json)。

| 路径 | 内容 |
| --- | --- |
| `code/lingbot-vla-v2/` | 上游源码 checkout |
| `envs/lingbot_capture/` | 完整策略和 RoboTwin 数据转换依赖 |
| `envs/lingbot/` | 轻量级 MoE 回放环境 |
| `models/robotwin/checkpoints/global_step_50000/hf_ckpt/` | 官方 RoboTwin checkpoint |
| `models/Qwen3-VL-4B-Instruct/` | Qwen3-VL 处理器配置 |
| `datasets/robotwin_validation/` | 由 RoboTwin 样本生成的本地 LeRobot 数据集 |

`python -m scripts.inputs.fetch_inputs` 可预览和下载 checkpoint、处理器与一份 RoboTwin 轨迹，`python -m scripts.inputs.convert_robotwin` 将轨迹转换成本地数据集。运行完整策略前，用 `bash scripts/benchmarks/run_real_replay.sh check` 检查环境和资产路径。

```bash
cp -n scripts/env.sh.example scripts/env.sh
bash scripts/training/run_native_ep.sh --sync-input-gradients
```

训练验证脚本会打印双卡结果与日志路径。对已通过的运行加 `--nsys --profile-from /path/to/run.log` 可复采训练时间线。`python -m scripts.training.run_overlap_ab` 接收各自通过数值验收的 A、B 日志并生成配对结果。真实 Layer 0 激活采集和回放使用 `scripts/benchmarks/run_real_replay.sh`，批量专家对照使用 `scripts/benchmarks/run_real_expert_ab.sh`。

## 上游和输入来源

[LingBot-VLA 2.0](https://github.com/Robbyant/lingbot-vla-v2) · [RoboTwin checkpoint](https://huggingface.co/robbyant/lingbot-vla-v2-6b-robotwin) · [RoboTwin 2.0 数据集](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) · [Qwen3-VL 处理器](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)。上游代码按 Apache-2.0 发布，各项模型与数据资产按其发布页面获取。
