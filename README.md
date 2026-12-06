# LingBot-VLA 2.0 双 GPU 专家并行

用两张 RTX 3090 分摊动作专家计算，解决热点专家集中在一张卡、小矩阵计算频繁启动的问题。项目实现跨卡发送 token、回传专家输出和同步梯度，在 RoboTwin 真实轨迹上验证推理与训练。

## 实测结果

| 实验 | 输入 | 实测结果 |
| --- | --- | --- |
| 分摊热点专家 | 2,048 个合成 token，集中路由到 4 个专家 | 两卡处理的专家输入从 `0 / 8192` 行变为 `4096 / 4096` 行。跨卡张量传输量均为 `24 MiB`，前向 P50 缩短 `1.11 ms`（四组配对差值的中位数） |
| 批量计算专家 | RoboTwin 第 0 层激活，以 FP32 回放 | 408 token 的前向 P50 从 `2.624` 降到 `1.274 ms`（2.06 倍加速）。51 token 从 `2.507` 降到 `1.008 ms`（2.49 倍加速）。每卡专家计算阶段的 CUDA kernel 数从 `144` 降到 `21` |
| 36 层动作训练 | 1 个 RoboTwin 样本，700 个有效动作元素 | 36 层 MoE 输出与单卡参考逐元素一致，动作损失均为 `0.014965384267270565`。最大梯度相对 L2 误差 `7.57e-7`，一步 SGD 更新后参数最大绝对差 `3.73e-9` |
| 通信与计算重叠 | 同一训练样本，按 A、B、B、A 采集，每轮 5 步 | 异步计数两轮中，每卡重叠时间中位数为 `0.27–1.15 ms`。训练步 P50 从 `788.39` 升到 `802.45 ms`，默认采用同步计数 |

P50 即耗时中位数。训练每步取较慢一张卡的耗时。训练验证冻结视觉语言主干，只更新动作 MoE 的参数，主干用 BF16，MoE 用 FP32。第二轮异步计数从第 2 个采样步起出现不同的损失轨迹。

[36 层数值结果](results/public/native_ep_validation.json) · [训练重叠与耗时](results/public/training_overlap_ab.json)

## 数据和实现

从 RoboTwin 2.0 的 `adjust_bottle` 任务选取两条 ALOHA AgileX 轨迹，每条取 64 帧。把三路相机图像、任务指令和关节状态转换为 LeRobot 数据。推理从 4 次真实观测捕获 8 份第 0 层输入，每份 51 个 token，合计 408 个。训练用同一个数据集的第 0 个样本，固定噪声和时间步。

- **发到专家所在的卡。** 每层有 32 个路由专家，每个 token 选 4 个。用 NCCL 的 All-to-All 按目标卡发送 token，算完再回传。源卡按路由权重合并结果。热点实验把 4 个热点专家分到两卡，每卡 2 个。 [专家并行实现](scripts/moe/expert_parallel.py)
- **把小矩阵合成一批算。** 将各专家的输入整理成批量矩阵，在一次回放开始时预打包权重，减少逐专家启动 kernel 的开销。 [批量专家实现](scripts/moe/batched_experts.py)
- **在传回主干前汇总梯度。** 两次 All-to-All 都接入反向传播。两卡先在 FP32 下合并 MoE 输入梯度，再传回 BF16 主干。Router 和共享专家持有副本，反向后同步各自的梯度。 [训练实现](scripts/moe/expert_parallel_training.py) · [36 层校验](scripts/checks/check_native_action_ep.py)

## 复现

### CPU 检查

在 Linux 仓库根目录运行。用合成输入检查单卡路由和双进程派发，覆盖空输入和热点专家集中等情况。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

python -B -m scripts.checks.check_reference --device cpu
python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module scripts.checks.check_inference_ep --device cpu --ep-local-compute both
```

### 双卡验证和计时

实验环境为 Linux、Python 3.12、PyTorch `2.8.0+cu128` 和 NCCL，时间线用 Nsight Systems `2025.3.2` 采集。上游源码置于 `code/lingbot-vla-v2/`，以提交 `be969b8fd117fb70550c5d4bf4bc328211b5b1b6` 为复现起点。环境版本和已核对的源码指纹见 [服务器复现记录](docs/server-reproduction.json)。

| 路径 | 内容 |
| --- | --- |
| `envs/lingbot/` | 单层回放环境 |
| `envs/lingbot_capture/` | 完整策略和 RoboTwin 数据转换环境 |
| `models/robotwin/checkpoints/global_step_50000/hf_ckpt/` | 官方 RoboTwin 权重 |
| `models/Qwen3-VL-4B-Instruct/` | Qwen3-VL 处理器配置 |
| `datasets/robotwin_validation/` | 转换后的 LeRobot 数据 |

`python -m scripts.inputs.fetch_inputs` 查看下载清单，加 `--download` 下载权重、处理器和轨迹。用 `python -m scripts.inputs.convert_robotwin --help` 查看轨迹转换参数。

```bash
cp -n scripts/env.sh.example scripts/env.sh
bash scripts/benchmarks/run_real_replay.sh check
bash scripts/training/run_native_ep.sh --sync-input-gradients
```

单层推理用 `bash scripts/benchmarks/run_real_replay.sh capture` 采集并回放，再用 `scripts/benchmarks/run_real_expert_ab.sh` 对比逐专家与批量计算。训练通过校验后，加 `--nsys --profile-from /path/to/run.log` 复采时间线。用 `python -m scripts.training.run_overlap_ab --help` 查看两组训练日志的输入方式。

[脚本目录与旧名对照](docs/script-layout.md)

## 上游和数据

[LingBot-VLA 2.0](https://github.com/Robbyant/lingbot-vla-v2) · [RoboTwin 权重](https://huggingface.co/robbyant/lingbot-vla-v2-6b-robotwin) · [RoboTwin 2.0 数据](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) · [Qwen3-VL 处理器](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
