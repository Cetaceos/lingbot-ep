# 脚本目录和旧名对照

从仓库根目录运行 Python 入口。普通入口用 `python -m scripts.<目录>.<模块>`，双进程入口用 `python -m torch.distributed.run --nproc-per-node=2 --module scripts.<目录>.<模块>`。Shell 启动器会自行定位仓库根目录。

| 目录 | 用途 |
| --- | --- |
| `scripts/moe/` | MoE 参考实现、专家并行、训练 checkpoint |
| `scripts/checks/` | 路由与前向、梯度、原生动作 loss 的正确性校验 |
| `scripts/inputs/` | 下载实验输入、转换 RoboTwin、导出权重、捕获激活 |
| `scripts/benchmarks/` | 合成基准、真实激活回放、专家放置和计算 A/B |
| `scripts/training/` | 单层训练、完整动作栈、重叠 A/B 的运行入口 |
| `scripts/profiling/` | 采集时间线和汇总 Nsight 结果 |

服务器运行日志、补丁归档和 [服务器复现记录](server-reproduction.json) 使用生成当时的文件名。用下表定位本机现在的脚本。

| 旧文件名（均在 `scripts/` 下） | 当前路径 |
| --- | --- |
| `benchmark_moe.py` | [`scripts/benchmarks/benchmark_synthetic.py`](../scripts/benchmarks/benchmark_synthetic.py) |
| `replay_lingbot_moe_layer.py` | [`scripts/benchmarks/replay_layer.py`](../scripts/benchmarks/replay_layer.py) |
| `lingbot_level2.py` | [`scripts/benchmarks/replay_tools.py`](../scripts/benchmarks/replay_tools.py) |
| `run_moe_placement_ab.sh` | [`scripts/benchmarks/run_placement_ab.sh`](../scripts/benchmarks/run_placement_ab.sh) |
| `run_lingbot_real_expert_ab.sh` | [`scripts/benchmarks/run_real_expert_ab.sh`](../scripts/benchmarks/run_real_expert_ab.sh) |
| `run_lingbot_real_replay.sh` | [`scripts/benchmarks/run_real_replay.sh`](../scripts/benchmarks/run_real_replay.sh) |
| `check_moe_expert_parallel.py` | [`scripts/checks/check_inference_ep.py`](../scripts/checks/check_inference_ep.py) |
| `check_lingbot_native_action_ep.py` | [`scripts/checks/check_native_action_ep.py`](../scripts/checks/check_native_action_ep.py) |
| `check_lingbot_native_action_loss.py` | [`scripts/checks/check_native_action_loss.py`](../scripts/checks/check_native_action_loss.py) |
| `check_moe_reference.py` | [`scripts/checks/check_reference.py`](../scripts/checks/check_reference.py) |
| `check_lingbot_training_ep.py` | [`scripts/checks/check_training_ep.py`](../scripts/checks/check_training_ep.py) |
| `check_lingbot_two_layer_ep.py` | [`scripts/checks/check_two_layer_ep.py`](../scripts/checks/check_two_layer_ep.py) |
| `capture_lingbot_moe_hidden.py` | [`scripts/inputs/capture_hidden_states.py`](../scripts/inputs/capture_hidden_states.py) |
| `convert_robotwin_sample.py` | [`scripts/inputs/convert_robotwin.py`](../scripts/inputs/convert_robotwin.py) |
| `export_lingbot_moe_layer.py` | [`scripts/inputs/export_moe_layer.py`](../scripts/inputs/export_moe_layer.py) |
| `fetch_lingbot_level2_inputs.py` | [`scripts/inputs/fetch_inputs.py`](../scripts/inputs/fetch_inputs.py) |
| `moe_batched_experts.py` | [`scripts/moe/batched_experts.py`](../scripts/moe/batched_experts.py) |
| `moe_expert_parallel_training.py` | [`scripts/moe/expert_parallel_training.py`](../scripts/moe/expert_parallel_training.py) |
| `moe_expert_parallel.py` | [`scripts/moe/expert_parallel.py`](../scripts/moe/expert_parallel.py) |
| `moe_reference.py` | [`scripts/moe/reference.py`](../scripts/moe/reference.py) |
| `moe_ep_training_checkpoint.py` | [`scripts/moe/training_checkpoint.py`](../scripts/moe/training_checkpoint.py) |
| `capture_moe_ep_profile.sh` | [`scripts/profiling/capture_synthetic.sh`](../scripts/profiling/capture_synthetic.sh) |
| `profile_moe_ep.py` | [`scripts/profiling/profile_synthetic.py`](../scripts/profiling/profile_synthetic.py) |
| `summarize_lingbot_real_experts.py` | [`scripts/profiling/summarize_real_experts.py`](../scripts/profiling/summarize_real_experts.py) |
| `summarize_moe_ep_profile.py` | [`scripts/profiling/summarize_synthetic.py`](../scripts/profiling/summarize_synthetic.py) |
| `summarize_lingbot_native_ep_trace.py` | [`scripts/profiling/summarize_training.py`](../scripts/profiling/summarize_training.py) |
| `run_lingbot_training_ep.sh` | [`scripts/training/run_layer_training.sh`](../scripts/training/run_layer_training.sh) |
| `run_lingbot_native_ep_36.sh` | [`scripts/training/run_native_ep.sh`](../scripts/training/run_native_ep.sh) |
| `run_lingbot_native_ep_overlap_ab.py` | [`scripts/training/run_overlap_ab.py`](../scripts/training/run_overlap_ab.py) |
