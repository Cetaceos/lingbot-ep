#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env.sh

gpu0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu0,$gpu1"
export QWEN3VL_PATH="$PWD/models/Qwen3-VL-4B-Instruct"

mkdir -p results
out=$(mktemp -d "$PWD/results/lingbot_native_action_ep_36layers_monitored_XXXXXX")
printf 'Run log: %s/run.log\nGPU log: %s/gpu.log\n' "$out" "$out"

capture=()
if [[ ${1:-} == --nsys ]]; then
  shift
  nsys_bin=${NSYS_BIN:-$(command -v nsys || true)}
  if [[ -z "$nsys_bin" && -x /usr/local/cuda/bin/nsys ]]; then
    nsys_bin=/usr/local/cuda/bin/nsys
  fi
  if [[ -z "$nsys_bin" && -x /usr/local/cuda-13.0/bin/nsys ]]; then
    nsys_bin=/usr/local/cuda-13.0/bin/nsys
  fi
  if [[ -z "$nsys_bin" ]]; then
    printf 'Nsight Systems CLI was not found. Set NSYS_BIN to its path.\n' >&2
    exit 1
  fi
  profile_steps=${LINGBOT_EP_PROFILE_STEPS:-3}
  if [[ ! "$profile_steps" =~ ^[1-9][0-9]*$ ]]; then
    printf 'LINGBOT_EP_PROFILE_STEPS must be a positive integer.\n' >&2
    exit 2
  fi
  capture=("$nsys_bin" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
           --capture-range=cudaProfilerApi --capture-range-end=stop --output "$out/training")
  set -- "$@" --profile-steps "$profile_steps"
fi

snapshot() {
  printf '\n[%s]\n' "$(date --iso-8601=seconds)"
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,memory.used,memory.free --format=csv
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
  printf 'Local worker PID PPID COMMAND\n'
  ps -eo pid,ppid,comm,args | awk '/[c]heck_lingbot_native_action_ep[.]py/ {print $1, $2, $3}'
}

snapshot > "$out/gpu.log" 2>&1
for gpu in "$gpu0" "$gpu1"; do
  pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$pids" ]]; then
    printf 'GPU %s is in use. Compute PIDs:\n%s\n' "$gpu" "$pids" | tee "$out/run.log" >&2
    exit 1
  fi
done

(
  trap 'exit 0' TERM
  while sleep 2; do
    snapshot
  done
) >> "$out/gpu.log" 2>&1 &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true; wait "$sampler_pid" 2>/dev/null || true' EXIT

repo="$PWD/code/lingbot-vla-v2"
py="$PWD/envs/lingbot_capture/bin/python"
timeout --signal=INT --kill-after=45s 25m \
  "${capture[@]}" "$py" -B -m torch.distributed.run \
  --standalone --nproc-per-node=2 --max-restarts=0 \
  "$PWD/scripts/check_lingbot_native_action_ep.py" \
  --repo "$repo" \
  --checkpoint "$PWD/models/robotwin/checkpoints/global_step_50000/hf_ckpt" \
  --data "$PWD/datasets/robotwin_validation" \
  --norm-path "$repo/assets/norm_stats/robotwin.json" \
  --dataset-index 0 --expert-compute segments --moe-layers 36 --offload-reference "$@" \
  2>&1 | tee "$out/run.log"

if ((${#capture[@]})); then
  sqlite="$out/training.sqlite"
  "$nsys_bin" export --type=sqlite --output="$sqlite" "$out/training.nsys-rep"
  if [[ ! -s "$sqlite" ]]; then
    printf 'Nsight export did not produce %s\n' "$sqlite" >&2
    exit 1
  fi
  "$py" -B "$PWD/scripts/summarize_lingbot_native_ep_trace.py" "$sqlite" --steps "$profile_steps" \
    | tee "$out/training_overlap.json"
  printf 'Nsight report: %s/training.nsys-rep\nOverlap summary: %s/training_overlap.json\n' "$out" "$out"
fi
