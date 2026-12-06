#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
action=${1:-check}
case "$action" in
  check)
    capture_python=${LINGBOT_CAPTURE_PYTHON:-"$PWD/envs/lingbot_capture/bin/python"}
    if [[ -x "$capture_python" ]]; then
      exec "$capture_python" -B -m scripts.benchmarks.replay_tools check
    fi
    exec envs/lingbot/bin/python -B -m scripts.benchmarks.replay_tools check
    ;;
  capture)
    checkpoint=${2:-"$PWD/models/robotwin/checkpoints/global_step_50000/hf_ckpt"}
    dataset=${3:-"$PWD/datasets/robotwin_validation"}
    repo="$PWD/code/lingbot-vla-v2"
    capture_python=${LINGBOT_CAPTURE_PYTHON:-"$PWD/envs/lingbot_capture/bin/python"}
    if [[ ! -d "$checkpoint" || ! -s "$dataset/meta/info.json" ]]; then
      printf 'Missing checkpoint or trajectory data. Run %s check first.\n' "$0" >&2
      printf 'Checkpoint: %s\nDataset: %s\n' "$checkpoint" "$dataset" >&2
      exit 1
    fi
    if [[ ! -x "$capture_python" ]]; then
      printf 'Capture Python is missing: %s\n' "$capture_python" >&2
      exit 1
    fi
    ;;
  replay|profile)
    bundle=${2:-"$PWD/models/level2_input/layer0.pt"}
    hidden=${3:-"$PWD/models/level2_input/hidden.pt"}
    if [[ ! -s "$bundle" || ! -s "$hidden" ]]; then
      printf 'Expected both %s and %s\n' "$bundle" "$hidden" >&2
      exit 1
    fi
    ;;
  *) printf 'Usage: %s check | capture [hf_ckpt dataset] | replay [layer0.pt hidden.pt] | profile [layer0.pt hidden.pt [segments|batched]]\n' "$0" >&2; exit 2 ;;
esac

source scripts/env.sh
source envs/lingbot/bin/activate
nvidia-smi
gpu0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
mkdir -p results
out=$(mktemp -d "$PWD/results/lingbot_real_layer0_$(date +%Y%m%d_%H%M%S)_XXXXXX")
printf 'Results: %s\n' "$out"

if [[ "$action" == profile ]]; then
  nsys_bin=${NSYS_BIN:-nsys}
  if ! command -v "$nsys_bin" > /dev/null; then
    printf 'Nsight Systems CLI is missing. Set NSYS_BIN to the full path to nsys.\n' >&2
    exit 1
  fi
  base="$out/real_layer0"
  CUDA_VISIBLE_DEVICES="$gpu0,$gpu1" "$nsys_bin" profile --trace=cuda,nvtx \
    --sample=none --cpuctxsw=none --output "$base" \
    python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
    --module scripts.benchmarks.replay_layer --bundle "$bundle" --hidden "$hidden" \
    --device cuda --trace-iters 5 --ep-local-compute "${4:-segments}" 2>&1 | tee "$out/nsys.log"
  test -s "${base}.nsys-rep"
  "$nsys_bin" stats --report nvtx_pushpop_trace,nvtx_gpu_proj_trace,cuda_gpu_trace \
    --format csv --timeunit nsec --output "$base" "${base}.nsys-rep" \
    2>&1 | tee "$out/nsys_stats.log"
  printf 'Results: %s\n' "$out"
  exit 0
fi

if [[ "$action" == capture ]]; then
  export QWEN3VL_PATH=${QWEN3VL_PATH:-"$PWD/models/Qwen3-VL-4B-Instruct"}
  bundle="$out/layer0.pt"
  hidden="$out/hidden.pt"
  norm_args=()
  if [[ -s "$repo/assets/norm_stats/robotwin.json" ]]; then
    norm_args=(--norm_path "$repo/assets/norm_stats/robotwin.json")
  fi
  CUDA_VISIBLE_DEVICES="" python -B -m scripts.inputs.export_moe_layer \
    --source "$checkpoint" --layer 0 --output "$bundle" 2>&1 | tee "$out/export.log"
  CUDA_VISIBLE_DEVICES="$gpu0" "$capture_python" -B -m scripts.inputs.capture_hidden_states \
    --repo "$repo" --checkpoint "$checkpoint" --data "$dataset" --robot robotwin \
    --layer 0 --samples 8 --samples-per-infer 2 --min-observations 2 --output "$hidden" \
    -- --traj_ids 0 1 --chunk_ret true --max_infer_time 2 "${norm_args[@]}" \
    2>&1 | tee "$out/capture.log"
fi

args=(--bundle "$bundle" --hidden "$hidden" --device cuda --warmup 10 --iters 30 --stage-iters 10)
CUDA_VISIBLE_DEVICES="$gpu0" python -B -m scripts.benchmarks.replay_layer \
  "${args[@]}" | tee "$out/single.jsonl"
CUDA_VISIBLE_DEVICES="$gpu0,$gpu1" python -B -m torch.distributed.run \
  --standalone --nproc-per-node=2 --module scripts.benchmarks.replay_layer \
  "${args[@]}" | tee "$out/ep.jsonl"
python -B -m scripts.benchmarks.replay_tools compare "$out/single.jsonl" "$out/ep.jsonl" \
  | tee "$out/summary.json"
