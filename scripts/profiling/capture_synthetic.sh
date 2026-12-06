#!/usr/bin/env bash
set -eo pipefail

collector=${1:-auto}
case "$collector" in
  auto|nsys|torch) ;;
  *) printf 'Usage: bash %s [auto|nsys|torch]\n' "$0" >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh
source envs/lingbot/bin/activate

nsys_bin=${NSYS_BIN:-$(command -v nsys || true)}
if [[ -z "$nsys_bin" && -x /usr/local/cuda/bin/nsys ]]; then
  nsys_bin=/usr/local/cuda/bin/nsys
fi
if [[ -z "$nsys_bin" && -x /usr/local/cuda-13.0/bin/nsys ]]; then
  nsys_bin=/usr/local/cuda-13.0/bin/nsys
fi
if [[ "$collector" == nsys && -z "$nsys_bin" ]]; then
  printf 'nsys was not found. Set NSYS_BIN or run with collector auto.\n' >&2
  exit 1
fi

nvidia-smi
gpu0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu0,$gpu1"

mkdir -p results
out=$(mktemp -d "$PWD/results/moe_ep_trace_$(date +%Y%m%d_%H%M%S)_XXXXXX")
nvidia-smi topo -m > "$out/topology.txt"
printf 'Capture directory: %s\n' "$out"

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM,NET
launch=(python -B -m torch.distributed.run --standalone --nproc-per-node=2 --module scripts.profiling.profile_synthetic)

capture_nsys() {
  local routing=$1
  local base="$out/$routing"
  shift

  "$nsys_bin" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --output "$base" "$@" --collector nsys \
    2>&1 | tee "${base}_nsys.log" || return 1
  [[ -s "${base}.nsys-rep" ]] || return 1

  "$nsys_bin" stats --report nvtx_pushpop_trace,nvtx_gpu_proj_trace,cuda_gpu_trace \
    --format csv --timeunit nsec --output "$base" "${base}.nsys-rep" \
    2>&1 | tee "${base}_stats.log" || return 1

  local paired="${base}_paired.json"
  if python -B -m scripts.profiling.summarize_synthetic "${base}_nvtx_gpu_proj_trace.csv" \
    --sqlite "${base}.sqlite" --routing "$routing" --iters 5 > "${paired}.tmp"; then
    mv -- "${paired}.tmp" "$paired"
    cat -- "$paired"
  else
    rm -f -- "${paired}.tmp"
    printf 'Nsight report saved at %s. Pairing failed; raw data is still available.\n' "${base}.nsys-rep" >&2
  fi
}

for routing in natural skew-rank1; do
  export NCCL_DEBUG_FILE="$out/${routing}_nccl.%p.log"
  args=(--routing "$routing" --tokens 2048 --warmup 10 --iters 5 --out-dir "$out")
  if [[ "$collector" != torch && -n "$nsys_bin" ]]; then
    if capture_nsys "$routing" "${launch[@]}" "${args[@]}"; then
      continue
    fi
    if [[ "$collector" == nsys ]]; then
      exit 1
    fi
    printf 'Nsight capture or export failed for %s. Trying PyTorch Profiler.\n' "$routing" >&2
  fi

  "${launch[@]}" "${args[@]}" --collector torch 2>&1 | tee "$out/${routing}_torch.log"
  for rank in 0 1; do
    test -s "$out/${routing}_rank${rank}.trace.json"
  done
done

printf 'Results: %s\n' "$out"
