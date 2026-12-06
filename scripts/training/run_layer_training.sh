#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
bundle=${1:?Usage: bash scripts/training/run_layer_training.sh layer0.pt hidden.pt [checker options]}
hidden=${2:?Pass the matching hidden.pt}
shift 2
if [[ ! -s "$bundle" || ! -s "$hidden" ]]; then
  printf 'Expected both the exported checkpoint layer and the captured activations.\n' >&2
  exit 1
fi
source scripts/env.sh
source envs/lingbot/bin/activate

gpu0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
for gpu in "$gpu0" "$gpu1"; do
  pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$pids" ]]; then
    printf 'GPU %s already has compute processes.\n%s\n' "$gpu" "$pids" >&2
    exit 1
  fi
done
export CUDA_VISIBLE_DEVICES="$gpu0,$gpu1"

mkdir -p results
out=$(mktemp -d "$PWD/results/lingbot_training_ep_$(date +%Y%m%d_%H%M%S)_XXXXXX")
printf 'Results: %s\n' "$out"
python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module scripts.checks.check_training_ep --device cuda --bundle "$bundle" --hidden "$hidden" "$@" \
  2>&1 | tee "$out/run.log"
grep '^{"kind": "lingbot_ep_training_step"' "$out/run.log" > "$out/checks.jsonl"
printf 'Checks: %s/checks.jsonl\n' "$out"
