#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
bundle=${1:?Usage: bash scripts/benchmarks/run_real_expert_ab.sh layer0.pt hidden.pt}
hidden=${2:?Pass the matching hidden.pt}
if [[ ! -s "$bundle" || ! -s "$hidden" ]]; then
  printf 'Expected readable nonempty checkpoint and activation bundles.\n' >&2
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
out=$(mktemp -d "$PWD/results/lingbot_real_expert_ab_$(date +%Y%m%d_%H%M%S)_XXXXXX")
printf 'Results: %s\n' "$out"
launch=(python -B -m torch.distributed.run --standalone --nproc-per-node=2
  --module scripts.benchmarks.replay_layer --bundle "$bundle" --hidden "$hidden"
  --device cuda --warmup 10 --iters 30 --stage-iters 10)

for workload in pooled sample0; do
  sample=()
  if [[ "$workload" == sample0 ]]; then
    sample=(--sample 0)
  fi
  for round in 1 2 3 4; do
    variants=(segments batched)
    if (( round % 2 == 0 )); then
      variants=(batched segments)
    fi
    for variant in "${variants[@]}"; do
      "${launch[@]}" "${sample[@]}" --ep-local-compute "$variant" \
        | tee "$out/${workload}_${variant}_r${round}.jsonl"
    done
  done
done

python -B - "$out" <<'PY' | tee "$out/summary.json"
import json
import sys
from pathlib import Path
from statistics import median

directory = Path(sys.argv[1])
controls = (
    "activation_sha256", "layer_weights_sha256", "checkpoint_index_sha256", "layer",
    "selected_sample", "replay_dtype", "tokens_by_rank", "routes_by_expert",
    "routes_source_by_destination", "logical_remote_bytes_dispatch_and_combine", "warmup", "iterations",
)


def experts(record, rank):
    return record["stage_cuda_p50_ms_by_rank"][rank]["experts"]


def load(workload, variant, round_number):
    path = directory / f"{workload}_{variant}_r{round_number}.jsonl"
    [record] = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    expected = ("PASS", "official_open_loop", "cuda", 2, variant)
    actual = tuple(record[key] for key in ("status", "input_origin", "device", "world_size", "ep_local_compute"))
    if actual != expected:
        raise ValueError(f"Expected a valid real two-GPU {variant} replay in {path}")
    return record


report = {}
for workload in ("pooled", "sample0"):
    baseline = [load(workload, "segments", rnd) for rnd in range(1, 5)]
    candidate = [load(workload, "batched", rnd) for rnd in range(1, 5)]
    first = baseline[0]
    if first["selected_sample"] != (0 if workload == "sample0" else None):
        raise ValueError(f"Unexpected activation selection for {workload}")
    for row in [*baseline, *candidate]:
        for field in controls:
            if row[field] != first[field]:
                raise ValueError(f"{workload} replays do not match on {field}")
    current = {
        "tokens": first["reference_total_tokens"], "paired_rounds": len(baseline),
        "activation_sha256": first["activation_sha256"],
        "routes_source_by_destination": first["routes_source_by_destination"],
        "logical_remote_bytes_dispatch_and_combine": first["logical_remote_bytes_dispatch_and_combine"],
        "batched_padded_expert_rows_by_rank": candidate[0]["padded_expert_rows_by_rank"],
    }
    for variant, measurements in (("segments", baseline), ("batched", candidate)):
        current[variant] = {
            "latency_p50_ms": median(row["latency_p50_ms"] for row in measurements),
            "latency_p95_ms": median(row["latency_p95_ms"] for row in measurements),
            "experts_p50_ms_by_rank": [median(experts(row, rank) for row in measurements) for rank in (0, 1)],
            "max_abs_vs_single": max(max(row["max_abs_vs_single_by_rank"]) for row in measurements),
            "peak_allocated_mib_by_rank": [median(row["peak_allocated_mib_by_rank"][rank] for row in measurements)
                                           for rank in (0, 1)],
        }
    pairs = list(zip(baseline, candidate, strict=True))
    current["paired_gain_ms"] = {
        "latency_p50": median(a["latency_p50_ms"] - b["latency_p50_ms"] for a, b in pairs),
        "experts_p50_by_rank": [median(experts(a, rank) - experts(b, rank) for a, b in pairs) for rank in (0, 1)],
    }
    report[workload] = current
print(json.dumps(report, indent=2))
PY
printf 'Results: %s\n' "$out"
