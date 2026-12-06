#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh
source envs/lingbot/bin/activate

nvidia-smi
gpu0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu0,$gpu1"

mkdir -p results
out=$(mktemp -d "$PWD/results/moe_placement_ab_$(date +%Y%m%d_%H%M%S)_XXXXXX")
launch=(python -B -m torch.distributed.run --standalone --nproc-per-node=2)
"${launch[@]}" --module scripts.checks.check_inference_ep --device cuda \
  --ep-local-compute segments --placement-ab 2>&1 | tee "$out/correctness.log"

for round in 1 2 3 4; do
  if (( round % 2 )); then
    placements=(contiguous split-hot)
  else
    placements=(split-hot contiguous)
  fi
  for placement in "${placements[@]}"; do
    "${launch[@]}" --module scripts.benchmarks.benchmark_synthetic \
      --mode ep --routing skew-rank1 --ep-local-compute segments --placement "$placement" \
      --tokens 2048 --warmup 10 --iters 30 --stage-iters 10 \
      | tee "$out/${placement}_r${round}.jsonl"
  done
done

python -B - "$out" <<'PY' | tee "$out/summary.json"
import json
import sys
from pathlib import Path
from statistics import median

directory = Path(sys.argv[1])
result = {}
paired_records = {}
for placement in ("contiguous", "split-hot"):
    records = []
    for round_number in range(1, 5):
        path = directory / f"{placement}_r{round_number}.jsonl"
        records_in_file = [json.loads(line) for line in path.read_text().splitlines()]
        [record] = [row for row in records_in_file if row["kind"] == "measurement"]
        if (record["placement"], record["total_tokens"], record["logical_remote_bytes_dispatch_and_combine"]) != (
            placement, 2048, 25165824,
        ):
            raise ValueError(f"Unexpected placement experiment record in {path}")
        expected_matrix = [[0, 4096], [0, 4096]] if placement == "contiguous" else [[2048, 2048], [2048, 2048]]
        if record["routes_source_by_destination"] != expected_matrix:
            raise ValueError(f"Unexpected observed routing matrix in {path}")
        records.append(record)
    paired_records[placement] = records
    result[placement] = {
        "rounds": len(records),
        "latency_p50_ms": median(row["latency_p50_ms"] for row in records),
        "tokens_per_second": median(row["tokens_per_second"] for row in records),
        "combine_p50_ms_by_rank": [
            median(row["stage_cuda_p50_ms_by_rank"][rank]["combine"] for row in records)
            for rank in range(2)
        ],
    }
baseline, balanced = paired_records["contiguous"], paired_records["split-hot"]
result["paired_improvement_ms"] = {
    "end_to_end_p50": median(a["latency_p50_ms"] - b["latency_p50_ms"] for a, b in zip(baseline, balanced)),
    "combine_p50_by_rank": [
        median(a["stage_cuda_p50_ms_by_rank"][rank]["combine"] - b["stage_cuda_p50_ms_by_rank"][rank]["combine"]
               for a, b in zip(baseline, balanced))
        for rank in range(2)
    ],
}
print(json.dumps(result, indent=2))
PY

printf 'Results: %s\n' "$out"
