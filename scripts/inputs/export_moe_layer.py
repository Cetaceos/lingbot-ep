"""Export only one LingBot action-layer MoE from indexed Safetensors shards."""

import argparse
import hashlib
import json
import math
import re
import struct
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import torch

from scripts.moe.reference import MoeConfig


MIRROR = "https://modelscope.cn/models/robbyant/lingbot-vla-v2-6b/resolve/06dc3bdd941a2540c59034f18de5604017ecc0f4"
INDEX = "model.safetensors.index.json"
DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def index_digest(index):
    return hashlib.sha256(json.dumps(index["weight_map"], sort_keys=True).encode()).hexdigest()


class Shards:
    def __init__(self, source):
        self.source = str(source)
        self.remote = self.source.startswith("https://")
        if self.remote:
            self.source = self.source.rstrip("/")
        self.headers = {}
        self.sizes = {}
        self.tags = {}

    def index(self):
        if not self.remote:
            directory = Path(self.source)
            if not directory.is_dir():
                raise FileNotFoundError(f"Checkpoint directory does not exist: {directory}. Set --source to the actual hf_ckpt path.")
            index_path = directory / INDEX
            if index_path.is_file():
                return json.loads(index_path.read_bytes())
            files = sorted(directory.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"No {INDEX} or .safetensors files found directly in {directory}.")

            weight_map = {}
            for path in files:
                _, header = self.header(path.name)
                for key in header:
                    if key == "__metadata__":
                        continue
                    if key in weight_map:
                        raise ValueError(f"Tensor appears in multiple local shards: {key}")
                    weight_map[key] = path.name
            return {"weight_map": weight_map}
        with urlopen(f"{self.source}/{INDEX}", timeout=60) as response:
            return json.loads(response.read(4 * 1024**2 + 1))

    def read(self, shard, start, count):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard name: {shard!r}")
        if count <= 0 or count > 256 * 1024**2 or start < 0:
            raise ValueError(f"Unexpected range for {shard}: {start}+{count}")
        end = start + count - 1
        if self.remote:
            request = Request(f"{self.source}/{quote(shard)}", headers={"Range": f"bytes={start}-{end}"})
            with urlopen(request, timeout=90) as response:
                match = re.fullmatch(rf"bytes {start}-{end}/(\d+)", response.headers.get("Content-Range", ""))
                if response.status != 206 or match is None:
                    raise RuntimeError(f"Server did not honor the exact byte range for {shard}")
                size = int(match.group(1))
                tag = response.headers.get("ETag")
                if self.sizes.setdefault(shard, size) != size or self.tags.setdefault(shard, tag) != tag:
                    raise RuntimeError(f"Shard changed between range requests: {shard}")
                data = bytearray(response.read(count + 1))
        else:
            path = Path(self.source) / shard
            self.sizes.setdefault(shard, path.stat().st_size)
            with path.open("rb") as handle:
                handle.seek(start)
                data = bytearray(handle.read(count))
        if len(data) != count:
            raise EOFError(f"Short read for {shard} at {start}")
        return data

    def header(self, shard):
        if shard not in self.headers:
            size, = struct.unpack("<Q", self.read(shard, 0, 8))
            if size > 16 * 1024**2:
                raise ValueError(f"Unexpected Safetensors header length in {shard}: {size}")
            self.headers[shard] = (size + 8, json.loads(self.read(shard, 8, size)))
        return self.headers[shard]

    def tensor(self, shard, key, digest=None):
        base, header = self.header(shard)
        info = header[key]
        left, right = info["data_offsets"]
        dtype = DTYPES[info["dtype"]]
        shape = info["shape"]
        if left < 0 or base + right > self.sizes[shard] or right - left != math.prod(shape) * dtype.itemsize:
            raise ValueError(f"Invalid tensor bounds in {shard}: {key}")
        data = self.read(shard, base + left, right - left)
        if digest is not None:
            digest.update(json.dumps([key, info["dtype"], shape], separators=(",", ":")).encode())
            digest.update(data)
        return torch.frombuffer(data, dtype=dtype).reshape(shape)


def read_layer_tensors(shards, index, layer, *, keep_weights):
    prefix = f"model.qwenvl_with_expert.qwen_expert.model.layers.{layer}.mlp."
    selected = {key.removeprefix(prefix): shard for key, shard in index["weight_map"].items() if key.startswith(prefix)}
    if not selected:
        raise ValueError(f"MoE layer {layer} not found in the checkpoint index")
    weights = {}
    digest = hashlib.sha256()
    for key, shard in sorted(selected.items()):
        tensor = shards.tensor(shard, prefix + key, digest)
        if keep_weights:
            weights[key] = tensor
    return weights, digest.hexdigest(), sorted(set(selected.values()))


def export_layer(source, layer, config_path):
    shards = Shards(source)
    index = shards.index()
    weights, digest, used_shards = read_layer_tensors(shards, index, layer, keep_weights=True)
    experts, hidden = weights["gate.weight"].shape
    fused = "experts.gate_proj" in weights
    routed = weights["experts.gate_proj" if fused else "experts.0.gate_proj.weight"].size(-2)
    shared = weights["shared_expert.gate_proj.weight"].size(0)
    model_config = json.loads(config_path.read_bytes()) if config_path else {}
    if config_path and not {"token_top_k", "router_activation", "routed_scaling_factor"} <= model_config.keys():
        raise ValueError("--config must contain token_top_k, router_activation, and routed_scaling_factor")
    if not config_path and (experts, hidden, routed, shared) != (32, 768, 512, 704):
        raise ValueError("Use --config for checkpoints outside the released 32-expert configuration")
    config = MoeConfig(
        hidden_size=hidden, num_experts=experts, routed_intermediate_size=routed,
        shared_intermediate_size=shared, top_k=model_config.get("token_top_k", 4),
        router_activation=model_config.get("router_activation", "sigmoid"),
        routed_scaling_factor=model_config.get("routed_scaling_factor", 4.0),
        use_shared_expert_gate="shared_expert_gate.weight" in weights,
    )
    if model_config.get("use_shared_expert_gate", config.use_shared_expert_gate) != config.use_shared_expert_gate:
        raise ValueError("Configured shared expert gate disagrees with the checkpoint")
    if fused:
        for name in PROJECTIONS:
            packed = weights.pop(f"experts.{name}")
            expected = (experts, hidden, routed) if name == "down_proj" else (experts, routed, hidden)
            if tuple(packed.shape) != expected:
                raise ValueError(f"Unexpected fused layout for {name}: {packed.shape}")
            for expert_id, tensor in enumerate(packed.unbind()):
                weights[f"experts.{expert_id}.{name}.weight"] = tensor
    return {
        "config": asdict(config), "weights": weights, "layer": layer, "source": source,
        "index_sha256": index_digest(index), "layer_weights_sha256": digest, "shards": used_shards,
        "routing_config_source": str(config_path) if config_path else "official RoboTwin/real_robot example plus checkpoint shapes",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=MIRROR, help="local checkpoint directory or HTTPS file base")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--config", type=Path, help="JSON containing the actual MoE routing settings when available")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        bundle = export_layer(args.source, args.layer, args.config)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not export the action MoE layer: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(bundle, temporary)
    temporary.replace(args.output)
    print(json.dumps({key: value for key, value in bundle.items() if key != "weights"}), flush=True)
    print(f"Saved {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
