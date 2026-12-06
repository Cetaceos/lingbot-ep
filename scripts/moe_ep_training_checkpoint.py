"""Save and restore local EP training state for a fixed two-rank placement."""

import json

import torch
import torch.distributed as dist


def save_training_shard(directory, model, optimizer, metadata):
    rank = dist.get_rank()
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=False)
    dist.barrier()

    path = directory / f"rank{rank}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save({"rank": rank, "metadata": metadata, "model": model.state_dict(),
                "optimizer": optimizer.state_dict()}, temporary)
    temporary.replace(path)

    # Publish a manifest only after all rank files have been written.
    dist.barrier()
    if rank == 0:
        temporary = directory / "manifest.tmp"
        manifest = dict(metadata, shards=[f"rank{i}.pt" for i in range(metadata["world_size"])])
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(directory / "manifest.json")
    dist.barrier()
    return path


def load_training_shard(directory, model, optimizer, metadata):
    rank = dist.get_rank()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    shards = [f"rank{i}.pt" for i in range(dist.get_world_size())]
    if manifest != dict(metadata, shards=shards):
        raise ValueError("Checkpoint manifest does not match the training run")
    state = torch.load(directory / shards[rank], map_location="cpu", weights_only=True)
    if state["rank"] != rank or state["metadata"] != metadata:
        raise ValueError("Checkpoint rank or training metadata does not match")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
