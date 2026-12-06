"""Plan or fetch the official files used by the RoboTwin Layer 0 capture."""

import argparse
import json
import os
from pathlib import Path


ASSETS = {
    "checkpoint": {
        "repo_id": "robbyant/lingbot-vla-v2-6b-robotwin",
        "revision": "0451855729ec904f970600e0aec8b84661423afe",
        "local_dir": "models/robotwin",
        "allow_patterns": ["lingbotvla_cli.yaml", "checkpoints/global_step_50000/hf_ckpt/*"],
    },
    "processor": {
        "repo_id": "Qwen/Qwen3-VL-4B-Instruct",
        "local_dir": "models/Qwen3-VL-4B-Instruct",
        "allow_patterns": [
            "config.json", "preprocessor_config.json", "video_preprocessor_config.json",
            "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.json",
        ],
    },
    "trajectory": {
        "repo_id": "TianxingChen/RoboTwin2.0",
        "repo_type": "dataset",
        "local_dir": "datasets/robotwin_raw",
        "allow_patterns": ["dataset/adjust_bottle/aloha-agilex_clean_50.zip"],
    },
}


def fetch(root, category, dry_run):
    # Resolve downloader caches inside this project before importing the Hub client.
    cache = root / "cache" / "level2_huggingface"
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    os.environ["HF_XET_CACHE"] = str(cache / "xet")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError
    from httpx import RequestError

    endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    for name, options in ASSETS.items():
        if category != "all" and category != name:
            continue
        settings = dict(options)
        local_dir = root / settings.pop("local_dir")
        common = {"local_dir": local_dir, "cache_dir": cache / "hub", "token": False,
                  "dry_run": dry_run, "endpoint": endpoint}
        try:
            if name == "trajectory":
                # The selected task is a single known file in a large dataset repository.
                filename, = settings.pop("allow_patterns")
                result = hf_hub_download(**settings, **common, filename=filename)
                if dry_run:
                    result = [result]
            else:
                result = snapshot_download(**settings, **common, max_workers=2)
        except (RequestError, HfHubHTTPError) as exc:
            raise RuntimeError(f"{name} request to {endpoint} failed: {exc}") from exc
        if dry_run:
            if not result:
                raise RuntimeError(f"The Hub returned no files for {name}. Check the release and filters.")
            files = [
                {"file": item.filename, "bytes": item.file_size, "will_download": item.will_download}
                for item in result
            ]
            record = {"files": files, "bytes_pending": sum(row["bytes"] for row in files if row["will_download"])}
        else:
            record = {"downloaded_to": str(result)}
        print(json.dumps({"asset": name, "endpoint": endpoint, "local_dir": str(local_dir), **record}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--only", choices=("all", *ASSETS), default="all")
    parser.add_argument("--download", action="store_true", help="fetch the files; defaults to listing sizes")
    args = parser.parse_args()
    try:
        fetch(args.root.resolve(), args.only, not args.download)
    except ImportError as exc:
        parser.exit(1, f"The isolated downloader needs the Hugging Face Hub package: {exc}\n")
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
