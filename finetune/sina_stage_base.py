"""Stage the pinned Nanbeige4.2-3B base checkpoint on the research volume."""
from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VOLUME = os.environ.get("SINA_VOLUME", "sina-v2-training")
ENVIRONMENT = os.environ.get("SINA_MODAL_ENV") or None
BASE = "Nanbeige/Nanbeige4.2-3B"
BASE_REV = "b82e54bd609793562a75cbf9337970a93369eab5"
TARGET = "/sina/nanbeige42-medical-r1/base"


def stage():
    import hashlib

    import modal
    from huggingface_hub import snapshot_download

    volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)
    target = Path(TARGET)
    index_path = target / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())["weight_map"]
        shards = sorted(set(index.values()))
        sizes = {name: (target / name).stat().st_size for name in shards}
        if len(shards) == 2 and sum(sizes.values()) > 5_500_000_000 and all(
            sizes[name] > 1_000_000_000 for name in shards
        ):
            receipt = {"state": "complete", "cached": True, "base": BASE, "revision": BASE_REV,
                       "shards": shards, "bytes": sum(sizes.values())}
            print(json.dumps(receipt), flush=True)
            return receipt
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        BASE, revision=BASE_REV, local_dir=str(target), token=False, max_workers=8,
        allow_patterns=["*.safetensors", "*.json", "*.py", "*.jinja", "tokenizer.model",
                        "LICENSE", "README.md"],
    )
    index = json.loads(index_path.read_text())["weight_map"]
    shards = sorted(set(index.values()))
    sizes = {name: (target / name).stat().st_size for name in shards}
    if len(shards) != 2 or sum(sizes.values()) < 5_500_000_000:
        raise ValueError(f"unexpected base weights: {shards} {sizes}")
    digest = hashlib.sha256()
    for name in shards:
        with (target / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    volume.commit()
    receipt = {"state": "complete", "cached": False, "base": BASE, "revision": BASE_REV,
               "shards": shards, "bytes": sum(sizes.values()), "sha256": digest.hexdigest()}
    print(json.dumps(receipt), flush=True)
    return receipt


def invoke(modal):
    image = (
        modal.Image.debian_slim(python_version="3.10")
        .pip_install("huggingface-hub==0.34.4", "safetensors==0.6.2")
        .env({"HF_HUB_DISABLE_TELEMETRY": "1"})
    )
    volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)
    app = modal.App("sina-v2-stage-base")
    fn = app.function(image=image, volumes={"/sina": volume}, cpu=8, memory=16384,
                      timeout=1800, max_containers=1, single_use_containers=True)(stage)
    with modal.enable_output(), app.run(environment_name=ENVIRONMENT, detach=True):
        return fn.remote()


def main():
    import modal

    result = invoke(modal)
    target = ROOT / "temp" / "benchmark"
    target.mkdir(parents=True, exist_ok=True)
    (target / "stage-base.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
