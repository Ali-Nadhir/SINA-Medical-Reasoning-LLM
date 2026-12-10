"""Stage, train, and export SINA models on Modal.

Configuration comes from the environment: SINA_VOLUME selects the Modal volume and
SINA_MODAL_ENV optionally selects the Modal environment. Authentication uses the
standard Modal credentials for the active profile.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
VOLUME = os.environ.get("SINA_VOLUME", "sina-v2-training")
ENVIRONMENT = os.environ.get("SINA_MODAL_ENV") or None
MOUNT = Path("/sina")
RUN = MOUNT / "nanbeige42-medical-r1"
BASE = "Nanbeige/Nanbeige4.2-3B"
BASE_REV = "b82e54bd609793562a75cbf9337970a93369eab5"
DATASET = "FreedomIntelligence/Medical-R1-Distill-Data"
DATA_REV = "3491deecebe1973a2d7370b824f4b41be29dcf1a"
DATA_FILE = "medical_r1_distill_sft.json"
EXPERIMENT = "sina-v2-nanbeige42-medical-r1-lora"


def write_json(path: Path, value) -> None:
    draft = path.with_suffix(".pending")
    draft.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draft.replace(path)


def active_volume():
    import modal
    return modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)


def stage_assets():
    import hashlib

    from huggingface_hub import hf_hub_download, snapshot_download
    from sina_modal import BASE, BASE_REV, DATASET, DATA_REV, DATA_FILE, RUN, active_volume, write_json

    volumes = active_volume()
    model_dir = RUN / "base"
    data_dir = RUN / "data"
    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_download(DATASET, DATA_FILE, repo_type="dataset", revision=DATA_REV, local_dir=data_dir,
                    token=False)
    print("Pinned Medical-R1 dataset downloaded.", flush=True)
    snapshot_download(BASE, revision=BASE_REV, local_dir=model_dir, token=False, max_workers=4,
                      allow_patterns=["*.safetensors", "*.json", "*.py", "*.jinja", "tokenizer.model", "LICENSE", "README.md"])
    index = json.loads((model_dir / "model.safetensors.index.json").read_bytes())["weight_map"]
    model_shards = sorted(set(index.values()))
    weight_bytes = sum((model_dir / name).stat().st_size for name in model_shards)
    if len(model_shards) != 2 or weight_bytes < 5_500_000_000:
        raise ValueError("Expected two complete Nanbeige base weight shards")
    md = hashlib.sha256((data_dir / DATA_FILE).read_bytes()).hexdigest()
    receipt = {"state": "complete", "base": BASE, "base_revision": BASE_REV, "base_shards": model_shards,
               "base_bytes": weight_bytes, "dataset": DATASET, "dataset_revision": DATA_REV, "dataset_sha256": md}
    write_json(RUN / "assets.json", receipt)
    volumes.commit()
    print(f"Pinned Nanbeige base staged ({weight_bytes / 1e9:.1f} GB).", flush=True)
    return receipt


def worker(action: str, plan: dict):
    from sina_modal import active_volume, stage_assets

    if action == "stage":
        return stage_assets()
    if action == "prepare":
        from sina_data import prepare_data
        return prepare_data(plan, active_volume())
    from sina_recipe import export_model, train_model
    volume = active_volume()
    return {"train": train_model, "merge": export_model}[action](plan, volume)


def coordinate(gpu_worker, cpu_worker, plan: dict):
    """Run both phases inside the detached Modal app."""
    from sina_modal import RUN, active_volume, write_json

    volume = active_volume()
    trace = RUN / "detached-run.json"
    record = {"state": "training", "plan": plan}
    write_json(trace, record)
    volume.commit()
    try:
        trained = gpu_worker.remote("train", plan)
        volume.reload()
        if trained["epochs_completed"] < plan.get("target_epochs", 2):
            record.update(state="incomplete_training", training=trained)
            write_json(trace, record)
            volume.commit()
            return record
        record.update(state="exporting", training=trained)
        write_json(trace, record)
        volume.commit()
        exported = cpu_worker.remote("merge", plan)
        volume.reload()
        record.update(state="complete", export=exported)
        write_json(trace, record)
        volume.commit()
        return record
    except Exception as exc:
        volume.reload()
        record.update(state="failed", error_type=type(exc).__name__, error=str(exc))
        write_json(trace, record)
        volume.commit()
        raise


def invoke(modal, action: str, plan: dict):
    image = modal.Image.debian_slim(python_version="3.10")
    if action == "stage":
        image = image.pip_install("huggingface-hub==0.34.4")
    else:
        if action in {"train", "merge", "launch"}:
            image = image.pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
        image = image.pip_install("numpy==1.26.4", "transformers==4.45.1", "accelerate==1.2.1",
                                  "huggingface-hub==0.34.4", "safetensors==0.6.2", "sentencepiece==0.2.0")
        if action in {"train", "merge", "launch"}:
            image = image.pip_install("peft==0.13.2")
        if action in {"train", "launch"}:
            image = image.pip_install("liger-kernel==0.5.10")
        image = image.env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                           "TOKENIZERS_PARALLELISM": "true", "RAYON_NUM_THREADS": "8",
                           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    image = image.add_local_file(str(Path(__file__)), "/root/sina_modal.py")
    if action != "stage":
        image = image.add_local_file(str(ROOT / "sina_data.py"), "/root/sina_data.py")
    if action in {"train", "merge", "launch"}:
        image = image.add_local_file(str(ROOT / "sina_recipe.py"), "/root/sina_recipe.py")
    volume = modal.Volume.from_name(VOLUME, create_if_missing=True, environment_name=ENVIRONMENT, version=2)
    resources = {"stage": (4, 8192, 900), "prepare": (8, 16384, 900),
                 "train": (8, 49152, plan["seconds"]), "launch": (8, 49152, plan["seconds"]),
                 "merge": (8, 57344, 1800)}
    cpu, memory, timeout = resources[action]
    app = modal.App(f"sina-v2-{action}", include_source=False)
    fn = app.function(image=image, volumes={str(MOUNT): volume},
                      gpu=plan.get("gpu", "H100") if action in {"train", "launch"} else None,
                      cpu=cpu, memory=memory, timeout=timeout, min_containers=0, max_containers=1,
                      scaledown_window=2, retries=0, single_use_containers=True, serialized=True,
                      include_source=False)(worker)
    if action == "launch":
        def merge_worker(mode, request):
            from sina_modal import worker
            return worker(mode, request)

        export_fn = app.function(image=image, volumes={str(MOUNT): volume}, cpu=8, memory=57344,
                                 timeout=1200, serialized=True, include_source=False)(merge_worker)
        coordinator = app.function(image=image, volumes={str(MOUNT): volume}, cpu=0.25, memory=512,
                                   timeout=plan["seconds"] + 1500, serialized=True,
                                   include_source=False)(coordinate)
        with modal.enable_output(), app.run(environment_name=ENVIRONMENT, detach=True):
            call = coordinator.spawn(fn, export_fn, plan)
            print(f"Detached trainer and export app {app.app_id}, coordinator call {call.object_id}.", flush=True)
            return {"state": "launched", "app_id": app.app_id, "call_id": call.object_id, "plan": plan}
    with modal.enable_output(), app.run(environment_name=ENVIRONMENT, detach=False):
        if action != "train":
            return fn.remote(action, plan)
        call = fn.spawn(action, plan)
        print(f"Training app {app.app_id}, call {call.object_id}.", flush=True)
        while time.time() < plan["deadline"]:
            try:
                return call.get(timeout=30)
            except TimeoutError:
                continue
        call.cancel()
        raise TimeoutError("Training deadline reached. The last saved adapter remains on the volume.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "prepare", "train", "merge", "launch"))
    parser.add_argument("--seconds", type=int, default=8700)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--minimum-checkpoint-interval", type=int, default=240)
    parser.add_argument("--target-epochs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--scheduled-steps", type=int)
    parser.add_argument("--restart-steps", type=int, default=10)
    parser.add_argument("--gpu", default="H100")
    args = parser.parse_args()

    deadline = args.deadline or time.time() + min(args.seconds, 8700) + 120
    import modal
    if not 120 <= args.seconds <= 8700 or args.minimum_checkpoint_interval < 30:
        raise ValueError("Training must have a bounded runtime and checkpoint interval")
    result = invoke(modal, args.action, {"experiment": EXPERIMENT, "seconds": args.seconds,
                                        "deadline": deadline, "checkpoint_interval": args.minimum_checkpoint_interval,
                                        "target_epochs": args.target_epochs, "scheduled_steps": args.scheduled_steps,
                                        "restart_steps": args.restart_steps, "gpu": args.gpu})
    target = ROOT / "temp"
    target.mkdir(exist_ok=True)
    write_json(target / f"nanbeige-{args.action}.json", result)
    print(json.dumps({k: result[k] for k in ("state", "experiment", "steps", "export") if k in result}), flush=True)
    return int(result["state"] not in {"complete", "launched"})


if __name__ == "__main__":
    raise SystemExit(main())
