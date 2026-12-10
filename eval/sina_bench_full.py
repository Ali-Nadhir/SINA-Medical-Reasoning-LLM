"""Full 0-shot multiple-choice benchmark for SINA-2.0 and its base model.

Protocol: native Nanbeige chat template with an empty think block
(enable_thinking=False), greedy decoding, one letter answer. Per-item JSONL is
written to the volume so an interrupted run can be resumed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VOLUME = os.environ.get("SINA_VOLUME", "sina-v2-training")
ENVIRONMENT = os.environ.get("SINA_MODAL_ENV") or None
DATA = "/root/data"
BENCH_ROOT = Path("/sina/nanbeige42-medical-r1/benchmark/full")
MODELS = {
    "sina": "/sina/nanbeige42-medical-r1/Sina-2.0",
    "base": "/sina/nanbeige42-medical-r1/base",
}
SYSTEM = "You are a medical expert answering multiple-choice questions."


def wilson(correct: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = correct / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def load_items(dataset: str, limit: int | None, sample: int | None = None) -> list[dict]:
    import pandas as pd

    def as_options(pairs):
        keys = [key for key, _ in pairs]
        text = "\n".join(f"{key}. {value}" for key, value in pairs)
        return keys, text

    if dataset == "medqa":
        frame = pd.read_parquet(Path(DATA) / "medqa_test.parquet")
        items = []
        for _, row in frame.iterrows():
            pairs = [(entry["key"], entry["value"]) for entry in row["options"]]
            keys, block = as_options(pairs)
            items.append({"question": row["question"], "options": block, "keys": keys,
                          "gold": row["answer_idx"], "group": row["meta_info"]})
    elif dataset == "medmcqa":
        frame = pd.read_parquet(Path(DATA) / "medmcqa_val.parquet")
        items = []
        for _, row in frame.iterrows():
            pairs = [(letter, row[field]) for letter, field in
                     zip("ABCD", ["opa", "opb", "opc", "opd"], strict=True)]
            keys, block = as_options(pairs)
            items.append({"question": row["question"], "options": block, "keys": keys,
                          "gold": "ABCD"[int(row["cop"])], "group": row["subject_name"]})
    elif dataset == "pubmedqa":
        frame = pd.read_parquet(Path(DATA) / "pubmedqa.parquet")
        items = []
        for _, row in frame.iterrows():
            contexts = row["context"]["contexts"]
            context = "\n".join(str(part) for part in contexts)
            keys, block = as_options([("A", "yes"), ("B", "no"), ("C", "maybe")])
            items.append({"question": f"Context: {context}\n\nQuestion: {row['question']}",
                          "options": block, "keys": keys,
                          "gold": {"yes": "A", "no": "B", "maybe": "C"}[row["final_decision"].lower()],
                          "group": "labeled"})
    elif dataset == "mmlu":
        frame = pd.read_parquet(Path(DATA) / "mmlu_test.parquet")
        items = []
        for _, row in frame.iterrows():
            choices = list(row["choices"])
            pairs = list(zip("ABCD", choices))
            keys, block = as_options(pairs)
            items.append({"question": row["question"], "options": block, "keys": keys,
                          "gold": "ABCD"[int(row["answer"])], "group": row["subject"]})
    elif dataset == "medxpertqa":
        items = []
        with (Path(DATA) / "medxpert_text.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                items.append({"question": row["question"], "options": None,
                              "keys": list("ABCDEFGHIJ"), "gold": row["label"],
                              "group": row["medical_task"]})
    else:
        raise ValueError(dataset)
    for index, item in enumerate(items):
        item["index"] = index
    if sample and sample < len(items):
        items = sorted(random.Random(0).sample(items, sample), key=lambda item: item["index"])
    if limit:
        items = items[:limit]
    return items


def letter_instruction(keys: list[str]) -> str:
    if len(keys) == 2:
        joined = "A or B"
    else:
        joined = ", ".join(keys[:-1]) + f", or {keys[-1]}"
    return f"Respond with one letter only ({joined})."


def render(tokenizer, item: dict, thinking: bool = False) -> str:
    parts = [item["question"]]
    if item["options"]:
        parts.append(f"Options:\n{item['options']}")
    if thinking:
        parts.append("Think step by step, then finish with 'Answer: X'.")
    else:
        parts.append(letter_instruction(item["keys"]))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


BOXED = re.compile(r"\\boxed\{\s*\(?([A-J])\)?\s*\}", re.I)
CUE = re.compile(
    r"(?:final\s+answer|answer|option|choice)\s*(?:is|:|=)?\s*[\*_\(\[]*([A-J])\b", re.I
)
START = re.compile(r"^\s*[\*_\(\[]*([A-J])[\*_\)\]]*(?:\s|[\.\:\,\;\-]|$)")
ALIAS_CUE = re.compile(r"(?:final\s+answer|answer)\s*(?:is|:|=)?\s*[\*_]*\s*(yes|no|maybe)\b", re.I)
ALIAS = re.compile(r"\b(yes|no|maybe)\b", re.I)
ALIAS_MAP = {"yes": "A", "no": "B", "maybe": "C"}


def parse(text: str, keys: list[str], aliases: bool = False,
          strict_final: bool = False) -> str | None:
    if strict_final:
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[1]
        else:
            matches = list(CUE.finditer(text))
            if matches:
                letter = matches[-1].group(1).upper()
                if letter in keys:
                    return letter
            return None
    cleaned = text.strip()
    match = BOXED.search(cleaned)
    if match and match.group(1).upper() in keys:
        return match.group(1).upper()
    match = CUE.search(cleaned)
    if match and match.group(1).upper() in keys:
        return match.group(1).upper()
    if aliases:
        match = ALIAS_CUE.search(cleaned)
        if match:
            return ALIAS_MAP[match.group(1).lower()]
        match = ALIAS.search(cleaned)
        if match:
            return ALIAS_MAP[match.group(1).lower()]
    match = START.search(cleaned)
    if match and match.group(1).upper() in keys:
        return match.group(1).upper()
    found = [letter.upper() for letter in re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", cleaned)]
    valid = [letter for letter in found if letter in keys]
    return valid[-1] if valid else None


def generate_chunk(model, tokenizer, torch, prompts, indices, max_new_tokens, results):
    encoded = tokenizer([prompts[i] for i in indices], return_tensors="pt", padding=True,
                        add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        generated = model.generate(
            **encoded, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated[:, encoded["input_ids"].shape[1]:]
    decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    counts = new_tokens.ne(tokenizer.pad_token_id).sum(1).tolist()
    for i, text, count in zip(indices, decoded, counts, strict=True):
        results[i] = (text, int(count))


def generate_all(model, tokenizer, torch, prompts, max_new_tokens, batch_size, results,
                 on_batch=None):
    order = sorted(prompts, key=lambda i: len(prompts[i]))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        try:
            generate_chunk(model, tokenizer, torch, prompts, indices, max_new_tokens, results)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(indices) == 1:
                raise
            middle = len(indices) // 2
            generate_chunk(model, tokenizer, torch, prompts, indices[:middle], max_new_tokens, results)
            generate_chunk(model, tokenizer, torch, prompts, indices[middle:], max_new_tokens, results)
        if on_batch is not None:
            on_batch()


def read_done(path: Path) -> dict[int, dict]:
    done = {}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[int(row["i"])] = row
    return done


def trim_partial(path: Path) -> None:
    """Drop a half-written final line before appending after a crash."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n")
        path.write_bytes(data[:cut + 1] if cut >= 0 else b"")


def group_metrics(rows: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row.get("group") or "all"), []).append(row)
    summary = {}
    for name, members in groups.items():
        correct = sum(row["pred"] == row["gold"] for row in members)
        summary[name] = {"n": len(members), "correct": correct,
                         "accuracy": round(correct / len(members), 4)}
    accuracies = [value["accuracy"] for value in summary.values()]
    return {"groups": summary, "macro_accuracy": round(sum(accuracies) / len(accuracies), 4)}


def evaluate(model_key: str, datasets: list[str], limit: int | None, batch_size: int,
             max_new_tokens: int, thinking: bool = False, root: str = "full",
             sample: int | None = None, gpu: str = "H100"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    model_path = MODELS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.unk_token_id or 0
    started = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True, device_map={"": "cuda:0"},
    ).eval()
    load_seconds = time.time() - started

    import modal
    volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)
    tag = model_key
    out_dir = BENCH_ROOT / root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = ("0-shot, thinking mode, greedy, final 'Answer: X'" if thinking else
                "0-shot, empty think block (enable_thinking=False), greedy, letter answer")
    summary = {"model": model_key, "path": model_path, "protocol": protocol,
               "thinking": thinking, "sample": sample, "gpu": gpu,
               "batch_size": batch_size, "max_new_tokens": max_new_tokens,
               "load_seconds": round(load_seconds, 1), "datasets": {}}
    total_started = time.time()

    for dataset in datasets:
        items = load_items(dataset, limit, sample)
        path = out_dir / f"{dataset}.jsonl"
        done = read_done(path)
        pending = [item for item in items if item["index"] not in done]
        print(f"[{tag}] {dataset}: {len(items)} total, {len(done)} resumed, {len(pending)} pending",
              flush=True)
        if pending:
            prompts = {item["index"]: render(tokenizer, item, thinking) for item in pending}
            by_index = {item["index"]: item for item in pending}
            results: dict[int, tuple[str, int]] = {}
            written: set[int] = set()

            def flush_results():
                fresh = [index for index in results if index not in written]
                if not fresh:
                    return
                with path.open("a", encoding="utf-8") as handle:
                    for index in fresh:
                        item = by_index[index]
                        text, count = results[index]
                        pred = parse(text, item["keys"], aliases=(dataset == "pubmedqa"),
                                     strict_final=thinking)
                        record = {"i": index, "gold": item["gold"], "pred": pred,
                                  "out": text.strip(), "tokens": count, "group": item["group"]}
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        written.add(index)
                    handle.flush()
                    os.fsync(handle.fileno())
                volume.commit()
                print(f"[{tag}] {dataset}: {len(done) + len(written)}/{len(items)} written",
                      flush=True)

            trim_partial(path)
            dataset_started = time.time()
            generate_all(model, tokenizer, torch, prompts, max_new_tokens, batch_size,
                         results, on_batch=flush_results)
            seconds = time.time() - dataset_started
            flush_results()
            done = read_done(path)
        else:
            seconds = 0.0
        rows = [done[item["index"]] for item in items if item["index"] in done]
        correct = sum(row["pred"] == row["gold"] for row in rows)
        invalid = [row for row in rows if row["pred"] is None]
        metrics = {
            "n": len(rows), "correct": correct, "invalid": len(invalid),
            "accuracy": round(correct / len(rows), 4) if rows else 0.0,
            "ci95": wilson(correct, len(rows)),
            "answered_accuracy": round(correct / (len(rows) - len(invalid)), 4)
            if len(rows) - len(invalid) else 0.0,
            "truncated": sum(row["tokens"] >= max_new_tokens for row in rows),
            "seconds": round(seconds, 1),
            "invalid_examples": [row["out"][:160] for row in invalid[:5]],
        }
        metrics.update(group_metrics(rows))
        summary["datasets"][dataset] = metrics
        print(f"[{tag}] {dataset}: acc={metrics['accuracy']:.4f} "
              f"invalid={metrics['invalid']} n={metrics['n']} {seconds:.0f}s", flush=True)
        volume.commit()

    summary["total_seconds"] = round(time.time() - total_started, 1)
    summary["generation_seconds"] = round(sum(v["seconds"] for v in summary["datasets"].values()), 1)
    summary["cost_estimate_usd"] = round(summary["total_seconds"] / 3600 * 3.95, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return summary


def coordinate(fn, jobs):
    results = {}
    for key, args in jobs:
        results[key] = fn.remote(*args)
    return results


def invoke(modal, model_keys, datasets, limit, batch_size, max_new_tokens,
           thinking=False, root="full", sample=None, gpu="H100", detach=False):
    image = (
        modal.Image.debian_slim(python_version="3.10")
        .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
        .pip_install(
            "transformers==4.45.1", "accelerate==1.2.1", "sentencepiece==0.2.0",
            "safetensors==0.6.2", "huggingface-hub==0.34.4", "numpy==1.26.4",
            "pandas==2.2.3", "pyarrow==18.1.0",
        )
        .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
              "TOKENIZERS_PARALLELISM": "true", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        .add_local_dir(str(ROOT / "temp" / "model-inspect" / "data"), DATA)
    )
    volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)
    app = modal.App("sina-v2-full-benchmark")
    fn = app.function(
        image=image, volumes={"/sina": volume}, gpu=gpu, cpu=8, memory=49152,
        timeout=5400, min_containers=0, max_containers=1, scaledown_window=2,
        single_use_containers=True,
    )(evaluate)
    if detach:
        jobs = [(key, (key, datasets, limit, batch_size, max_new_tokens,
                       thinking, root, sample, gpu)) for key in model_keys]
        coordinator = app.function(
            image=modal.Image.debian_slim(python_version="3.10"),
            cpu=0.25, memory=512, timeout=10800, serialized=True, include_source=False,
        )(coordinate)
        with modal.enable_output(), app.run(environment_name=ENVIRONMENT, detach=True):
            call = coordinator.spawn(fn, jobs)
            receipt = {"state": "launched", "app_id": app.app_id, "call_id": call.object_id}
            print(json.dumps(receipt), flush=True)
        return receipt
    results = {}
    with modal.enable_output(), app.run(environment_name=ENVIRONMENT, detach=True):
        for key in model_keys:
            results[key] = fn.remote(key, datasets, limit, batch_size, max_new_tokens,
                                     thinking, root, sample, gpu)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="sina")
    parser.add_argument("--datasets", default="medqa,medmcqa,pubmedqa,mmlu,medxpertqa")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--root", default="full")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--gpu", default="H100")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    model_keys = [key.strip() for key in args.models.split(",") if key.strip()]
    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    import modal
    results = invoke(modal, model_keys, datasets, args.limit, args.batch_size, args.max_new_tokens,
                     args.thinking, args.root, args.sample, args.gpu, args.detach)
    if args.detach:
        print(json.dumps(results, indent=2), flush=True)
        return 0
    target = ROOT / "temp" / "benchmark"
    target.mkdir(parents=True, exist_ok=True)
    for key, result in results.items():
        (target / f"{args.root}-{key}-summary.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: {name: value["accuracy"] for name, value in result["datasets"].items()}
                      for key, result in results.items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
