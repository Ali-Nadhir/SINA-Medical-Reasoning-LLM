"""Train the pinned Looped Transformer without changing its native architecture."""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
import shutil
import time

from sina_data import asset_hash, hash_file
from sina_modal import BASE, BASE_REV, DATA_REV, RUN, write_json


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
RANK = 64
ALPHA = 128
DROPOUT = .05
LR = 5e-5
SEED = 42
EPOCHS = 3
WARMUP = .04


def checked_inputs():
    assets = json.loads((RUN / "assets.json").read_bytes())
    tokens = json.loads((RUN / "tokens.json").read_bytes())
    if (assets["base_revision"] != BASE_REV or assets["dataset_revision"] != DATA_REV
            or tokens["asset_sha256"] != asset_hash(assets) or tokens["truncated"] or tokens["dropped"]
            or hash_file(RUN / "tokens.npz") != tokens["token_sha256"]):
        raise ValueError("Training artifacts do not match the complete pinned Medical-R1 data")
    return assets, tokens


def check_architecture(model, original: dict) -> None:
    keys = ("model_type", "num_loops", "num_hidden_layers", "tie_word_embeddings", "max_position_embeddings")
    if any(getattr(model.config, key) != original[key] for key in keys):
        raise ValueError("The Looped Transformer configuration changed")
    decoder = model.get_decoder()
    if len(decoder.layers) != original["num_hidden_layers"] or decoder._get_num_loops() != original["num_loops"]:
        raise ValueError("The original layer reuse was not preserved")
    shared_head = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    if shared_head != original["tie_word_embeddings"]:
        raise ValueError("Embedding/head weight sharing changed")


def load_base(device: str):
    import torch
    from transformers import AutoModelForCausalLM

    location = RUN / "base"
    original = json.loads((location / "config.json").read_bytes())
    model = AutoModelForCausalLM.from_pretrained(
        location, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True, device_map={"": device},
    )
    check_architecture(model, original)
    return model, original


def batch_schedule(lengths, token_limit: int, epoch: int):
    """Shuffle length buckets while visiting each example exactly once per epoch."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    rng = random.Random(SEED + epoch)
    batches = []
    for index in range(0, len(order), 128):
        bucket = order[index:index + 128]
        widest = int(lengths[bucket[-1]])
        microbatch = max(1, min(32, token_limit // widest))
        rng.shuffle(bucket)
        batches.extend(bucket[i:i + microbatch] for i in range(0, len(bucket), microbatch))
    rng.shuffle(batches)
    groups, group, n = [], [], 0
    for batch in batches:
        group.append(batch)
        n += sum(int(lengths[i]) for i in batch)
        if n >= 4 * token_limit:
            groups.append(group)
            group, n = [], 0
    if group:
        groups.append(group)
    return groups


def train_model(plan: dict, volume) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.utils.checkpoint import checkpoint

    wall_started = time.time()
    short_resume = plan["seconds"] < 600
    stop_at = min(wall_started + plan["seconds"], plan["deadline"]) - (55 if short_resume else 150)
    target_epochs = plan.get("target_epochs", EPOCHS)
    if time.time() > stop_at - (55 if short_resume else 180):
        raise TimeoutError("Insufficient allotted time for training and saving an adapter")
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The trainer requires a BF16 CUDA GPU")
    _, token_receipt = checked_inputs()
    with np.load(RUN / "tokens.npz", allow_pickle=False) as dataset:
        ids, boundaries, offsets = (dataset[key] for key in ("ids", "boundaries", "assistant"))
    lengths = np.diff(boundaries)
    if len(lengths) != token_receipt["examples"] or max(lengths) != token_receipt["max_tokens"]:
        raise ValueError("Token arrays do not match the preparation receipt")
    hardware = torch.cuda.get_device_properties(0)
    out = RUN / "training"
    out.mkdir(exist_ok=True)
    latest_path = out / "latest.json"
    previous = json.loads(latest_path.read_bytes()) if latest_path.exists() else None
    if short_resume and previous is None:
        raise ValueError("A short continuation requires a committed optimizer checkpoint")
    if previous and previous["token_sha256"] != token_receipt["token_sha256"]:
        raise ValueError("Existing checkpoint uses different training tokens")
    native, original = load_base("cuda:0")
    targets = [name for name, module in native.named_modules()
               if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in TARGETS]
    if len(targets) != original["num_hidden_layers"] * len(TARGETS):
        raise ValueError("Unexpected LoRA target count for the shared layers")
    if previous:
        model = PeftModel.from_pretrained(native, out / previous["adapter"], is_trainable=True)
    else:
        model = get_peft_model(native, LoraConfig(
            task_type="CAUSAL_LM", r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT,
            target_modules=list(TARGETS), bias="none",
        ))
    native.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, fused=True)
    if not trainable or any("lora_" not in name for name, param in model.named_parameters() if param.requires_grad):
        raise ValueError("The expected adapters must be the only trainable parameters")
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        fused_loss = LigerFusedLinearCrossEntropyLoss(reduction="sum")
    except (ImportError, AttributeError, TypeError) as exc:
        print(f"Using chunked native loss ({type(exc).__name__}).", flush=True)
        fused_loss = None

    def step_loss(indices):
        length = max(int(lengths[i]) for i in indices)
        extra = min((length + 7) // 8 * 8, original["max_position_embeddings"])
        inputs = np.full((len(indices), extra), original["pad_token_id"], dtype=np.int64)
        target = np.full_like(inputs, -100)
        for row, i in enumerate(indices):
            seq = ids[boundaries[i]:boundaries[i+1]]
            inputs[row, :len(seq)] = seq
            target[row, offsets[i]:len(seq)] = seq[offsets[i]:]
        tokens = torch.from_numpy(inputs).to("cuda")
        labels = torch.from_numpy(target[:, 1:].copy()).to("cuda")
        supervised = labels != -100
        # Right padding follows all real tokens. Under causal attention those
        # padding positions cannot affect the supervised predictions.
        states = native.get_decoder()(input_ids=tokens, use_cache=False, return_dict=True).last_hidden_state
        features = states[:, :-1][supervised]
        labels = labels[supervised]
        if fused_loss is not None:
            return fused_loss(native.get_output_embeddings().weight, features, labels)

        def chunk_loss(features, labels):
            logits = native.get_output_embeddings()(features).float()
            return F.cross_entropy(logits, labels, reduction="sum")

        return sum(checkpoint(chunk_loss, x, y, use_reentrant=False)
                   for x, y in zip(features.split(512), labels.split(512), strict=True))

    def profile(indices):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", torch.bfloat16):
            loss = step_loss(indices) / sum(int(lengths[i] - offsets[i]) for i in indices)
        loss.backward()
        torch.cuda.synchronize()
        if not bool(torch.isfinite(loss)):
            raise ValueError("Smoke test produced nonfinite loss")
        if not any(param.grad is not None and bool(torch.count_nonzero(param.grad)) for param in trainable):
            raise ValueError("No LoRA parameters received gradients")
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        optimizer.zero_grad(set_to_none=True)
        return {"seconds": seconds, "peak_bytes": peak, "examples": len(indices),
                "sequence_tokens": int(max(lengths[i] for i in indices))}

    if previous:
        config = previous["configuration"]
        optimizer_file = out / previous["adapter"] / "resume.pt"
        resume = torch.load(optimizer_file, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(resume["optimizer"])
        torch.set_rng_state(resume["cpu_rng"])
        torch.cuda.set_rng_state(resume["cuda_rng"])
    else:
        longest = int(np.argmax(lengths))
        print(f"{hardware.name}: checking the longest complete sample ({lengths[longest]} tokens).", flush=True)
        try:
            # Warm up fused kernels on a tiny real input first. This never
            # makes an optimizer update, so each example is trained only once per epoch.
            profile([int(np.argmin(lengths))])
        except (ImportError, RuntimeError, TypeError, NotImplementedError) as exc:
            if fused_loss is None:
                raise
            fused_loss = None
            print(f"Fused loss unavailable in smoke test ({type(exc).__name__}); using chunked loss.", flush=True)
        longest_test = profile([longest])
        order = np.argsort(lengths)
        mid = int(len(lengths) * .75)
        region = [int(i) for i in order[mid:mid + 32]]
        initial = profile(region[:4])
        base_memory = torch.cuda.memory_allocated()
        optimizer_margin = sum(p.numel() for p in trainable) * 12
        room = hardware.total_memory * .90 - base_memory - optimizer_margin
        per_example = max((initial["peak_bytes"] - base_memory) / initial["examples"], 1)
        width = max(4, min(32, int(room / per_example)))
        while width > 4:
            try:
                mid_test = profile(region[:width])
                if mid_test["peak_bytes"] + optimizer_margin < hardware.total_memory * .94:
                    break
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
            width //= 2
        else:
            mid_test = initial
        token_limit = mid_test["examples"] * mid_test["sequence_tokens"]
        epoch_zero = batch_schedule(lengths, token_limit, 0)
        seconds_per_token = mid_test["seconds"] / token_limit
        estimated_steps = int((stop_at - time.time()) / max(seconds_per_token * 4 * token_limit, .1))
        schedule_steps = min(len(epoch_zero) * target_epochs, max(25, estimated_steps))
        config = {"base_revision": BASE_REV, "data_revision": DATA_REV, "lora_rank": RANK,
                  "lora_alpha": ALPHA, "lora_dropout": DROPOUT, "targets": targets,
                  "lr": LR, "warmup_ratio": WARMUP, "scheduler": "cosine", "scheduled_steps": schedule_steps,
                  "target_epochs": target_epochs, "seed": SEED, "max_sequence_tokens": int(max(lengths)),
                  "native_context": original["max_position_embeddings"], "micro_token_limit": token_limit,
                  "gradient_checkpointing": True, "compute_dtype": "bfloat16",
                  "loss": "fused_linear_cross_entropy" if fused_loss is not None else "checkpointed_chunked_cross_entropy",
                  "profiling": {"longest": longest_test, "typical": mid_test}}
        write_json(out / "configuration.json", config)
        volume.commit()
        print(json.dumps({"hardware": hardware.name, "longest": longest_test, "typical": mid_test,
                          "training_token_limit_per_microbatch": token_limit, "scheduled_steps": schedule_steps}),
              flush=True)

    token_limit = config["micro_token_limit"]
    scheduled_steps = config["scheduled_steps"]
    original_steps = scheduled_steps
    override = plan.get("scheduled_steps")
    if override and previous:
        if int(override) <= previous["steps"]:
            raise ValueError("The extended schedule must end after the resume step")
        config = {**config, "scheduled_steps": int(override)}
        scheduled_steps = int(override)
        write_json(out / "configuration-resumed.json", config)
        volume.commit()
        print(f"Extended cosine schedule from {original_steps} to {scheduled_steps} steps.", flush=True)
    epoch = previous["epoch"] if previous else 0
    cursor = previous["next_group"] if previous else 0
    steps = previous["steps"] if previous else 0
    examples = previous["examples"] if previous else 0
    tokens = previous["input_tokens"] if previous else 0
    targets_count = previous["assistant_tokens"] if previous else 0
    prior_seconds = previous["gpu_worker_seconds"] if previous else 0
    last_save = time.time()
    last_loss = previous.get("loss") if previous else None
    last_progress = time.time()
    log_path = out / (f"training-resumed-from-{steps:06}.jsonl" if previous else "training.jsonl")
    write_json(out / "current-run.json", {"target_epochs": target_epochs, "resumed_from_step": steps,
                                         "start_examples": examples, "absolute_stop": stop_at,
                                         "gpu": hardware.name, "training_log": log_path.name})
    volume.commit()
    peak_bytes = torch.cuda.max_memory_allocated()
    last_saved_step = steps if previous else -1

    def save():
        nonlocal last_save, last_saved_step
        if steps == last_saved_step or steps == 0:
            return
        location = out / "checkpoints" / f"step-{steps:06}"
        location.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(location, safe_serialization=True)
        torch.save({"optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state()}, location / "resume.pt")
        current = {
            "experiment": plan["experiment"], "state": "checkpoint", "configuration": config,
            "GPU": hardware.name, "gpu_total_bytes": hardware.total_memory, "peak_allocated_bytes": peak_bytes,
            "token_sha256": token_receipt["token_sha256"], "steps": steps, "epoch": epoch, "next_group": cursor,
            "examples": examples, "epoch_fraction": examples / len(lengths), "dataset_examples": len(lengths),
            "epochs_completed": epoch, "desired_epochs": target_epochs,
            "input_tokens": tokens, "assistant_tokens": targets_count, "loss": last_loss,
            "gpu_worker_seconds": prior_seconds + time.time() - wall_started,
            "adapter": str(location.relative_to(out)),
        }
        write_json(location / "receipt.json", current)
        write_json(latest_path, current)
        volume.commit()
        last_save, last_saved_step = time.time(), steps
        print(f"Committed adapter step {steps}, {examples}/{len(lengths)} examples per epoch.", flush=True)

    groups = batch_schedule(lengths, token_limit, epoch)
    while epoch < target_epochs and time.time() < stop_at:
        if cursor >= len(groups):
            epoch, cursor = epoch + 1, 0
            groups = batch_schedule(lengths, token_limit, epoch)
            continue
        microbatches = groups[cursor]
        all_examples = [i for batch in microbatches for i in batch]
        num_targets = sum(int(lengths[i] - offsets[i]) for i in all_examples)
        while True:
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device="cuda")
            try:
                for batch in microbatches:
                    with torch.autocast("cuda", torch.bfloat16):
                        loss = step_loss(batch)
                    (loss / num_targets).backward()
                    total_loss += loss.detach()
                break
            except torch.cuda.OutOfMemoryError:
                if all(len(batch) == 1 for batch in microbatches):
                    raise
                split_batches = []
                for batch in microbatches:
                    mid = max(1, len(batch) // 2)
                    split_batches.extend(x for x in (batch[:mid], batch[mid:]) if x)
                microbatches = split_batches
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
        step = steps + 1

        def cosine_factor(at: int, total: int) -> float:
            start = max(1, round(total * WARMUP))
            if at <= start:
                return at / start
            progress = min(1, (at - start) / max(1, total - start))
            return .05 + .95 * (1 + math.cos(math.pi * progress)) / 2

        factor = cosine_factor(step, scheduled_steps)
        restart = int(plan.get("restart_steps") or 0)
        if previous and restart and scheduled_steps != original_steps:
            old_factor = cosine_factor(step, original_steps)
            blend = min(1.0, (step - previous["steps"]) / restart)
            factor = old_factor + (factor - old_factor) * blend
        for params in optimizer.param_groups:
            params["lr"] = LR * factor
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        last_loss = float(total_loss / num_targets)
        steps, cursor = step, cursor + 1
        examples += len(all_examples)
        tokens += sum(int(lengths[i]) for i in all_examples)
        targets_count += num_targets
        peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated())
        if cursor == len(groups):
            epoch, cursor = epoch + 1, 0
            groups = batch_schedule(lengths, token_limit, epoch)
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"step": steps, "examples": examples, "assistant_tokens": targets_count,
                                   "loss": last_loss, "lr": LR * factor, "examples_in_step": len(all_examples),
                                   "max_sequence_in_step": max(int(lengths[i]) for i in all_examples),
                                   "input_tokens": tokens, "epoch": epoch,
                                   "gpu_worker_seconds": prior_seconds + time.time() - wall_started}) + "\n")
        if time.time() - last_progress >= 60:
            print(f"Step {steps} | {examples} examples | loss {last_loss:.4f} | epoch {examples/len(lengths):.3f}", flush=True)
            last_progress = time.time()
        if steps == 1 or time.time() - last_save >= plan["checkpoint_interval"]:
            save()
    save()
    if not latest_path.exists():
        raise RuntimeError("No training update completed before the resource limit")
    result = json.loads(latest_path.read_bytes())
    result.update(state="complete", stop_reason="epochs" if epoch == target_epochs else "time_limit",
                  gpu_worker_seconds=prior_seconds + time.time() - wall_started)
    write_json(out / "training-result.json", result)
    volume.commit()
    return result


def export_model(plan: dict, volume) -> dict:
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(8)
    start = time.perf_counter()
    out = RUN / "training"
    latest = json.loads((out / "latest.json").read_bytes())
    source = out / latest["adapter"]
    finish_path = RUN / "export.json"
    if finish_path.exists():
        previous = json.loads(finish_path.read_bytes())
        if previous["steps"] != latest["steps"]:
            archive = RUN / f"Sina-2.0-step-{previous['steps']:06}"
            current_export = RUN / "Sina-2.0"
            if current_export.exists():
                if archive.exists():
                    raise ValueError(f"Export archive {archive.name} already exists")
                current_export.rename(archive)
            finish_path.rename(RUN / f"export-step-{previous['steps']:06}.json")
            print(f"Archived the step {previous['steps']} export as {archive.name}.", flush=True)
        else:
            return previous
    export = RUN / "Sina-2.0"
    export.mkdir(exist_ok=True)
    native, original = load_base("cpu")
    print(f"Merging verified adapter step {latest['steps']} into the BF16 Nanbeige weights.", flush=True)
    adapter = PeftModel.from_pretrained(native, source, is_trainable=False)
    model = adapter.merge_and_unload(safe_merge=True).eval()
    check_architecture(model, original)
    if any(parameter.dtype != torch.bfloat16 for parameter in model.parameters()):
        raise ValueError("Merged weights are not BF16")
    model.save_pretrained(export, safe_serialization=True, max_shard_size="4GB")
    for file in (RUN / "base").iterdir():
        if file.name in {"config.json", "generation_config.json", "added_tokens.json", "special_tokens_map.json",
                         "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "LICENSE"} or file.suffix in {".py", ".jinja"}:
            shutil.copy2(file, export / file.name)
    del model, adapter, native
    gc.collect()
    index = json.loads((export / "model.safetensors.index.json").read_bytes())["weight_map"]
    base_index = json.loads((RUN / "base" / "model.safetensors.index.json").read_bytes())["weight_map"]
    if index.keys() != base_index.keys() or (export / "adapter_config.json").exists():
        raise ValueError("Standalone model state dictionary differs from the backbone layout")
    files = sorted(set(index.values()))
    for file in files:
        with safe_open(export / file, framework="pt", device="cpu") as shard:
            if any(shard.get_slice(key).get_dtype() != "BF16" for key in shard.keys()):
                raise ValueError("Exported shard has a parameter outside BF16")
    tokenizer = AutoTokenizer.from_pretrained(export, use_fast=False, local_files_only=True)
    reloaded = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True, local_files_only=True,
                                                   torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                   use_safetensors=True, device_map={"": "cpu"}).eval()
    check_architecture(reloaded, original)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "Hello."}],
                                          tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        logits = reloaded(**inputs, use_cache=False).logits[:, -1]
    if logits.shape[-1] != original["vocab_size"] or not bool(torch.isfinite(logits).all()):
        raise ValueError("Reloaded standalone model failed its minimal forward check")
    result = {**latest, "state": "complete", "export": str(export), "adapter": str(source),
              "weights": {name: {"bytes": (export / name).stat().st_size, "sha256": hash_file(export / name)}
                          for name in files},
              "base_model": BASE, "native_context": original["max_position_embeddings"],
              "physical_layers": original["num_hidden_layers"], "loops": original["num_loops"],
              "dtype": "bfloat16", "verification": "standalone reload and finite forward logits",
              "export_worker_seconds": time.perf_counter() - start}
    write_json(finish_path, result)
    volume.commit()
    print("Sina-2.0 standalone BF16 export reloaded and verified.", flush=True)
    return result
