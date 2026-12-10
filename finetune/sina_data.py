"""Prepare complete Medical-R1 assistant targets with Nanbeige's native template."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from sina_modal import BASE_REV, DATA_FILE, DATA_REV, RUN, write_json


def hash_file(path: Path) -> str:
    with path.open("rb") as handle:
        result = hashlib.sha256()
        while chunk := handle.read(4 * 1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def native_text(tokenizer, row: dict) -> tuple[str, str]:
    question = row["question"]
    reasoning = row["reasoning (reasoning_content)"].strip()
    answer = row["response (content)"]
    if reasoning.startswith("<think>") and reasoning.endswith("</think>"):
        reasoning = reasoning.removeprefix("<think>").removesuffix("</think>").strip()
    if answer.lstrip().startswith("<think>") and "</think>" in answer:
        duplicate, answer_body = answer.lstrip().split("</think>", 1)
        if duplicate.removeprefix("<think>").strip() == reasoning:
            answer = answer_body.lstrip("\r\n")
    reserved = ("<think>", "</think>", "<|im_start|>", "<|im_end|>")
    if not all(s.strip() for s in (question, reasoning, answer)) or any(
        token in s for token in reserved for s in (question, reasoning, answer)
    ):
        raise ValueError("Source example has an empty field or an unmatched native delimiter")
    user = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    text = tokenizer.apply_chat_template(
        [*user, {"role": "assistant", "reasoning_content": reasoning, "content": answer}],
        tokenize=False, preserve_thinking=True, add_generation_prompt=False,
    )
    if text != prompt + reasoning + "\n</think>\n\n" + answer + "<|im_end|>\n":
        raise ValueError("Native chat template changed a question, reasoning trace, or answer")
    return prompt, text


def prepare_data(plan: dict, volume) -> dict:
    from array import array

    import numpy as np
    from transformers import AutoTokenizer

    assets = json.loads((RUN / "assets.json").read_bytes())
    if assets["base_revision"] != BASE_REV or assets["dataset_revision"] != DATA_REV:
        raise ValueError("The staged assets differ from the requested SINA v2 revisions")
    model_dir = RUN / "base"
    source = RUN / "data" / DATA_FILE
    if hash_file(source) != assets["dataset_sha256"]:
        raise ValueError("Dataset file hash differs from the staging receipt")
    receipt_path = RUN / "tokens.json"
    target = RUN / "tokens.npz"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_bytes())
        if (receipt["base_revision"] != BASE_REV or receipt["dataset_revision"] != DATA_REV
                or asset_hash(assets) != receipt["asset_sha256"] or hash_file(target) != receipt["token_sha256"]):
            raise ValueError("Existing tokenized dataset failed its provenance check")
        return receipt
    native_context = json.loads((model_dir / "config.json").read_bytes())["max_position_embeddings"]
    rows = json.loads(source.read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of Medical-R1 examples")
    slow = AutoTokenizer.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    fast = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    use_fast = bool(fast.is_fast)
    if use_fast:
        # Both modes load the pinned Nanbeige tokenizer. Check ID parity before
        # choosing the batch encoder for long, reasoning-heavy inputs.
        import random
        order = random.Random(42).sample(range(len(rows)), min(64, len(rows)))
        for i in order:
            prefix, text = native_text(slow, rows[i])
            if fast(text, add_special_tokens=False).input_ids != slow(text, add_special_tokens=False).input_ids:
                use_fast = False
                break
    tokenizer = fast if use_fast else slow
    print(f"Tokenizing {len(rows)} whole examples with Nanbeige ({'fast' if use_fast else 'publisher native'}).", flush=True)
    tokens = array("I")
    boundaries = [0]
    assistant = []
    eos = tokenizer.eos_token_id
    lengths = []
    for begin in range(0, len(rows), 64):
        formatted = []
        for i, row in enumerate(rows[begin:begin + 64], begin):
            try:
                formatted.append(native_text(tokenizer, row))
            except (KeyError, AttributeError, ValueError) as exc:
                raise ValueError(f"Medical-R1 source row {i}: {exc}") from exc
        inputs = tokenizer([text for _, text in formatted], add_special_tokens=False, truncation=False,
                           return_offsets_mapping=use_fast)
        prefixes = None if use_fast else tokenizer([prefix for prefix, _ in formatted], add_special_tokens=False,
                                                   truncation=False).input_ids
        for i, ((prefix, _), token_ids) in enumerate(zip(formatted, inputs.input_ids, strict=True)):
            if use_fast:
                offset = next(j for j, (_, end) in enumerate(inputs.offset_mapping[i]) if end > len(prefix))
            else:
                expected = prefixes[i]  # type: ignore[index]
                offset = len(expected)
                if token_ids[:offset] != expected:
                    # SentencePiece can merge the terminal prompt newline with
                    # the first reasoning token. Supervise that boundary token.
                    offset = next(j for j, (a, b) in enumerate(zip(expected, token_ids)) if a != b)
                    if offset < len(expected) - 1:
                        raise ValueError("Cannot isolate the native assistant start")
            if not 0 < offset < len(token_ids) or eos not in token_ids[offset:]:
                raise ValueError("Assistant reasoning/answer range or EOS missing after tokenization")
            if len(token_ids) > native_context:
                raise ValueError(f"Source row {begin+i} needs {len(token_ids)} tokens, beyond {native_context}")
            tokens.extend(token_ids)
            assistant.append(offset)
            lengths.append(len(token_ids))
            boundaries.append(len(tokens))
        if begin % 4096 == 0:
            print(f"Tokenized {min(begin + 64, len(rows))}/{len(rows)} examples.", flush=True)
    with target.with_suffix(".pending").open("wb") as file:
        np.savez(file, ids=np.frombuffer(tokens, dtype=np.uint32),
                 boundaries=np.asarray(boundaries, dtype=np.int64), assistant=np.asarray(assistant, dtype=np.int32))
    target.with_suffix(".pending").replace(target)
    result = {
        "state": "complete", "experiment": plan["experiment"], "base_revision": BASE_REV, "dataset_revision": DATA_REV,
        "asset_sha256": asset_hash(assets), "examples": len(lengths), "input_tokens": sum(lengths),
        "assistant_tokens": sum(n-a for n, a in zip(lengths, assistant)), "native_context": native_context,
        "max_tokens": max(lengths), "tokenizer": "fast_id_parity" if use_fast else "publisher_native",
        "length_percentiles": {str(p): float(np.percentile(lengths, p)) for p in (0, 50, 90, 95, 99, 100)},
        "token_sha256": hash_file(target), "dataset_fields": sorted({key for row in rows for key in row}),
        "truncated": 0, "dropped": 0,
    }
    write_json(receipt_path, result)
    volume.commit()
    print(json.dumps({k: result[k] for k in ("examples", "length_percentiles", "input_tokens", "assistant_tokens")}), flush=True)
    return result


def asset_hash(assets: dict) -> str:
    return hashlib.sha256(json.dumps(assets, sort_keys=True).encode()).hexdigest()
