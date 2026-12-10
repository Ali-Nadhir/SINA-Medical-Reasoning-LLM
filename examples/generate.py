"""Generate a reasoning trace and an answer with a SINA checkpoint.

Example:
    python examples/generate.py --question "A 3-year-old boy has fatigue and yellow skin
    for 3 days. Which is the most likely diagnosis? A. Hepatitis A B. Gilbert syndrome
    C. Choledochal cyst D. Wilson disease"
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="AliNadhir/SINA-Medical-Reasoning-LLM-V2")
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    reasoning, _, answer = text.rpartition("</think>")
    if reasoning:
        print("Reasoning:\n" + reasoning.strip())
    print("\nAnswer:\n" + answer.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
