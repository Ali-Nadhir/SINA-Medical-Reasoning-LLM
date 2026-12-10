---
license: apache-2.0
license_link: https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/main/LICENSE
language:
- en
pipeline_tag: text-generation
base_model: Nanbeige/Nanbeige4.2-3B
tags:
- medical
- medical-reasoning
- reasoning
- chain-of-thought
- looped-transformer
- sft
- text-generation
library_name: transformers
datasets:
- FreedomIntelligence/Medical-R1-Distill-Data
---

![SINA-2.0](assets/sina-banner-v2.png)

# SINA-2.0

**Implementing medical reasoning in a Looped Transformer architecture.**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-SINA--Medical--Reasoning--LLM-181717?logo=github)](https://github.com/Ali-Nadhir/SINA-Medical-Reasoning-LLM)

## Introduction

SINA-2.0 applies medical reasoning training to a Looped Transformer. The backbone executes its 22
physical layers twice per token, so the effective depth doubles without duplicating parameters. The
model is trained by supervised fine-tuning on 22,000 distilled medical reasoning examples and
released as merged BF16 weights.

The chat template supports an explicit thinking phase: the model writes a reasoning trace, then a
final answer. Context length is 262,144 tokens.

## Model Summary

| Item | Value |
| --- | --- |
| Architecture | Looped Transformer: 22 physical layers, 2 loops, hidden 3072, 48 attention heads, 8 KV heads, vocab 166,144 |
| Parameters | 3B non-embedding; 4.17B total |
| Base model | `Nanbeige/Nanbeige4.2-3B` |
| Context length | 262,144 tokens |
| Precision | BF16 |
| Training method | LoRA SFT, merged for release |
| LoRA | rank 64, alpha 128, dropout 0.05, all seven projections |
| Training data | 22,000 examples, `FreedomIntelligence/Medical-R1-Distill-Data` (Apache-2.0) |
| Training compute | 1× NVIDIA H100 80GB, ≈2.56 GPU-hours |
| Artifact | 8.34 GB, three safetensors shards |
| License | Apache-2.0 |

## Benchmarks

| Benchmark | SINA-2.0 (3B) | BioMistral-7B | OpenBioLLM-8B | UltraMedical-8B | HuatuoGPT-o1-8B |
| --- | ---: | ---: | ---: | ---: | ---: |
| MedQA (4-option) | 58.4 | 45.0 | 57.7 | 71.1 | 72.6 |
| MedMCQA (validation) | 50.4 | 40.2 | 54.1 | 58.3 | 60.4 |
| PubMedQA (labeled) | 76.7 | 66.9 | 74.1 | 77.4 | 79.2 |
| MMLU (test) | 73.0 | — | — | — | — |
| MedXpertQA (text) | 15.1 | — | — | — | — |

## Quickstart

Requirements: Python 3.10+, `transformers==4.45.1` (5.x is not supported), `torch>=2.4`,
`accelerate`, `sentencepiece`, `safetensors`; a tested `requirements.txt` is included. The
repository ships the custom `modeling_nanbeige.py`, so use `trust_remote_code=True`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "AliNadhir/SINA-Medical-Reasoning-LLM-V2"

tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
).eval()

messages = [
    {"role": "user", "content": (
        "Question: A 3-year-old boy has fatigue and yellow skin for 3 days. "
        "Which is the most likely diagnosis?\n\n"
        "Options:\nA. Hepatitis A\nB. Gilbert syndrome\nC. Choledochal cyst\nD. Wilson disease"
    )},
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True,
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=3072,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
reasoning, _, answer = text.rpartition("</think>")
print("Reasoning:", reasoning.strip())
print("Answer:", answer.strip())
```

The BF16 weights are 8.34 GB. A 24 GB GPU hosts the model with short context; longer contexts need
more memory for the KV cache.

## Training Recipe

- **Data.** `FreedomIntelligence/Medical-R1-Distill-Data`, 22,000 examples, Apache-2.0. Native
  chat template with thinking enabled; no truncation and no dropped examples. Maximum sequence
  24,310 tokens; 43.7M assistant tokens.
- **Adapter.** LoRA rank 64, alpha 128, dropout 0.05, applied to `q_proj`, `k_proj`, `v_proj`,
  `o_proj`, `gate_proj`, `up_proj`, and `down_proj` in every layer.
- **Optimization.** AdamW (fused), learning rate 5e-5, cosine schedule, 4% warmup, BF16 with
  gradient checkpointing.
- **Schedule.** 165 optimizer steps, 1.09 epochs, 24,025 examples, final loss 0.635.
- **Hardware.** 1× H100 80GB; ≈2.56 GPU-hours.
- **Merge.** Adapter merged into the BF16 base and saved as three safetensors shards (8.34 GB).

## Limitations

1. **Modest effect of domain fine-tuning.** This is a domain-adapted compact model, not a new
   capability level; larger medical reasoning models score higher on the same benchmarks.
2. **No post-training reinforcement learning.** The model is supervised fine-tuned only; no RL
   stage was applied.
3. **No clinical validation.** There is no clinician review, no patient data, and no calibration
   analysis.

## License

SINA-2.0 is released under the **Apache-2.0** license, inherited from the base model and the
training data. See the [base model license](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/main/LICENSE)
and the [dataset page](https://huggingface.co/datasets/FreedomIntelligence/Medical-R1-Distill-Data)
for the original terms.

## Citation

```bibtex
@misc{sina2026sina2,
  title  = {SINA-2.0: Medical Reasoning in a Looped Transformer},
  author = {Nadhir, Ali},
  year   = {2026},
  url    = {https://huggingface.co/AliNadhir/SINA-Medical-Reasoning-LLM-V2}
}
```

## Contact

Open an issue in the [GitHub repository](https://github.com/Ali-Nadhir/SINA-Medical-Reasoning-LLM)
for questions, evaluation requests, or deployment issues.
