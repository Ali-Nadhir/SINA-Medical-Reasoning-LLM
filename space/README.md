---
title: SINA-2.0 Medical Reasoning
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: apache-2.0
models:
- AliNadhir/SINA-Medical-Reasoning-LLM-V2
suggested_hardware: zero-a10g
---

# SINA-2.0 — Medical Reasoning

Interactive demo of [SINA-2.0](https://huggingface.co/AliNadhir/SINA-Medical-Reasoning-LLM-V2),
a 3B medical reasoning model built on a Looped Transformer.

Enter a clinical question, including any answer options in the same text. The model produces a
reasoning trace and then a final answer.

- 3B non-embedding parameters, 262K context
- LoRA SFT on 22,000 distilled medical reasoning examples
- [Training and evaluation code](https://github.com/Ali-Nadhir/SINA-Medical-Reasoning-LLM)

Research demo. Not medical advice.
