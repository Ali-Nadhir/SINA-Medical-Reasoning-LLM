# SINA Medical Reasoning LLM

**Training, evaluation, and inference for the SINA family of medical reasoning models.**

![SINA-2.0](assets/sina-banner-v2.png)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-SINA--2.0-ffc107?logo=huggingface)](https://huggingface.co/AliNadhir/SINA-Medical-Reasoning-LLM-V2)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## Introduction

SINA is a line of compact medical reasoning models. This repository holds the shared pipeline used
to build them: data preparation and LoRA fine-tuning in `finetune/`, the benchmark harness in
`eval/`, and inference examples in `examples/`. Model weights are published on Hugging Face; each
version has a card in `model_cards/`.

## News

- **2026-12-09** — SINA-2.0 released: medical reasoning in a Looped Transformer, 3B non-embedding
  parameters, 262K context. [Weights](https://huggingface.co/AliNadhir/SINA-Medical-Reasoning-LLM-V2)
  · [Card](model_cards/sina-2.0.md)

## Models

| Version | Base model | Parameters | Weights | Card |
| --- | --- | --- | --- | --- |
| **SINA-2.0** | Nanbeige4.2-3B, Looped Transformer | 3B non-embedding | [Hugging Face](https://huggingface.co/AliNadhir/SINA-Medical-Reasoning-LLM-V2) | [sina-2.0](model_cards/sina-2.0.md) |
| **SINA-1.0** | Qwen2.5-7B | 7B | [Hugging Face](https://huggingface.co/AliNadhir/SINA-Medical-Reasoning-LLM) | [sina-1.0](model_cards/sina-1.0.md) |

## Benchmarks

SINA-2.0, accuracy in percent:

| Benchmark | SINA-2.0 (3B) | BioMistral-7B | OpenBioLLM-8B | UltraMedical-8B | HuatuoGPT-o1-8B |
| --- | ---: | ---: | ---: | ---: | ---: |
| MedQA (4-option) | 58.4 | 45.0 | 57.7 | 71.1 | 72.6 |
| MedMCQA (validation) | 50.4 | 40.2 | 54.1 | 58.3 | 60.4 |
| PubMedQA (labeled) | 76.7 | 66.9 | 74.1 | 77.4 | 79.2 |
| MMLU (test) | 73.0 | — | — | — | — |
| MedXpertQA (text) | 15.1 | — | — | — | — |

## Quickstart

```bash
pip install -r requirements.txt
python examples/generate.py --question "A 3-year-old boy has fatigue and yellow skin for 3 days.
Which is the most likely diagnosis? A. Hepatitis A B. Gilbert syndrome C. Choledochal cyst D. Wilson disease"
```

The script prints the reasoning trace, then the answer. Use `transformers==4.45.1` and
`trust_remote_code=True`; the checkpoint ships its own modeling code.

## Repository Layout

| Path | Contents |
| --- | --- |
| `finetune/` | Dataset preparation, LoRA training, merge and export, Modal launcher |
| `eval/` | Five-benchmark harness, paired report, per-item results |
| `examples/` | Inference example with reasoning output |
| `model_cards/` | One card per released version |
| `assets/` | Cover art |
| `requirements.txt` | Tested dependency stack |

## Training

The pipeline runs on [Modal](https://modal.com). Authenticate with `modal setup`, then point the
scripts at your own volume and, optionally, environment:

```bash
export SINA_VOLUME=sina-v2-training     # your Modal volume
export SINA_MODAL_ENV=main              # optional; defaults to your active environment
```

Stages:

```bash
python finetune/sina_stage_base.py            # stage the pinned base checkpoint
python finetune/sina_modal.py prepare         # tokenize the dataset onto the volume
python finetune/sina_modal.py train           # LoRA SFT with checkpointing
python finetune/sina_modal.py merge           # merge the adapter and export BF16 weights
```

`sina_modal.py launch` runs training and export as one detached job. Recipes, hyperparameters, and
the resulting artifacts are described in [model_cards/sina-2.0.md](model_cards/sina-2.0.md).

## Evaluation

```bash
python eval/sina_bench_full.py \
  --models sina,base \
  --datasets medqa,medmcqa,pubmedqa,mmlu,medxpertqa \
  --batch-size 24 \
  --max-new-tokens 64 \
  --gpu A100-80GB

python eval/sina_bench_report.py     # paired report from eval/results/items
```

Per-item predictions for SINA-2.0 and its base model are published in
[`eval/results/items`](eval/results/items), with summaries and the paired report in
[`eval/results`](eval/results).

## License

Apache-2.0. See [LICENSE](LICENSE) and the license of each base model.

## Citation

```bibtex
@misc{sina2026sina2,
  title  = {SINA-2.0: Medical Reasoning in a Looped Transformer},
  author = {Nadhir, Ali},
  year   = {2026},
  url    = {https://huggingface.co/AliNadhir/SINA-Medical-Reasoning-LLM-V2}
}
```
