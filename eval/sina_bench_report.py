"""Aggregate per-item benchmark JSONL into a Markdown report with paired tests."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


DATASETS = ["medqa", "medmcqa", "pubmedqa", "mmlu", "medxpertqa"]
LABELS = {
    "medqa": "MedQA (4-option)",
    "medmcqa": "MedMCQA (validation)",
    "pubmedqa": "PubMedQA (labeled)",
    "mmlu": "MMLU (test)",
    "medxpertqa": "MedXpertQA (text)",
}


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = correct / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def load(tag_dir: Path) -> dict[str, list[dict]]:
    data = {}
    for dataset in DATASETS:
        path = tag_dir / f"{dataset}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        rows.sort(key=lambda row: row["i"])
        data[dataset] = rows
    return data


def mcnemar(rows_a: list[dict], rows_b: list[dict]) -> dict:
    by_a = {row["i"]: row for row in rows_a}
    by_b = {row["i"]: row for row in rows_b}
    common = sorted(set(by_a) & set(by_b))
    a_ok = sum(by_a[i]["pred"] == by_a[i]["gold"] for i in common)
    b_ok = sum(by_b[i]["pred"] == by_b[i]["gold"] for i in common)
    b_only = sum(by_a[i]["pred"] != by_a[i]["gold"] and by_b[i]["pred"] == by_b[i]["gold"] for i in common)
    a_only = sum(by_a[i]["pred"] == by_a[i]["gold"] and by_b[i]["pred"] != by_b[i]["gold"] for i in common)
    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        # Two-sided exact binomial test with p=0.5.
        extreme = max(a_only, b_only)
        tail = sum(math.comb(discordant, k) for k in range(extreme, discordant + 1)) / 2 ** discordant
        p_value = min(1.0, 2 * tail)
    return {"n": len(common), "a_correct": a_ok, "b_correct": b_ok,
            "delta": (a_ok - b_ok) / len(common) if common else 0.0,
            "a_only": a_only, "b_only": b_only, "p_value": p_value}


def bootstrap_delta(rows_a: list[dict], rows_b: list[dict], trials: int = 5000) -> tuple[float, float]:
    by_a = {row["i"]: row for row in rows_a}
    by_b = {row["i"]: row for row in rows_b}
    common = sorted(set(by_a) & set(by_b))
    diffs = [int(by_a[i]["pred"] == by_a[i]["gold"]) - int(by_b[i]["pred"] == by_b[i]["gold"])
             for i in common]
    rng = random.Random(0)
    values = []
    for _ in range(trials):
        sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        values.append(sum(sample) / len(sample))
    values.sort()
    return values[int(0.025 * trials)], values[int(0.975 * trials) - 1]


def dataset_row(rows: list[dict]) -> str:
    n = len(rows)
    correct = sum(row["pred"] == row["gold"] for row in rows)
    invalid = sum(row["pred"] is None for row in rows)
    low, high = wilson(correct, n)
    return (f"| {n} | {correct / n:.1%} | {low:.1%}–{high:.1%} | {invalid / n:.1%} | "
            f"{correct / max(1, n - invalid):.1%} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(Path(__file__).parent / "results" / "items"))
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "report.md"))
    parser.add_argument("--primary", default="sina")
    parser.add_argument("--baseline", default="base")
    args = parser.parse_args()
    root = Path(args.data)
    primary = load(root / args.primary)
    baseline = load(root / args.baseline) if (root / args.baseline).exists() else {}

    lines = ["# SINA-2.0 benchmark report", ""]
    lines.append("Protocol: 0-shot, native Nanbeige chat template with an empty think block "
                 "(`enable_thinking=False`), greedy decoding, single-letter answer. "
                 "Accuracy counts invalid/truncated answers as incorrect.")
    lines += ["", f"## {args.primary}", "",
              "| Dataset | n | Accuracy | 95% Wilson CI | Invalid | Accuracy (valid) |",
              "|---|---:|---:|---:|---:|---:|"]
    for dataset, rows in primary.items():
        lines.append(f"| {LABELS.get(dataset, dataset)} {dataset_row(rows)}")
    lines.append("")

    if baseline:
        lines += [f"## {args.primary} vs {args.baseline}", "",
                  "| Dataset | delta | 95% bootstrap CI | McNemar p | base-only | sina-only |",
                  "|---|---:|---:|---:|---:|---:|"]
        for dataset in primary:
            if dataset not in baseline:
                continue
            rows_a, rows_b = primary[dataset], baseline[dataset]
            test = mcnemar(rows_a, rows_b)
            low, high = bootstrap_delta(rows_a, rows_b)
            lines.append(f"| {LABELS.get(dataset, dataset)} | {test['delta']:+.1%} | "
                         f"{low:+.1%} to {high:+.1%} | {test['p_value']:.4f} | "
                         f"{test['b_only']} | {test['a_only']} |")
        lines.append("")

    for dataset, rows in primary.items():
        groups: dict[str, list[dict]] = {}
        for row in rows:
            groups.setdefault(str(row.get("group") or "all"), []).append(row)
        if len(groups) <= 1:
            continue
        lines += [f"## {LABELS.get(dataset, dataset)} by group", "",
                  "| Group | n | Accuracy |", "|---|---:|---:|"]
        for name, members in sorted(groups.items(), key=lambda pair: -len(pair[1])):
            correct = sum(row["pred"] == row["gold"] for row in members)
            lines.append(f"| {name} | {len(members)} | {correct / len(members):.1%} |")
        lines.append("")

    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
