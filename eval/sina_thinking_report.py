"""Paired report for the 150-item MedQA thinking-mode probe."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "temp" / "benchmark"


def read_jsonl(path: Path) -> dict[int, dict]:
    rows = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                rows[int(row["i"])] = row
    return rows


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - margin, centre + margin)


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided binomial test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap(diffs: list[int], reps: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(reps):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def load_summary(tag: str) -> dict | None:
    path = BENCH / f"thinking-{tag}-summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def describe(tag: str) -> dict | None:
    summary = load_summary(tag)
    if summary is None:
        return None
    rows = read_jsonl(BENCH / "items" / "thinking" / tag / "medqa.jsonl")
    if not rows:
        return None
    cap = int(summary["max_new_tokens"])
    values = list(rows.values())
    correct = sum(row["pred"] == row["gold"] for row in values)
    invalid = sum(row["pred"] is None for row in values)
    truncated = sum(int(row["tokens"]) >= cap for row in values)
    token_counts = sorted(int(row["tokens"]) for row in values)
    low, high = wilson(correct, len(values))
    return {
        "tag": tag, "n": len(values), "correct": correct, "accuracy": correct / len(values),
        "ci": (low, high), "invalid": invalid, "truncated": truncated,
        "median_tokens": token_counts[len(token_counts) // 2],
        "mean_tokens": sum(token_counts) / len(token_counts),
        "rows": rows, "cap": cap,
    }


def pair(a: dict[int, dict], b: dict[int, dict], label_a: str, label_b: str) -> None:
    common = sorted(set(a) & set(b))
    if not common:
        return
    both = sum(a[i]["pred"] == a[i]["gold"] and b[i]["pred"] == b[i]["gold"] for i in common)
    only_a = sum(a[i]["pred"] == a[i]["gold"] and b[i]["pred"] != b[i]["gold"] for i in common)
    only_b = sum(a[i]["pred"] != a[i]["gold"] and b[i]["pred"] == b[i]["gold"] for i in common)
    neither = len(common) - both - only_a - only_b
    diffs = [
        int(a[i]["pred"] == a[i]["gold"]) - int(b[i]["pred"] == b[i]["gold"])
        for i in common
    ]
    low, high = bootstrap(diffs)
    delta = (only_a - only_b) / len(common)
    print(f"\n{label_a} vs {label_b} (n={len(common)})")
    print(f"  {label_a} {both + only_a}/{len(common)} = {(both + only_a) / len(common):.1%}")
    print(f"  {label_b} {both + only_b}/{len(common)} = {(both + only_b) / len(common):.1%}")
    print(f"  delta {delta:+.1%}  bootstrap 95% CI {low:+.1%} to {high:+.1%}  McNemar p={mcnemar(only_a, only_b):.4f}")
    print(f"  discordant: {label_a}-only {only_a}, {label_b}-only {only_b}, both {both}, neither {neither}")


def main() -> None:
    tags = [tag for tag in ("sina", "base") if load_summary(tag)]
    if not tags:
        print("No thinking summaries found yet.")
        return
    described = {}
    for tag in tags:
        info = describe(tag)
        if info is None:
            print(f"{tag}: summary exists but item file is missing.")
            continue
        described[tag] = info
        low, high = info["ci"]
        print(f"\n{tag}: {info['correct']}/{info['n']} = {info['accuracy']:.1%} "
              f"(95% CI {low:.1%}-{high:.1%}); invalid {info['invalid']}, "
              f"truncated {info['truncated']}/{info['n']}, median {info['median_tokens']} tokens, "
              f"mean {info['mean_tokens']:.0f}")
    for tag, info in described.items():
        full = read_jsonl(BENCH / "items" / tag / "medqa.jsonl")
        pair(info["rows"], full, f"thinking-{tag}", f"no-thinking-{tag}")
    if "sina" in described and "base" in described:
        pair(described["sina"]["rows"], described["base"]["rows"], "thinking-sina", "thinking-base")


if __name__ == "__main__":
    main()
