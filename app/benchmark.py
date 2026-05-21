from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from .ollama_client import OllamaClient
from .prompts import PROMPT_PATTERNS, build_prompt


@dataclass
class PatternResult:
    pattern: str
    response: str
    scores: Dict[str, float]
    total: float


def _response_metrics(response: str) -> Dict[str, float]:
    """Heuristic quality metrics on a 0-10 scale."""
    text = response.strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)
    unique_ratio = (len(set(w.lower() for w in words)) / word_count) if word_count else 0.0

    # Brevity balance: reward medium-length responses.
    brevity = 10.0
    if word_count < 40:
        brevity = max(2.0, word_count / 4.0)
    elif word_count > 350:
        brevity = max(2.0, 10.0 - ((word_count - 350) / 50.0))

    structure_markers = [
        bool(re.search(r"^#", text, flags=re.MULTILINE)),
        bool(re.search(r"^\d+\.\s", text, flags=re.MULTILINE)),
        bool(re.search(r"^-\s", text, flags=re.MULTILINE)),
        bool(re.search(r"\bGoal\b|\bRisks\b|\bNext\b", text, flags=re.IGNORECASE)),
    ]
    structure = min(10.0, 2.5 * sum(1 for marker in structure_markers if marker))

    clarity = min(10.0, 4.0 + (unique_ratio * 8.0))
    completeness = min(10.0, max(2.0, len(lines) * 1.2))

    return {
        "brevity": round(brevity, 2),
        "structure": round(structure, 2),
        "clarity": round(clarity, 2),
        "completeness": round(completeness, 2),
    }


def _weighted_total(scores: Dict[str, float]) -> float:
    weights = {
        "clarity": 0.35,
        "completeness": 0.30,
        "structure": 0.20,
        "brevity": 0.15,
    }
    total = sum(scores[key] * weights[key] for key in weights)
    return round(total, 2)


def evaluate_patterns(task: str, temperature: float = 0.3) -> List[PatternResult]:
    client = OllamaClient()
    results: List[PatternResult] = []

    for pattern in sorted(PROMPT_PATTERNS.keys()):
        prompt = build_prompt(pattern, task)
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        response = client.chat(messages, temperature=temperature)
        scores = _response_metrics(response)
        total = _weighted_total(scores)
        results.append(PatternResult(pattern=pattern, response=response, scores=scores, total=total))

    return sorted(results, key=lambda item: item.total, reverse=True)


def _print_summary(task: str, results: List[PatternResult]) -> None:
    print("=" * 80)
    print("Prompt Pattern Benchmark")
    print("=" * 80)
    print(f"Task: {task}")
    print()

    header = f"{'Pattern':<12} {'Total':>6} {'Clarity':>8} {'Complete':>9} {'Structure':>9} {'Brevity':>8}"
    print(header)
    print("-" * len(header))

    for item in results:
        print(
            f"{item.pattern:<12} "
            f"{item.total:>6.2f} "
            f"{item.scores['clarity']:>8.2f} "
            f"{item.scores['completeness']:>9.2f} "
            f"{item.scores['structure']:>9.2f} "
            f"{item.scores['brevity']:>8.2f}"
        )

    print()
    winner = results[0]
    print(f"Top pattern: {winner.pattern} (score={winner.total:.2f})")
    print()

    for item in results:
        preview = item.response.replace("\n", " ").strip()
        if len(preview) > 220:
            preview = preview[:220] + "..."
        print(f"[{item.pattern}] {preview}")


def _save_json(path: str, task: str, results: List[PatternResult]) -> None:
    output = {
        "task": task,
        "results": [asdict(item) for item in results],
    }
    target = Path(path)
    target.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print()
    print(f"Saved JSON report to: {target}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark output quality across prompt patterns for the same task"
    )
    parser.add_argument("--task", required=True, help="Single task to evaluate across all patterns")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Model temperature used for each pattern run",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional path to save benchmark results as JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = evaluate_patterns(task=args.task, temperature=args.temperature)
    _print_summary(task=args.task, results=results)

    if args.json_out:
        _save_json(args.json_out, args.task, results)


if __name__ == "__main__":
    main()
