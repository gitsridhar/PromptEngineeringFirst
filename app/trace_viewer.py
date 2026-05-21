from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List


@dataclass
class RunStats:
    steps_to_final: int | None = None
    parse_failed: bool = False


@dataclass
class TraceSummary:
    generated_at_utc: str
    files_scanned: int
    runs_detected: int
    runs_with_final_answer: int
    average_steps_to_final: float
    parse_failures: int
    parse_failure_rate_percent: float
    tool_call_frequency: Dict[str, int]


def _read_events(path: Path) -> List[dict]:
    events: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                # Skip malformed lines so one bad line does not block analysis.
                continue
            if isinstance(payload, dict) and payload.get("event"):
                payload["_source_file"] = str(path)
                payload["_line_no"] = line_no
                events.append(payload)
    return events


def _expand_input_patterns(inputs: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for pattern in inputs:
        # Supports explicit file paths and glob patterns like traces/*.jsonl.
        matches = sorted(Path().glob(pattern))
        if matches:
            files.extend(path for path in matches if path.is_file())
        else:
            path = Path(pattern)
            if path.is_file():
                files.append(path)
    # Deduplicate while preserving deterministic order.
    deduped: List[Path] = []
    seen = set()
    for file in files:
        resolved = str(file.resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(file)
    return deduped


def _segment_runs(events: List[dict]) -> List[List[dict]]:
    runs: List[List[dict]] = []
    current: List[dict] = []

    for event in events:
        if event.get("event") == "agent_start":
            if current:
                runs.append(current)
                current = []
        current.append(event)

    if current:
        runs.append(current)

    return runs


def _analyze_run(run_events: List[dict]) -> RunStats:
    stats = RunStats()

    for event in run_events:
        name = event.get("event")
        if name == "parse_error":
            stats.parse_failed = True
        if name == "agent_final":
            step = event.get("step")
            if isinstance(step, int):
                stats.steps_to_final = step

    return stats


def _build_summary(files: List[Path]) -> TraceSummary | None:
    all_events: List[dict] = []
    tool_calls = Counter()

    for file in files:
        events = _read_events(file)
        all_events.extend(events)
        for event in events:
            if event.get("event") == "tool_call":
                tool_name = str(event.get("tool_name", "")).strip() or "unknown"
                tool_calls[tool_name] += 1

    if not all_events:
        return None

    # Preserve append order in files by processing files in sorted input order.
    runs = _segment_runs(all_events)

    run_stats = [_analyze_run(run) for run in runs]
    total_runs = len(run_stats)
    parse_failures = sum(1 for item in run_stats if item.parse_failed)
    parse_failure_rate = (parse_failures / total_runs) * 100 if total_runs else 0.0

    finalized_steps = [item.steps_to_final for item in run_stats if item.steps_to_final is not None]
    avg_steps_to_final = (
        sum(finalized_steps) / len(finalized_steps) if finalized_steps else 0.0
    )

    return TraceSummary(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        files_scanned=len(files),
        runs_detected=total_runs,
        runs_with_final_answer=len(finalized_steps),
        average_steps_to_final=round(avg_steps_to_final, 4),
        parse_failures=parse_failures,
        parse_failure_rate_percent=round(parse_failure_rate, 4),
        tool_call_frequency=dict(tool_calls),
    )


def _print_summary(summary: TraceSummary) -> None:
    tool_calls = Counter(summary.tool_call_frequency)

    print("=" * 72)
    print("Agent Trace Summary")
    print("=" * 72)
    print(f"Files scanned: {summary.files_scanned}")
    print(f"Runs detected: {summary.runs_detected}")
    print(f"Runs with final answer: {summary.runs_with_final_answer}")
    print(f"Average steps-to-final: {summary.average_steps_to_final:.2f}")
    print(
        "Parse-failure rate: "
        f"{summary.parse_failure_rate_percent:.2f}% "
        f"({summary.parse_failures}/{summary.runs_detected})"
    )
    print()

    print("Tool-call frequency:")
    if not tool_calls:
        print("- No tool_call events found")
    else:
        for tool_name, count in tool_calls.most_common():
            print(f"- {tool_name}: {count}")


def _write_json(path: Path, summary: TraceSummary) -> None:
    payload = {
        "generated_at_utc": summary.generated_at_utc,
        "files_scanned": summary.files_scanned,
        "runs_detected": summary.runs_detected,
        "runs_with_final_answer": summary.runs_with_final_answer,
        "average_steps_to_final": summary.average_steps_to_final,
        "parse_failures": summary.parse_failures,
        "parse_failure_rate_percent": summary.parse_failure_rate_percent,
        "tool_call_frequency": summary.tool_call_frequency,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path, summary: TraceSummary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerow(["generated_at_utc", summary.generated_at_utc])
        writer.writerow(["files_scanned", summary.files_scanned])
        writer.writerow(["runs_detected", summary.runs_detected])
        writer.writerow(["runs_with_final_answer", summary.runs_with_final_answer])
        writer.writerow(["average_steps_to_final", summary.average_steps_to_final])
        writer.writerow(["parse_failures", summary.parse_failures])
        writer.writerow(["parse_failure_rate_percent", summary.parse_failure_rate_percent])

        for tool_name, count in sorted(summary.tool_call_frequency.items()):
            writer.writerow([f"tool_call_frequency.{tool_name}", count])


def _append_ledger_row(
    path: Path,
    summary: TraceSummary,
    files: List[Path],
    run_tag: str,
) -> None:
    """Append one execution summary row for time-series charting."""
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "generated_at_utc",
        "run_tag",
        "files_scanned",
        "runs_detected",
        "runs_with_final_answer",
        "average_steps_to_final",
        "parse_failures",
        "parse_failure_rate_percent",
        "total_tool_calls",
        "top_tool_name",
        "top_tool_count",
        "source_files",
        "tool_call_frequency_json",
    ]

    total_tool_calls = sum(summary.tool_call_frequency.values())
    if summary.tool_call_frequency:
        top_tool_name, top_tool_count = max(
            summary.tool_call_frequency.items(), key=lambda item: item[1]
        )
    else:
        top_tool_name, top_tool_count = "", 0

    row = {
        "generated_at_utc": summary.generated_at_utc,
        "run_tag": run_tag,
        "files_scanned": summary.files_scanned,
        "runs_detected": summary.runs_detected,
        "runs_with_final_answer": summary.runs_with_final_answer,
        "average_steps_to_final": summary.average_steps_to_final,
        "parse_failures": summary.parse_failures,
        "parse_failure_rate_percent": summary.parse_failure_rate_percent,
        "total_tool_calls": total_tool_calls,
        "top_tool_name": top_tool_name,
        "top_tool_count": top_tool_count,
        "source_files": ";".join(str(file) for file in files),
        "tool_call_frequency_json": json.dumps(summary.tool_call_frequency, sort_keys=True),
    }

    should_write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if should_write_header:
            writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate metrics from agent trace JSONL files"
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Trace files or glob patterns (example: traces/*.jsonl)",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional path to save aggregated summary as JSON",
    )
    parser.add_argument(
        "--csv-out",
        default="",
        help="Optional path to save aggregated summary as CSV",
    )
    parser.add_argument(
        "--ledger-csv",
        default="",
        help="Optional append-only CSV ledger path for time-series tracking",
    )
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional label for this execution (example: baseline-model-a)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = _expand_input_patterns(args.inputs)
    if not files:
        print("No matching trace files found.")
        return
    summary = _build_summary(files)
    if summary is None:
        print("No trace events found in the provided files.")
        return

    _print_summary(summary)

    if args.json_out:
        json_path = Path(args.json_out)
        _write_json(json_path, summary)
        print(f"\nSaved JSON summary to: {json_path}")

    if args.csv_out:
        csv_path = Path(args.csv_out)
        _write_csv(csv_path, summary)
        print(f"Saved CSV summary to: {csv_path}")

    if args.ledger_csv:
        ledger_path = Path(args.ledger_csv)
        _append_ledger_row(
            path=ledger_path,
            summary=summary,
            files=files,
            run_tag=args.run_tag,
        )
        print(f"Appended time-series row to ledger: {ledger_path}")


if __name__ == "__main__":
    main()
