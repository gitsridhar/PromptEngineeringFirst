# Prompt Engineering + Agentic AI Demo (Ollama + Python)

This project demonstrates:

- Prompt engineering patterns (`baseline`, `role`, `fewshot`, `structured`, `cot-lite`)
- A lightweight agentic loop that can call tools (`calculator`, `datetime`, `text_stats`)
- Integration with a local Ollama model over HTTP

## 1) Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running locally
- A pulled model (example):

```bash
ollama pull llama3.1:8b
```

## 2) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` if needed:

- `OLLAMA_BASE_URL` default: `http://localhost:11434`
- `OLLAMA_MODEL` default: `llama3.1:8b`

## 3) Run Prompt Engineering Demos

Baseline:

```bash
python -m app.main prompt --pattern baseline --task "Design a 2-week study plan for prompt engineering"
```

Few-shot:

```bash
python -m app.main prompt --pattern fewshot --task "Create a release plan for an AI chatbot MVP"
```

Structured output:

```bash
python -m app.main prompt --pattern structured --task "Plan an AI support assistant rollout"
```

## 4) Run Agentic Demo

```bash
python -m app.main agent --task "What is (27*14)+8, what time is it now, and summarize both in one sentence"
```

The agent will decide when to call tools and when to produce the final answer.

Enable step tracing for prompt tuning:

```bash
python -m app.main agent --trace --task "Research latest prompt engineering guidance and summarize"
```

Save trace logs to JSONL for analysis:

```bash
python -m app.main agent --trace --trace-file traces/agent-run.jsonl --task "Read README.md and propose 3 improvements"
```

## 5) Trace Viewer

Aggregate metrics across multiple trace runs:

```bash
python -m app.trace_viewer traces/*.jsonl
```

You can also pass explicit files:

```bash
python -m app.trace_viewer traces/run1.jsonl traces/run2.jsonl
```

Export summary to JSON and CSV for charting:

```bash
python -m app.trace_viewer traces/*.jsonl --json-out reports/trace-summary.json --csv-out reports/trace-summary.csv
```

Append one row per execution to a long-running CSV ledger (ideal for Excel/Sheets):

```bash
python -m app.trace_viewer traces/*.jsonl --ledger-csv reports/trace-ledger.csv --run-tag "experiment-a"
```

The viewer reports:

- Tool-call frequency
- Average steps-to-final (for runs that reached `agent_final`)
- Parse-failure rate (runs containing `parse_error`)

## 6) Suggested Experiments

- Compare outputs across prompt patterns for the same task.
- Change model temperature in `app/ollama_client.py`.
- Add a new tool in `app/tools.py` and include it in the agent system prompt.
- Inspect trace logs to tune the agent system prompt and tool usage behavior.

## 7) Benchmark Prompt Patterns

Run all prompt patterns on the same task and rank them with heuristic quality scores
(`clarity`, `completeness`, `structure`, `brevity`):

```bash
python -m app.benchmark --task "Create a go-to-market plan for an AI writing assistant"
```

Optional JSON report export:

```bash
python -m app.benchmark --task "Create a go-to-market plan for an AI writing assistant" --json-out benchmark-report.json
```
# PromptEngineeringFirst
