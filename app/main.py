from __future__ import annotations

import argparse

try:
    from dotenv import load_dotenv
except ImportError:  # Optional dependency; app still works via environment vars.
    def load_dotenv() -> None:
        return None

from .agent import AgentRunner
from .ollama_client import OllamaClient
from .prompts import PROMPT_PATTERNS, build_prompt


def run_prompt_mode(client: OllamaClient, pattern: str, task: str) -> str:
    prompt = build_prompt(pattern, task)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    return client.chat(messages, temperature=0.3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prompt engineering + agentic AI demo with Ollama"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    prompt_parser = subparsers.add_parser(
        "prompt", help="Run prompt engineering patterns"
    )
    prompt_parser.add_argument("--task", required=True, help="Task for the model")
    prompt_parser.add_argument(
        "--pattern",
        default="baseline",
        choices=sorted(PROMPT_PATTERNS.keys()),
        help="Prompt pattern to apply",
    )

    agent_parser = subparsers.add_parser("agent", help="Run agentic tool-using loop")
    agent_parser.add_argument("--task", required=True, help="Task for the agent")
    agent_parser.add_argument(
        "--max-steps", type=int, default=6, help="Maximum agent steps"
    )
    agent_parser.add_argument(
        "--trace",
        action="store_true",
        help="Print structured trace events for each agent step",
    )
    agent_parser.add_argument(
        "--trace-file",
        default="",
        help="Optional file path to append JSONL trace events",
    )

    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    client = OllamaClient()

    if args.mode == "prompt":
        result = run_prompt_mode(client, args.pattern, args.task)
    else:
        runner = AgentRunner(
            client=client,
            max_steps=args.max_steps,
            trace=args.trace,
            trace_file=args.trace_file or None,
        )
        result = runner.run(args.task)

    print(result)


if __name__ == "__main__":
    main()
