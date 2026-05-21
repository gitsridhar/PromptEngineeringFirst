from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from dataclasses import dataclass
from typing import Any, Dict, List

from .ollama_client import OllamaClient
from .tools import TOOLS


AGENT_SYSTEM_PROMPT = """
You are an autonomous assistant that can use tools.

Available tools:
- calculator(input: arithmetic expression)
- datetime(input: ignored)
- text_stats(input: text)
- read_file(input: JSON string, e.g. {"path":"README.md","max_chars":4000})
- web_search(input: JSON string, e.g. {"query":"latest ollama model list","max_results":5})

At each step, return exactly one JSON object and nothing else.
Use this schema:
{
  "thought": "brief rationale",
  "action": "tool" | "final",
    "tool_name": "calculator|datetime|text_stats|read_file|web_search",
  "tool_input": "string input for tool",
  "final_answer": "only when action is final"
}

Rules:
- If a tool is needed, use action="tool".
- If you have enough information, use action="final".
- Keep thought short.
""".strip()


@dataclass
class AgentRunner:
    client: OllamaClient
    max_steps: int = 6
    trace: bool = False
    trace_file: str | None = None

    def _trace_event(self, event: Dict[str, Any]) -> None:
        if not self.trace:
            return

        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            **event,
        }

        print(f"[trace] {json.dumps(payload, ensure_ascii=True)}")

        if self.trace_file:
            path = Path(self.trace_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=True) + "\n")

    def _extract_json(self, text: str) -> Dict[str, str]:
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                raise ValueError("Model did not return JSON")
            return json.loads(match.group(0))

    def run(self, task: str) -> str:
        messages: List[Dict[str, str]] = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}]
        messages.append({"role": "user", "content": f"Task: {task}"})
        self._trace_event(
            {
                "event": "agent_start",
                "task": task,
                "max_steps": self.max_steps,
            }
        )

        for step in range(1, self.max_steps + 1):
            raw = self.client.chat(messages, temperature=0.1)
            self._trace_event(
                {
                    "event": "model_response",
                    "step": step,
                    "raw": raw,
                }
            )

            try:
                action_obj = self._extract_json(raw)
            except Exception:
                self._trace_event(
                    {
                        "event": "parse_error",
                        "step": step,
                        "raw": raw,
                    }
                )
                return f"Agent stopped at step {step}. Raw response:\n{raw}"

            self._trace_event(
                {
                    "event": "parsed_action",
                    "step": step,
                    "action_obj": action_obj,
                }
            )

            action = action_obj.get("action", "").strip().lower()
            if action == "final":
                final_answer = action_obj.get("final_answer", "(No final_answer provided)")
                self._trace_event(
                    {
                        "event": "agent_final",
                        "step": step,
                        "final_answer": final_answer,
                    }
                )
                return final_answer

            if action != "tool":
                self._trace_event(
                    {
                        "event": "invalid_action",
                        "step": step,
                        "action_obj": action_obj,
                    }
                )
                return f"Agent returned invalid action at step {step}: {action_obj}"

            tool_name = action_obj.get("tool_name", "").strip()
            tool_input = action_obj.get("tool_input", "")
            self._trace_event(
                {
                    "event": "tool_call",
                    "step": step,
                    "tool_name": tool_name,
                    "tool_input": tool_input,
                }
            )

            if tool_name not in TOOLS:
                observation = f"Tool '{tool_name}' is not available."
            else:
                try:
                    observation = TOOLS[tool_name](tool_input)
                except Exception as exc:
                    observation = f"Tool error: {exc}"

            self._trace_event(
                {
                    "event": "tool_result",
                    "step": step,
                    "tool_name": tool_name,
                    "observation": observation,
                }
            )

            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": f"Observation from {tool_name}: {observation}",
                }
            )

        self._trace_event(
            {
                "event": "max_steps_reached",
                "max_steps": self.max_steps,
            }
        )
        return "Max steps reached before final answer."
