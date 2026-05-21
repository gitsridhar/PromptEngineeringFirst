from __future__ import annotations

from typing import Dict


PROMPT_PATTERNS: Dict[str, str] = {
    "baseline": "Answer the user request clearly and concisely.\n\nUser request: {task}",
    "role": (
        "You are a senior AI product strategist. "
        "Provide practical, business-ready recommendations with clear trade-offs.\n\n"
        "Task: {task}"
    ),
    "fewshot": (
        "You are given examples. Follow the same structure and quality.\n\n"
        "Example 1\n"
        "Task: Write a product launch summary\n"
        "Answer:\n"
        "- Audience: B2B developers\n"
        "- Core value: 40% faster integration\n"
        "- Risk: migration friction\n"
        "- Mitigation: phased rollout\n\n"
        "Example 2\n"
        "Task: Create a hiring scorecard\n"
        "Answer:\n"
        "- Must-have skills: Python, testing, cloud\n"
        "- Behavioral signals: ownership, feedback uptake\n"
        "- Interview loop: coding, system design, values\n\n"
        "Now solve:\n"
        "Task: {task}"
    ),
    "structured": (
        "Return output in strict markdown with sections:\n"
        "1. Goal\n"
        "2. Constraints\n"
        "3. Proposed Approach\n"
        "4. Risks\n"
        "5. Next 3 Actions\n\n"
        "Task: {task}"
    ),
    "cot-lite": (
        "Think through the problem privately, then provide only the final concise answer. "
        "Do not reveal private reasoning steps.\n\n"
        "Task: {task}"
    ),
}


def build_prompt(pattern: str, task: str) -> str:
    if pattern not in PROMPT_PATTERNS:
        valid = ", ".join(sorted(PROMPT_PATTERNS))
        raise ValueError(f"Unknown pattern '{pattern}'. Valid: {valid}")
    return PROMPT_PATTERNS[pattern].format(task=task)
