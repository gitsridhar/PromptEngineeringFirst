from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path
from urllib.parse import urlencode
from typing import Callable, Dict


def safe_calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely using AST checks."""
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.Mod,
        ast.FloorDiv,
        ast.USub,
        ast.UAdd,
        ast.Constant,
    )

    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError("Unsupported expression")

    result = eval(compile(tree, "<calculator>", "eval"), {"__builtins__": {}}, {})
    return str(result)


def current_datetime(_: str = "") -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def text_stats(text: str) -> str:
    words = len([w for w in text.split() if w.strip()])
    chars = len(text)
    return f"words={words}, chars={chars}"


def read_workspace_file(tool_input: str) -> str:
    """
    Read a file from the current workspace.

    Input format (JSON string):
    {"path": "README.md", "max_chars": 4000}
    """
    try:
        payload = json.loads(tool_input)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON input. Expected: {\"path\": \"...\", \"max_chars\": 4000}") from exc

    rel_path = payload.get("path", "")
    max_chars = int(payload.get("max_chars", 4000))
    if not rel_path:
        raise ValueError("Missing 'path' in tool input")

    max_chars = max(200, min(max_chars, 20000))
    workspace_root = Path.cwd().resolve()
    target = (workspace_root / rel_path).resolve()

    # Restrict reads to workspace only.
    if workspace_root not in target.parents and target != workspace_root:
        raise ValueError("Path is outside workspace")
    if not target.exists():
        raise ValueError(f"File not found: {rel_path}")
    if not target.is_file():
        raise ValueError(f"Not a file: {rel_path}")

    content = target.read_text(encoding="utf-8", errors="replace")
    if len(content) > max_chars:
        return content[:max_chars] + "\n... [truncated]"
    return content


def web_search(tool_input: str) -> str:
    """
    Search the web using DuckDuckGo Instant Answer API.

    Input format (JSON string):
    {"query": "prompt engineering best practices", "max_results": 5}
    """
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "The 'requests' package is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    try:
        payload = json.loads(tool_input)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON input. Expected: {\"query\": \"...\", \"max_results\": 5}") from exc

    query = (payload.get("query") or "").strip()
    max_results = int(payload.get("max_results", 5))
    max_results = max(1, min(max_results, 10))
    if not query:
        raise ValueError("Missing 'query' in tool input")

    params = {
        "q": query,
        "format": "json",
        "no_html": "1",
        "no_redirect": "1",
    }
    url = f"https://api.duckduckgo.com/?{urlencode(params)}"
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    data = response.json()

    lines = []
    abstract = (data.get("AbstractText") or "").strip()
    abstract_url = (data.get("AbstractURL") or "").strip()
    if abstract:
        lines.append(f"- Abstract: {abstract}")
        if abstract_url:
            lines.append(f"  Source: {abstract_url}")

    related = data.get("RelatedTopics") or []
    count = 0
    for item in related:
        if count >= max_results:
            break
        if "Text" in item and "FirstURL" in item:
            lines.append(f"- {item['Text']} ({item['FirstURL']})")
            count += 1
            continue

        nested = item.get("Topics") if isinstance(item, dict) else None
        if not nested:
            continue
        for sub in nested:
            if count >= max_results:
                break
            if "Text" in sub and "FirstURL" in sub:
                lines.append(f"- {sub['Text']} ({sub['FirstURL']})")
                count += 1

    if not lines:
        lines.append("- No direct results returned by DuckDuckGo Instant Answer API.")

    return "\n".join(lines)


TOOLS: Dict[str, Callable[[str], str]] = {
    "calculator": safe_calculator,
    "datetime": current_datetime,
    "text_stats": text_stats,
    "read_file": read_workspace_file,
    "web_search": web_search,
}
