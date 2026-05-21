from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from .config import settings


@dataclass
class OllamaClient:
    base_url: str = settings.ollama_base_url
    model: str = settings.ollama_model
    timeout_seconds: int = settings.timeout_seconds

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError(
                "The 'requests' package is required. Install dependencies with: pip install -r requirements.txt"
            ) from exc

        url = f"{self.base_url.rstrip('/')}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        response = requests.post(url, json=payload, timeout=self.timeout_seconds)
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "").strip()
