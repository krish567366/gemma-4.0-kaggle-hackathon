from __future__ import annotations

import json
from dataclasses import dataclass

import requests

from astra.config import settings


@dataclass
class GenerateResult:
    text: str
    model_used: str
    done: bool


class OllamaClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.fallback_model = fallback_model or settings.ollama_fallback_model
        self.timeout_s = timeout_s

    def generate(self, prompt: str, system: str | None = None, temperature: float = 0.2) -> GenerateResult:
        url = f"{self.base_url}/api/generate"
        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system

        try:
            r = requests.post(url, json=payload, timeout=self.timeout_s)
            r.raise_for_status()
            data = r.json()
            return GenerateResult(text=(data.get("response") or "").strip(), model_used=self.model, done=bool(data.get("done")))
        except (requests.RequestException, json.JSONDecodeError, KeyError):
            pass

        payload["model"] = self.fallback_model
        r = requests.post(url, json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        data = r.json()
        return GenerateResult(
            text=(data.get("response") or "").strip(),
            model_used=self.fallback_model,
            done=bool(data.get("done")),
        )

    def health(self) -> dict:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5.0)
            r.raise_for_status()
            return {"ok": True, "ollama_reachable": True, "tags": r.json()}
        except requests.RequestException as e:
            return {"ok": False, "ollama_reachable": False, "error": str(e)}
