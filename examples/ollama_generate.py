#!/usr/bin/env python3
"""
Minimal offline-capable Ollama client using HTTP (no ollama Python package required).

Prerequisite:
  ollama serve
  ollama pull gemma:7b
"""

import json
import sys

import requests

OLLAMA = "http://127.0.0.1:11434"
MODEL = "gemma:7b"


def generate(prompt: str, system: str | None = None) -> str:
    payload: dict = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2},
    }
    if system:
        payload["system"] = system
    r = requests.post(f"{OLLAMA}/api/generate", json=payload, timeout=120)
    r.raise_for_status()
    return (r.json().get("response") or "").strip()


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Summarize triage in one sentence."
    print(generate(q))
