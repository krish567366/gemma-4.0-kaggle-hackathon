"""
Optional Hugging Face path for Gemma-class models with 4-bit / 8-bit loading.

Install (when online once):
  pip install transformers accelerate bitsandbytes sentencepiece

This module is optional at runtime: import only when HF backend is selected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class HFGenerateResult:
    text: str
    model_id: str


def load_model_4bit(
    model_id: str,
    device_map: str | dict[str, Any] = "auto",
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True,
    )
    return model, tokenizer


def load_model_8bit(model_id: str, device_map: str | dict[str, Any] = "auto") -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True,
    )
    return model, tokenizer


def generate_hf(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
) -> HFGenerateResult:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    if text.startswith(prompt):
        text = text[len(prompt) :].strip()
    return HFGenerateResult(text=text, model_id=getattr(model.config, "name_or_path", "hf-model"))


# Example (run after model weights are available locally or cached):
#
# if __name__ == "__main__":
#     mid = "google/gemma-2-2b-it"
#     model, tok = load_model_4bit(mid)
#     print(generate_hf(model, tok, "Explain triage in one paragraph.").text)
