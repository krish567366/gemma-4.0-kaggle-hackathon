from __future__ import annotations

import io
from typing import TYPE_CHECKING

from PIL import Image

from astra.config import settings

if TYPE_CHECKING:
    pass


def describe_image_basic(image_bytes: bytes) -> str:
    """Lightweight offline description: size, mode, rough brightness (no external API)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    extrema = img.getextrema()
    if isinstance(extrema[0], tuple):
        means = [sum(e) / 2 for e in extrema]
        avg = sum(means) / len(means)
    else:
        avg = sum(extrema) / 2
    if avg < 60:
        tone = "very dark"
    elif avg > 200:
        tone = "very bright"
    else:
        tone = "moderate lighting"
    return (
        f"Image {w}x{h}px, {tone}. "
        "For injury or scene assessment, pair this with a generative vision model locally if deployed; "
        "this build uses captioning when BLIP dependencies are available."
    )


def caption_image_blip(image_bytes: bytes) -> str:
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    model_name = settings.blip_model_name
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    raw = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = processor(raw, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=64)
    return processor.decode(out[0], skip_special_tokens=True).strip()


def transcribe_audio_faster_whisper(audio_bytes: bytes, filename: str = "audio") -> str:
    import tempfile
    from pathlib import Path

    from faster_whisper import WhisperModel

    suffix = Path(filename).suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        path = tmp.name
    try:
        model = WhisperModel(settings.whisper_model_size, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(path, beam_size=1)
        return " ".join(s.text.strip() for s in segments).strip()
    finally:
        Path(path).unlink(missing_ok=True)
