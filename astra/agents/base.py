from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Domain(str, Enum):
    MEDICAL = "medical"
    DISASTER = "disaster"
    EDUCATION = "education"
    GENERAL = "general"


@dataclass
class NormalizedInput:
    text: str
    image_caption: str | None
    transcript: str | None
    domain_hint: Domain


def infer_domain_hint(text: str) -> Domain:
    t = text.lower()
    medical_kw = (
        "pain",
        "fever",
        "bleed",
        "burn",
        "chest",
        "stroke",
        "chok",
        "first aid",
        "symptom",
        "patient",
        "injury",
        "wound",
    )
    disaster_kw = (
        "flood",
        "earthquake",
        "evacuat",
        "disaster",
        "triage",
        "emergency protocol",
        "hurricane",
        "wildfire",
    )
    edu_kw = (
        "homework",
        "fraction",
        "equation",
        "photosynthesis",
        "newton",
        "science",
        "math",
        "cell",
        "ecosystem",
    )
    scores = {
        Domain.MEDICAL: sum(1 for k in medical_kw if k in t),
        Domain.DISASTER: sum(1 for k in disaster_kw if k in t),
        Domain.EDUCATION: sum(1 for k in edu_kw if k in t),
    }
    best = max(scores, key=scores.get)  # type: ignore[arg-type]
    if scores[best] == 0:
        return Domain.GENERAL
    return best
