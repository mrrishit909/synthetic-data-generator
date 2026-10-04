"""PII masking: find personal identifiers with patterns (regex) and named-entity recognition (spaCy), and replace
them with mock values before anything reaches a model.

Two uses:
  detect_column()  decides whether a table column holds names, SSNs, phones, e-mails ... (those columns are never modeled)
  scrub_text()     replaces identifiers inside free text, consistently (the same original always maps to the same mock)
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import pandas as pd
from faker import Faker

PATTERNS: dict[str, re.Pattern[str]] = {
    "ssn": re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "ip_address": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    "address": re.compile(r"\b\d{1,6}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)\b\.?"),
}
HEADER_HINTS = {
    "name": ("name", "surname", "first_name", "last_name", "fullname"), "ssn": ("ssn", "social_security", "national_id"),
    "phone": ("phone", "mobile", "telephone", "tel"), "email": ("email", "e_mail"),
    "address": ("address", "street", "addr"), "credit_card": ("card_number", "credit_card", "pan"),
}
NER_LABELS = {"PERSON": "name", "GPE": "place", "LOC": "place", "ORG": "organization"}


def luhn_ok(digits: str) -> bool:
    nums = [int(d) for d in re.sub(r"\D", "", digits)]
    total = sum(nums[-1::-2]) + sum(sum(divmod(2 * d, 10)) for d in nums[-2::-2])
    return len(nums) >= 13 and total % 10 == 0


@lru_cache(maxsize=1)
def _nlp() -> Any:
    try:
        import spacy
        return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    except Exception:      # spaCy or its model is not installed: patterns still work
        return None


def ner_available() -> bool:
    return _nlp() is not None


def detect_column(name: str, values: pd.Series) -> str | None:
    """The kind of PII a column holds, or None. Header hints first, then the share of values matching a pattern,
    then NER for person names."""
    sample = values.dropna().astype(str).head(200)
    if sample.empty:
        return None
    header = re.sub(r"[^a-z]+", "_", name.lower()).strip("_")
    for kind, hints in HEADER_HINTS.items():
        if any(header == h or header.endswith("_" + h) or header.startswith(h + "_") for h in hints):
            return kind
    for kind, pattern in PATTERNS.items():
        hits = sample.map(lambda v, p=pattern, k=kind: bool(p.fullmatch(v.strip())) and (k != "credit_card" or luhn_ok(v)))
        if hits.mean() > 0.5:
            return kind
    nlp = _nlp()
    if nlp is not None and sample.str.contains(" ").mean() > 0.5 and sample.str.len().mean() < 40:
        docs = list(nlp.pipe(sample.head(60).tolist()))
        people = sum(1 for d in docs if len(d.ents) == 1 and d.ents[0].label_ == "PERSON" and len(d.ents[0].text) >= len(d.text) - 2)
        if people / len(docs) > 0.5:
            return "name"
    return None


class Mocker:
    """Mock values in recognisably fake ranges: SSNs start with 900 (never issued), phones use 555-01xx,
    e-mails use example.com. The same original always gets the same replacement."""

    def __init__(self, seed: int = 0, locale: str = "en_US") -> None:
        self.fake = Faker(locale)
        self.fake.seed_instance(seed)
        self.seen: dict[tuple[str, str], str] = {}

    def new(self, kind: str) -> str:
        f = self.fake
        if kind == "ssn":
            return f.numerify("900-##-####")
        if kind == "phone":
            return f.numerify("(###) 555-01##")
        if kind == "email":
            return f"{f.user_name()}@example.com"
        if kind == "credit_card":
            return "0000-0000-0000-0000"
        if kind == "ip_address":
            return f"192.0.2.{f.random_int(1, 254)}"        # TEST-NET-1: reserved for documentation
        if kind == "address":
            return f.street_address()
        if kind == "place":
            return f.city()
        if kind == "organization":
            return f.company()
        return str(f.name())

    def replace(self, kind: str, original: str) -> str:
        key = (kind, original.strip().lower())
        if key not in self.seen:
            self.seen[key] = self.new(kind)
        return self.seen[key]

    def column(self, kind: str, n: int) -> list[str]:
        return [self.new(kind) for _ in range(n)]


def scrub_text(text: str, mocker: Mocker) -> tuple[str, dict[str, int]]:
    """Replace every identifier found in `text`. Returns the clean text and how many of each kind were replaced."""
    spans: list[tuple[int, int, str]] = []
    for kind, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            if kind != "credit_card" or luhn_ok(m.group()):
                spans.append((m.start(), m.end(), kind))
    nlp = _nlp()
    if nlp is not None:
        spans += [(e.start_char, e.end_char, NER_LABELS[e.label_]) for e in nlp(text).ents
                  if e.label_ in NER_LABELS and not (e.text.isupper() and len(e.text) <= 5)]      # "SSN", "USA" are not names
    out, counts, last = [], {}, 0        # type: ignore[var-annotated]
    for start, end, kind in sorted(spans, key=lambda s: (s[0], -(s[1] - s[0]))):
        if start < last:                 # overlaps a span already replaced (pattern matches win over NER, longer first)
            continue
        out += [text[last:start], mocker.replace(kind, text[start:end])]
        counts[kind] = counts.get(kind, 0) + 1
        last = end
    return "".join([*out, text[last:]]), counts
