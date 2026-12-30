"""Reviewer: check that every number in an answer comes from a tool result.

Language models are good at wording and unreliable at figures. The reviewer
extracts every number from the draft answer and looks for it in the facts the
tools returned. A number with no source is reported, and the answer is sent
back to the writer or replaced by the deterministic draft.

A number written with a plus or minus sign must match the sign in the facts, and
a contract citation must be one the tools returned. The reviewer does not check
that a correct figure is attached to the right label.
"""

from __future__ import annotations

import re

NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")
IGNORE = re.compile(r"\b(?:MAT|RFQ|V|CT)-\d+\b|\b20\d{2}-\d{2}-\d{2}\b|\bclause \d+\b"
                    r"|\bround \d+\b|\btop \d+\b", re.I)
CITATION = re.compile(r"\bCT-\d+(?:,?\s+clause\s+\d+)?|\bclause\s+\d+", re.I)
SMALL_INTEGERS = set(range(0, 13))


def _collect(value, out: set[float]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int | float):
        out.add(float(value))
    elif isinstance(value, str):
        for m in NUMBER.findall(value):
            out.add(float(m.replace(",", "")))
    elif isinstance(value, dict):
        for v in value.values():
            _collect(v, out)
    elif isinstance(value, list | tuple | set):
        for v in value:
            _collect(v, out)


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list | tuple | set):
        return [s for v in value for s in _strings(v)]
    return []


def unsupported_citations(text: str, facts) -> list[str]:
    """Contract citations in the text that no tool returned."""
    def key(citation: str) -> str:
        return " ".join(citation.lower().replace(",", " ").split())

    known = set()
    for s in _strings(facts):
        for c in map(key, CITATION.findall(s)):
            known.add(c)
            if c.startswith("ct-") and " " in c:  # each half may also be quoted alone
                known.update(c.split(" ", 1))
    return [c for c in CITATION.findall(text) if key(c) not in known]


def known_numbers(facts) -> set[float]:
    """Every number in the facts, plus the two conversions the writers use:
    a rate shown as a percentage, and a ratio shown as a percentage difference."""
    base: set[float] = set()
    _collect(facts, base)
    derived = set(base)
    for n in base:
        if 0 <= n <= 2:
            derived.add(n * 100)
            derived.add((n - 1) * 100)
    return derived


def review(text: str, facts) -> dict:
    text = text.replace("\u2212", "-")  # a typographic minus sign
    known = known_numbers(facts)
    unsupported = unsupported_citations(text, facts)
    for token in NUMBER.findall(IGNORE.sub(" ", text)):
        clean = token.replace(",", "").lstrip("+")
        value = float(clean)
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        if decimals == 0 and abs(value) in SMALL_INTEGERS:
            continue
        tolerance = 0.5 * 10 ** -decimals + 1e-9
        signed = token[0] in "+-"  # "fell 8.2%" may state -8.2 without its sign
        if not any(abs(k - value if signed else abs(k) - value) <= tolerance for k in known):
            unsupported.append(token)
    return {"ok": not unsupported, "unsupported_numbers": unsupported}
