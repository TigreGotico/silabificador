"""A reader of the stress fragment, with the semantics of docs/ir/o2i-ir-v1.md, 3.8.1.

It reads the keys marked, final, penult, antepenult, default, cliticless and
compound_last, and nothing else.
"""
import json
import unicodedata
from pathlib import Path

from silabificador import syllabify

FRAGMENT = json.loads((Path(__file__).resolve().parent.parent / "fragments" / "stress.json").read_text("utf-8"))["stress"]
NO_STRESS = None


def _decide(word, syllables, stress):
    n = len(syllables)
    if n <= 1:
        return 0
    marked = set(stress["marked"])
    for index, syllable in enumerate(syllables):
        if marked.intersection(syllable):
            return index
    lowered = word.lower()
    if any(lowered.endswith(e) for e in stress["final"]):
        return n - 1
    if any(lowered.endswith(e) for e in stress["penult"]):
        return n - 2
    if any(lowered.endswith(e) for e in stress["antepenult"]):
        return max(0, n - 3)
    position = stress["default"]
    return min(position - 1, n - 1) if position >= 1 else max(0, n + position)


def _elements(word):
    parts, current = [], ""
    for char in word:
        if char in "- ":
            parts.append(current)
            current = ""
        elif char not in "'’":
            current += char
    return [part for part in parts + [current] if part]


def primary_index(word, stress=FRAGMENT):
    """The index of the primary stressed written syllable, or None for a cliticless word."""
    elements = _elements(word) if stress["compound_last"] else [word]
    last = elements[-1]
    if unicodedata.normalize("NFC", last.casefold()) in set(stress["cliticless"]):
        return NO_STRESS
    before = sum(len(syllabify(element)) for element in elements[:-1])
    return before + _decide(last, syllabify(last), stress)
