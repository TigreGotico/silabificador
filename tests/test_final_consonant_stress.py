"""Words that end in a consonant outside r l z x n ps are stressed on the last syllable."""
from pathlib import Path

import pytest

from silabificador.syl import stressed_index, syllabify

# Monosyllables pass: the only syllable carries the stress.
MONOSYLLABLES = {"chip", "stop"}

ROWS = [
    line.split("\t")
    for line in (Path(__file__).parent / "data" / "final_consonant_stress.tsv").read_text().splitlines()
    if line and not line.startswith("#")
]


@pytest.mark.parametrize(
    "word, ipa, from_end",
    [
        pytest.param(
            w, ipa, int(n),
            id=w,
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError, reason="issue 98: final consonant outside r l z x n ps gets penultimate stress"
            ) if w not in MONOSYLLABLES else (),
        )
        for w, ipa, n in ROWS
    ],
)
def test_stress_follows_the_dataset_ipa_mark(word, ipa, from_end):
    assert stressed_index(word) == len(syllabify(word)) - 1 - from_end
