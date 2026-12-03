"""Words that end in a consonant outside r l z x n ps are stressed on the last syllable.

Words that end in t, p, k or d are covered by the cited exception list in
``silabificador/data/loanword_stress.json``. The other endings stay strict xfails.
"""
import json
from pathlib import Path

import pytest

from silabificador.syl import stressed_index, syllabify

# Monosyllables pass: the only syllable carries the stress.
MONOSYLLABLES = {"chip", "stop"}
LISTED_ENDINGS = "tpkd"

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
            ) if w not in MONOSYLLABLES and w[-1] not in LISTED_ENDINGS else (),
        )
        for w, ipa, n in ROWS
    ],
)
def test_stress_follows_the_dataset_ipa_mark(word, ipa, from_end):
    assert stressed_index(word) == len(syllabify(word)) - 1 - from_end


LIST = json.loads((Path(__file__).parents[1] / "silabificador" / "data" / "loanword_stress.json").read_text(encoding="utf-8"))


def test_the_exception_list_has_94_rows_that_each_cite_the_dataset_revision():
    assert len(LIST) == 94
    assert {row["source"] for row in LIST} == {
        "TigreGotico/infopedia-pt-ipa@e8f7acad51983577baa894b589ca564251aa0979 infopedia_pt_ipa.jsonl"
    }
    assert all(row["word"][-1] in LISTED_ENDINGS and "\u02c8" in row["ipa"] for row in LIST)


@pytest.mark.parametrize("word", [row["word"] for row in LIST])
def test_every_listed_word_is_stressed_on_the_last_syllable(word):
    assert stressed_index(word) == len(syllabify(word)) - 1
