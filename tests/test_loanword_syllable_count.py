"""A loanword has as many syllables as the dataset IPA has vowel nuclei."""
from pathlib import Path

import pytest

from silabificador.syl import syllabify

ROWS = [
    line.split("\t")
    for line in (Path(__file__).parent / "data" / "loanword_syllable_count.tsv").read_text().splitlines()
    if line and not line.startswith("#")
]


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="issue 100: syllabify splits loanword digraphs and vowel pairs wrongly"
)
@pytest.mark.parametrize("word, ipa, count", [(w, i, int(n)) for w, i, n in ROWS], ids=[r[0] for r in ROWS])
def test_the_syllable_count_equals_the_ipa_nucleus_count(word, ipa, count):
    assert len(syllabify(word)) == count
