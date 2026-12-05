"""Rows of open issues whose expected values a saved source supports.

The expected split of ``reiniciar`` and ``reinício`` comes from the Priberam pages
saved in ``Languages/Portuguese/Orthography and Dictionaries/`` of the Papers
library (``priberam_reiniciar.html``, ``priberam_reinício.html``, ``priberam_reino.html``).
The stress of ``corpus`` is paroxytone, because Marquiafavel 2015 writes "o córpus"
(``Languages/Portuguese/Brazil/marquiafavel2015_transcricao_fonetica_automatica_lemas_dicionarios_pb_unesp.txt``).
"""
import pytest

from silabificador import stressed_index, syllabify


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="#104: re- + i hiatus missed for reiniciar, reinício"
)
@pytest.mark.parametrize(
    "word, expected",
    [("reiniciar", ["re", "i", "ni", "ci", "ar"]), ("reinício", ["re", "i", "ní", "ci", "o"])],
)
def test_re_before_i_is_a_hiatus(word, expected):
    assert syllabify(word) == expected


def test_reino_keeps_rei_in_one_syllable():
    assert syllabify("reino") == ["rei", "no"]


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="#106: Latin -us loans take final stress (corpus)"
)
def test_corpus_is_paroxytone():
    assert stressed_index("corpus") == 0
