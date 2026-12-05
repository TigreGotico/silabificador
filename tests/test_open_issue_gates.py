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


# pt-PT IPA of the Infopédia-linked rows of TigreGotico/portuguese-unified-pronunciation-lexicon
# (train.parquet, revision 23898e1437dc77e84681bb7ce5580a9b3e2d04ba): corpus ˈkɔrpuʃ,
# campus ˈkãpuʃ, opus ˈɔpuʃ, locus ˈlɔkuʃ, status ˈstatuʃ. The stress is on the first syllable.
@pytest.mark.parametrize(
    "word, index",
    [("corpus", 0), ("campus", 0), ("opus", 0), ("locus", 0), ("status", 0)],
)
def test_latin_us_loans_are_penultimate(word, index):
    assert stressed_index(word) == index


# Controls: the pt-PT IPA of the same lexicon gives final stress for autobus (awtɔˈbuʃ)
# and airbus (ɛrˈbaz); the written accent fixes the stress of vírus (ˈviruʃ), bónus (ˈbɔnuʃ),
# lápis (ˈlapiʃ) and oásis (ɔˈaziʃ, the second of two readings); grátis has ˈɡratiʃ.
@pytest.mark.parametrize(
    "word, index",
    [
        ("autobus", 2),
        ("airbus", 2),
        ("vírus", 0),
        ("bónus", 0),
        ("lápis", 0),
        ("grátis", 0),
        ("oásis", 1),
    ],
)
def test_other_us_and_is_words_keep_their_stress(word, index):
    assert stressed_index(word) == index
