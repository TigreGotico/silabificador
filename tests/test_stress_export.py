"""The stress fragment gives the primary stress that stressed_index gives.

The reader in stress_reader.py applies only the fragment keys, on written
syllables. Each class of words that the keys cannot express is a strict xfail,
and docs/stress_export.md names the key that it needs.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from silabificador import stressed_index, syllabify

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from stress_reader import FRAGMENT, primary_index  # noqa: E402
DATA = ROOT / "silabificador" / "data" / "loanword_stress.json"

SAMPLE = [e["word"] for e in json.loads((ROOT / "tests" / "gold_sample.json").read_text("utf-8"))["entries"]]
FINAL_CONSONANT = [
    line.split("\t")[0]
    for line in (ROOT / "tests" / "data" / "final_consonant_stress.tsv").read_text("utf-8").splitlines()
    if line and not line.startswith("#")
]
LOANWORDS = [row["word"] for row in json.loads(DATA.read_text("utf-8")) if len(syllabify(row["word"])) > 1]

# Words of the classes that the keys express, from the stress rules of the grammar.
EXPRESSED = """sílaba português avô público sábia sabia sabiá irmã coração órfão comer rapaz papel jabuti bambu
jardim batom comuns jovens falam homem casa mesa bambolê sofá guarda-chuva cafè-concerto chapéu-de-chuva
pau-d'alho Uruguay Paraguay cafezinho homenzinho animalzinho rapazinho pezinho cozinha vizinho""".split()

# class -> words that the keys cannot express
Z_DIMINUTIVE = "mãozinha pãozinho pézinho irmãzinha mãezinha".split()
ENCLITIC = "dá-lo deu-te vendeu-se amá-lo partir-lhe".split()
CLITIC_WORDS = "uma pelas pelos frei".split()

CLASSES = {
    "listed final-consonant loanword": LOANWORDS + [w for w in FINAL_CONSONANT if w[-1] in "tpkd" and len(syllabify(w)) > 1],
    "z-diminutive": Z_DIMINUTIVE,
    "enclitic pronoun host": ENCLITIC,
    "listed unstressed word": CLITIC_WORDS,
}
REASON = {
    "listed final-consonant loanword": "#127: no key matches a whole word before the ending test",
    "z-diminutive": "#128: an accent on the base wins as marked, and no key puts the primary on the suffix first",
    "enclitic pronoun host": "#129: compound_last has no enclitic exception",
    "listed unstressed word": "#130: cliticless gives no stress, stressed_index gives the only syllable",
}
EXCLUDED = {w: cls for cls, words in CLASSES.items() for w in words}

CORPUS = sorted(set(SAMPLE) | set(FINAL_CONSONANT) | set(EXPRESSED) | set(EXCLUDED))


def _param(word):
    cls = EXCLUDED.get(word)
    marks = pytest.mark.xfail(strict=True, raises=AssertionError, reason=REASON[cls]) if cls else ()
    return pytest.param(word, id=word, marks=marks)


@pytest.mark.parametrize("word", [_param(w) for w in CORPUS])
def test_the_fragment_places_the_primary_stress_as_stressed_index(word):
    assert primary_index(word) == stressed_index(word)


def test_the_fragment_keys_are_the_keys_of_the_o2i_stress_object():
    allowed = {"marked", "final", "penult", "antepenult", "default", "cliticless", "compound_last",
               "mark_diphthongs", "tonic_after_diphthong", "prefixes", "secondary_mark", "alternating"}
    assert set(FRAGMENT) <= allowed


def test_the_committed_fragment_is_current():
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "stress_fragment.py"), "--check"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
