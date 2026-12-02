"""The orthography2ipa IR with the silabificador fragment splits as syllabify does."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("orthography2ipa.ir.interpreter")
from orthography2ipa.ir import layout  # noqa: E402
from orthography2ipa.ir.compiler import build_ir  # noqa: E402
from orthography2ipa.ir.interpreter import Interpreter  # noqa: E402

from silabificador.syl import syllabify  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import loom_fragment  # noqa: E402

IR = Interpreter(layout.encode(build_ir("pt-PT", fragments=[loom_fragment.fragment()])))

# The hiatus rules STRESSED-IU-UI and UNSTRESSED-IU are in the fragment's `unsupported` list.
# no fragment part expresses them. These are the agreement-gold words they decide, plus three more.
IU_WORDS = """abiulense amiudadamente amiudar aziumar biunívoco ciumeira ciumento diuturnidade
diuturno enciumado enciumar enviuvar esmiudar esmiuçamento esmiuçar iuane iucatã iugoslavo
mediunicamente mediunidade miudamente miudeza miuçalha poliuretano poliuria tiufado vinícius
viuvez""".split()


def test_the_ir_splits_every_sample_word_as_syllabify():
    words = [e["word"] for e in json.loads((ROOT / "tests" / "gold_sample.json").read_text())["entries"]]
    assert [w for w in words if IR.syllables(w) != syllabify(w)] == []


@pytest.mark.parametrize(
    "word",
    [
        pytest.param(
            w,
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError, reason="issue 97: IR fragment lacks the hiatus rules"
            ),
        )
        for w in IU_WORDS + ["decaimento", "intuição", "imbuia"]
    ],
)
def test_the_ir_splits_a_hiatus_word_as_syllabify(word):
    assert IR.syllables(word) == syllabify(word)


def test_an_apostrophe_after_a_hyphen_starts_the_syllable():
    assert IR.syllables("olho-d'água") == syllabify("olho-d'água") == ["o", "lho-", "d'á", "gua"]
