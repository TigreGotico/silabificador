import json
import re
from pathlib import Path

from tests.test_accuracy_page import PAGE

from silabificador import stressed_index

from benchmark import stress_gold
from benchmark.report import LANGUAGES, RESULTS

ROOT = Path(__file__).resolve().parent.parent
TSV = ROOT / "tests" / "data" / "final_consonant_stress.tsv"
TAGS = ["pt-PT", "pt-BR", "es-CO", "fr-FR", "it-IT", "de-DE", "nl-NL", "da-DK",
        "kab", "hi-IN", "bn-IN", "mwr"]


def _page_rows():
    rows = re.findall(r"^\| ([\w-]+) \| ([^|]+) \| (yes|no) \| (yes|no|yes, not scored) \| ([^|]+) \|$",
                      PAGE.read_text(encoding="utf-8"), re.M)
    return {tag: (support, syl, stress, gold) for tag, support, syl, stress, gold in rows}


def test_page_has_the_twelve_rows_in_order():
    assert list(_page_rows()) == TAGS
    assert [row[0] for row in LANGUAGES] == TAGS


def test_a_stress_row_exists_exactly_where_stress_gold_is_shipped():
    with open(RESULTS, encoding="utf-8") as fh:
        words = json.load(fh)["stress"][1]
    assert words > 0
    # The shipped stress gold is Infopedia pt-PT IPA; stress_gold.REGION is its only lect.
    assert stress_gold.REGION == "pt-PT"
    assert "infopedia-pt-ipa" in TSV.read_text(encoding="utf-8").splitlines()[0]
    page = _page_rows()
    with_gold = [tag for tag, row in page.items() if row[2] == "yes"]
    assert with_gold == [stress_gold.REGION]
    assert page["pt-PT"][3] == f"{words:,} words"
    assert all(row[3] == "none" for tag, row in page.items() if tag != "pt-PT")


def test_only_portuguese_rows_are_supported():
    page = _page_rows()
    assert [t for t, row in page.items() if row[1] == "yes"] == ["pt-PT", "pt-BR"]
    assert {row[0] for t, row in page.items() if t in ("pt-PT", "pt-BR")} == {"supported"}
    assert page["pt-BR"][2] == "yes, not scored"
    assert {row[0] for t, row in page.items() if t not in ("pt-PT", "pt-BR")} == {"not supported"}


def test_stress_of_pt_br_words_is_correct():
    expected = {"econômico": 2, "fenômeno": 1, "ônibus": 0, "bebê": 1, "tênis": 0, "sinônimo": 1}
    assert {w: stressed_index(w) for w in expected} == expected
