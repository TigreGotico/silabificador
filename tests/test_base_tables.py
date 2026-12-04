"""The -mente and z-diminutive base tables: row values and drift from a rebuild.

The drift tests need the tugalex word list, a build-time input only. Set
TUGALEX_REGIONAL_DICT to its path, or install tugalex.
"""
import importlib.util
import os
from pathlib import Path

import pytest

from silabificador import stressed_index, stressed_indices

ROOT = Path(__file__).resolve().parent.parent


def _word_list():
    if path := os.environ.get("TUGALEX_REGIONAL_DICT"):
        return Path(path)
    spec = importlib.util.find_spec("tugalex")
    if spec and spec.submodule_search_locations:
        candidate = Path(next(iter(spec.submodule_search_locations))) / "data" / "regional_dict.csv.gz"
        if candidate.exists():
            return candidate
    return None


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("word, indices", [
    ("sabiamente", (3, 0)),      # sa-bi-a-men-te: sábia, not sabiá
    ("medicamente", (3, 0)),     # me-di-ca-men-te: médica
    ("mormente", (1, 0)),        # mor-men-te: mor
    ("sub-repticiamente", (5, 2)),  # sub-rep-ti-ci-a-men-te: reptícia, stress on ti
])
def test_mente_adverb_has_the_base_stress(word, indices):
    assert stressed_indices(word) == indices


@pytest.mark.parametrize("word, primary", [("documente", 2), ("experimente", 3), ("comente", 1)])
def test_mentar_verb_forms_have_one_stress(word, primary):
    assert stressed_indices(word) == (primary,)
    assert stressed_index(word) == primary


@pytest.mark.parametrize("script", ["build_mente_bases", "build_diminutive_bases"])
def test_committed_table_matches_a_rebuild(script):
    path = _word_list()
    if path is None:
        pytest.skip("tugalex word list not reachable: set TUGALEX_REGIONAL_DICT or install tugalex")
    module = _script(script)
    assert module.main(str(path), check=True) == 0
