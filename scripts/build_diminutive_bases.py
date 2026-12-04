"""Build silabificador/data/diminutive_bases.json from the tugalex word list.

    python scripts/build_diminutive_bases.py
    python scripts/build_diminutive_bases.py --check

The word list comes from the tugalex package (``TugaLexicon.get_wordlist``, all regions). The
JSON ``source`` field records the tugalex version. tugalex ships the word list in its wheel, so
there is no data revision to record.

``--check`` writes nothing and exits 1 when the committed JSON differs from a rebuild
(the ``source`` field is not compared).

``accent`` maps the spelling of a base before -zinho/-zito to the base itself,
for oxytone bases that lose their accent there (AO1990 Base XIII 2: cafezada
(de café), bebezito (de bebé)). A stem that is also a word of the list is left out,
because the plain word is the likelier base (carne, jogo); ``KEEP`` names the
two exceptions. The list has no inflected verb forms and few short words, so
``PAROXYTONE`` names the stems of such words that it lacks. ``z_final`` lists the
words in a vowel plus z (rapaz, nariz, luz), which take -inho without a linking z.
``noun_stems`` lists the words in -a that stem a z-final word (carta of cartaz): only
a word can be the base of the -zinha reading. The -o stems of -oz words are not
listed: velo, fero, algo and atro are words, but velozinho comes from veloz.
"""
import csv
import gzip
import itertools
import json
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "silabificador" / "data" / "diminutive_bases.json"
ACCENTED_FINAL = "áéêóô"
PLAIN = str.maketrans("áéêóô", "aeeoo")
VOWELS = "aeiouáéíóúâêô"
#: Base XIII 2 quotes both: bebezito (de bebé), avozinho (de avô). bebé is not in
#: the list; avô is, and avo is also a word (the fraction).
KEEP = {"bebe": "bebé", "avo": "avô"}
#: Paroxytone words missing from the list: verb forms and short nouns.
PAROXYTONE = frozenset("corre cante sofre disse sale rose mare ana tata gaga toto popo pre pro".split())


REGIONS = "lbx rjx spx lda mpx dli".split()


def word_list() -> tuple:
    """The word forms of every region and the source record.

    TUGALEX_REGIONAL_DICT, the path of a ``word`` column CSV (gzip), overrides tugalex for offline use.
    """
    if path := os.environ.get("TUGALEX_REGIONAL_DICT"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            first = handle.readline()
            rows = csv.DictReader(handle if first.startswith("#") else itertools.chain([first], handle))
            return {row["word"] for row in rows}, {"word_list": path}
    from importlib.metadata import version

    from tugalex import TugaLexicon

    lexicon = TugaLexicon()
    words = {word for region in REGIONS for word in lexicon.get_wordlist(region)}
    return words, {"tugalex": version("tugalex"), "word_list": "TugaLexicon.get_wordlist, regions " + " ".join(REGIONS)}


def build(words: set) -> dict:
    accent = {}
    for word in sorted(words):
        if word.isalpha() and len(word) > 2 and word[-1] in ACCENTED_FINAL:
            stem = word.translate(PLAIN)
            if stem not in words and stem not in PAROXYTONE:
                accent.setdefault(stem, word)
    accent.update(KEEP)
    z_final = sorted(w for w in words if w.isalpha() and w[-1] == "z" and w[-2] in VOWELS)
    noun_stems = sorted({w[:-1] for w in z_final if w[-2] == "a" and w[:-1] in words})
    return {"accent": dict(sorted(accent.items())), "z_final": z_final, "noun_stems": noun_stems}


def render(data: dict, source: dict) -> str:
    return json.dumps({"source": source, **data}, ensure_ascii=False, indent=1) + "\n"


def main(check: bool) -> int:
    words, source = word_list()
    data = build(words)
    if check:
        committed = json.loads(OUT.read_text(encoding="utf-8"))
        if {k: v for k, v in committed.items() if k != "source"} != data:
            print(f"{OUT} differs from a rebuild")
            return 1
        print(f"{OUT.name} matches a rebuild")
        return 0
    OUT.write_text(render(data, source), encoding="utf-8")
    print(f"{len(words)} words in; {len(data['accent'])} accent stems and {len(data['z_final'])} z-final words, "
          f"{len(data['noun_stems'])} noun stems out")
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
