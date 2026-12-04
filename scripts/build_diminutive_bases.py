"""Build silabificador/data/diminutive_bases.json from the tugalex word list.

    python scripts/build_diminutive_bases.py path/to/tugalex/data/regional_dict.csv.gz
    python scripts/build_diminutive_bases.py path/to/tugalex/data/regional_dict.csv.gz --check

``--check`` writes nothing and exits 1 when the committed JSON differs from a rebuild.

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
import json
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


def build(path: str) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        handle.readline()  # source comment
        words = {row["word"] for row in csv.DictReader(handle)}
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


def render(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


def main(path: str, check: bool) -> int:
    data = build(path)
    if check:
        if OUT.read_text(encoding="utf-8") != render(data):
            print(f"{OUT} differs from a rebuild")
            return 1
        print(f"{OUT.name} matches a rebuild")
        return 0
    OUT.write_text(render(data), encoding="utf-8")
    print(f"{len(data['accent'])} accent stems and {len(data['z_final'])} z-final words, "
          f"{len(data['noun_stems'])} noun stems out")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "--check" in sys.argv[2:]))
