"""Build silabificador/data/mente_bases.json from the tugalex word list.

    python scripts/build_mente_bases.py
    python scripts/build_mente_bases.py --check

The word list comes from the tugalex package (``TugaLexicon.get_wordlist``, all regions). The
JSON ``source`` field records the tugalex version. tugalex ships the word list in its wheel, so
there is no data revision to record. The adverbs are under ``bases``.

``--check`` writes nothing and exits 1 when the committed JSON differs from a rebuild
(the ``source`` field is not compared).

The table maps a -mente adverb to the adjective it comes from, with the accent
that the adjective loses in the adverb (AO1990 Base XIII 1: rapidamente, from
rápida; facilmente, from fácil). The stress of the base is the secondary stress
of the adverb.

A stem (the word minus -mente) is a base when a word of the list, or the feminine
of a list word in -o, matches it when acute, circumflex and grave accents are ignored. The tilde and the cedilla
are kept, because the adverb keeps them (cristãmente, from cristã). When two words match,
the accented one wins for stems in -ia, -ica, -ida, -il and -vel (pública, not the verb
publica) and the plain one wins otherwise. The base of an adverb is the feminine
(or the invariable) adjective, so for a stem in -a a candidate with an accented final
vowel is the masculine or another word, never the base: sábia, not sabiá.

The feminine forms that the list may lack are built from list words: -o to -a,
-or and -u and -ol to +a, -ão to -ã (são, sã), -ês to -esa. When no base is found, a stem in -a of five letters or more is
its own base (designadamente, from designada): such a participle or adjective has
no accent to recover, and the stress of the stem is the stress of its base. A
hyphenated adverb takes the base of its last member after the same prefix
(mal-educadamente, from mal-educada).

Left out by construction:
* a stem shorter than 4 letters (semente, demente, clemente, veemente), except the
  names in ``KEEP``;
* a word that is a subjunctive form of a -mentar verb of the list (fundamente, from
  fundamentar; its stem funda is a noun, not an adjective). The list has no part of speech, so
  an adverb that has an adjective base and the form of a -mentar verb is named in ``KEEP``,
  and the adverb reading wins: medicamente (médica), not a form of medicar. The filter
  drops no other word with an adjective base;
* the names in ``NOT_ADVERBS``, nouns and adjectives that end in -mente.

mormente is mor (archaic maior) plus -mente, kept by ``KEEP`` like somente.
"""
import csv
import gzip
import itertools
import json
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "silabificador" / "data" / "mente_bases.json"
PLAIN = str.maketrans("áéíóúâêôà", "aeiouaeoa")
ACCENT_PREFERRED = ("ia", "ica", "ida", "il", "vel")
#: somente is só + mente (AO1990 Base XIII 1), a stem too short for the rule. doidamente is from
#: doida, not doída.
KEEP = {"somente": "só", "mormente": "mor", "medicamente": "médica", "doidamente": "doida", "boamente": "boa", "vãmente": "vã",
        "sãmente": "sã", "comumente": "comum", "diametralmente": "diametral",
        "vilmente": "vil", "unamente": "una", "piamente": "pia", "ocamente": "oca"}
#: Words in -mente that are not adverbs, although their stem is a word.
NOT_ADVERBS = frozenset(
    "dormente premente deprimente fremente tremente temente intemente retremente inclemente "
    "mente batata-semente".split())


def fold(word: str) -> str:
    return word.translate(PLAIN)


def feminine(word: str) -> str:
    if word.endswith("o"):
        return word[:-1] + "a"
    if word.endswith("ão"):
        return word[:-2] + "ã"
    if word.endswith("ês"):
        return word[:-2] + "esa"
    return word + "a" if word.endswith(("or", "u", "ol")) else ""


def pick(stem: str, options: list) -> str:
    """The base among candidates that differ only in acute, circumflex and grave accents."""
    accented = [o for o in options if o != fold(o)]
    plain = [o for o in options if o == fold(o)]
    chosen = accented if stem.endswith(ACCENT_PREFERRED) else plain
    chosen = chosen or options
    if stem.endswith("a"):  # the feminine ends in a plain a: sábia, not sabiá
        chosen = [o for o in chosen if o[-1] == "a"] or chosen
    return chosen[0]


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


def build(words: set) -> tuple:
    by_fold = {}
    for word in words:
        if word.replace("-", "").isalpha():
            by_fold.setdefault(fold(word), []).append(word)
    for word in words:  # the feminine of an adjective, which the list may lack
        if word.replace("-", "").isalpha() and (fem := feminine(word)) and fem not in words:
            by_fold.setdefault(fold(fem), []).append(fem)
    table, ambiguous, verbs, missing, fallback = dict(KEEP), [], [], [], []
    mente = sorted(w for w in words if w.isalpha() and w.endswith("mente"))
    hyphenated = sorted(w for w in words if "-" in w and w.endswith("mente") and w not in NOT_ADVERBS)
    for word in mente:
        stem = word[:-5]
        if word in KEEP:
            continue
        if word in NOT_ADVERBS or len(stem) < 4:
            missing.append(word)
        elif word[:-1] + "ar" in words:
            verbs.append(word)
            missing.append(word)
        elif stem in by_fold or fold(stem) in by_fold:
            options = sorted(by_fold.get(fold(stem), []))
            if len(options) > 1:
                ambiguous.append((word, options))
            table[word] = pick(stem, options)
        elif stem.endswith("a") and len(stem) >= 5:
            table[word] = stem
            fallback.append(word)
        else:
            missing.append(word)
    for word in hyphenated:
        head, _, last = word.rpartition("-")
        stem = last[:-5]
        if fold(word[:-5]) in by_fold:  # the whole stem is a hyphenated word: sub-reptícia
            table[word] = pick(word[:-5], sorted(by_fold[fold(word[:-5])]))
        elif last in table:
            table[word] = f"{head}-{table[last]}"
        elif stem.endswith("a") and len(stem) >= 5:
            table[word] = f"{head}-{stem}"
            fallback.append(word)
        else:
            missing.append(word)
    return dict(sorted(table.items())), ambiguous, verbs, missing, fallback, len(words), len(mente)


def render(table: dict, source: dict) -> str:
    return json.dumps({"source": source, "bases": table}, ensure_ascii=False, indent=1) + "\n"


def main(check: bool) -> int:
    words, source = word_list()
    table, ambiguous, verbs, missing, fallback, n_words, n_mente = build(words)
    if check:
        if json.loads(OUT.read_text(encoding="utf-8"))["bases"] != table:
            print(f"{OUT} differs from a rebuild")
            return 1
        print(f"{OUT.name} matches a rebuild: {len(table)} rows")
        return 0
    OUT.write_text(render(table, source), encoding="utf-8")
    print(f"{n_words} words, {n_mente} in -mente in; {len(table)} out, {len(missing)} not in the table")
    print("ambiguous:", ambiguous)
    print("dropped as -mentar verb forms:", len(verbs), verbs[:40])
    print("stem fallback:", len(fallback))
    print("not in the table:", missing)
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
