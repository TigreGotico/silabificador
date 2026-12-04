"""Build silabificador/data/mente_bases.json from the tugalex word list.

    python scripts/build_mente_bases.py path/to/tugalex/data/regional_dict.csv.gz

The table maps a -mente adverb to the adjective it comes from, with the accent
that the adjective loses in the adverb (AO1990 Base XIII 1: rapidamente, from
rápida; facilmente, from fácil). The stress of the base is the secondary stress
of the adverb.

A stem (the word minus -mente) is a base when a word of the list, or the feminine
of a list word in -o, matches it when acute, circumflex and grave accents are ignored. The tilde and the cedilla
are kept, because the adverb keeps them (cristãmente, from cristã). When two words match,
the accented one wins for stems in -ia, -ica, -ida, -il and -vel (pública, not the verb
publica; sábia, not sabiá) and the plain one wins otherwise.

The feminine forms that the list may lack are built from list words: -o to -a,
-or and -u and -ol to +a, -ão to -ã (são, sã), -ês to -esa. When no base is found, a stem in -a of five letters or more is
its own base (designadamente, from designada): such a participle or adjective has
no accent to recover, and the stress of the stem is the stress of its base. A
hyphenated adverb takes the base of its last member after the same prefix
(mal-educadamente, from mal-educada).

Left out by construction:
* a stem shorter than 4 letters (semente, demente, clemente, veemente), except the
  names in ``KEEP``;
* a word that is a subjunctive form of a -mentar verb of the list: comente (comentar),
  aumente, alimente;
* the names in ``NOT_ADVERBS``, nouns and adjectives that end in -mente.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "silabificador" / "data" / "mente_bases.json"
PLAIN = str.maketrans("áéíóúâêôà", "aeiouaeoa")
ACCENT_PREFERRED = ("ia", "ica", "ida", "il", "vel")
#: somente is só + mente (AO1990 Base XIII 1), a stem too short for the rule. doidamente is from
#: doida, not doída.
KEEP = {"somente": "só", "doidamente": "doida", "boamente": "boa", "vãmente": "vã",
        "sãmente": "sã", "comumente": "comum", "diametralmente": "diametral",
        "vilmente": "vil", "unamente": "una", "piamente": "pia", "ocamente": "oca"}
#: Words in -mente that are not adverbs, although their stem is a word.
NOT_ADVERBS = frozenset(
    "dormente premente deprimente fremente tremente temente intemente retremente inclemente "
    "mormente mente batata-semente".split())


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


def main(path: str) -> None:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        handle.readline()  # source comment
        words = {row["word"] for row in csv.DictReader(handle)}
    by_fold = {}
    for word in words:
        if word.isalpha():
            by_fold.setdefault(fold(word), []).append(word)
    for word in words:  # the feminine of an adjective, which the list may lack
        if word.isalpha() and (fem := feminine(word)) and fem not in words:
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
                accented = [o for o in options if o != fold(o)]
                plain = [o for o in options if o == fold(o)]
                pick = accented if stem.endswith(ACCENT_PREFERRED) else plain
                options = pick or options
            table[word] = options[0]
        elif stem.endswith("a") and len(stem) >= 5:
            table[word] = stem
            fallback.append(word)
        else:
            missing.append(word)
    for word in hyphenated:
        head, _, last = word.rpartition("-")
        stem = last[:-5]
        if last in table:
            table[word] = f"{head}-{table[last]}"
        elif stem.endswith("a") and len(stem) >= 5:
            table[word] = f"{head}-{stem}"
            fallback.append(word)
        else:
            missing.append(word)
    OUT.write_text(json.dumps(dict(sorted(table.items())), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(words)} words, {len(mente)} in -mente in; {len(table)} out, {len(missing)} not in the table")
    print("ambiguous:", ambiguous)
    print("dropped as -mentar verb forms:", len(verbs), verbs[:40])
    print("stem fallback:", len(fallback))
    print("not in the table:", missing)


if __name__ == "__main__":
    main(sys.argv[1])
