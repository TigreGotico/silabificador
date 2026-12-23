"""Full-dataset scoreboard and error taxonomy.

    python -m benchmark.report [--examples N] [--parquet PATH]
                               [--enwiktionary PATH] [--ptwiktionary PATH] [--cache DIR]

Scores the engine on every scoreable word of every tier -- no sampling, no caps
-- and buckets every failure by cause, so residual errors can be described
instead of patched. A prediction is correct when it is one of the accepted
splits. The Wiktionary dumps are downloaded into ``--cache`` unless their paths
are given.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from typing import Dict, List, Tuple

from silabificador import stressed_index, syllabify

from . import gold as goldlib
from . import stress_gold as stresslib
from . import wiktionary
from .gold import Accepted, GoldSet, Split, accepts, fuse

EDGE_CASES = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tests", "edge_cases.json")

VOWELS = "aeiouáéíóúâêîôûàãẽĩõũäëïöüy"


def _score(entries: Dict[str, Accepted]) -> Tuple[int, int, List[Tuple[str, Split, Split]]]:
    """Correct count and every failure, as ``(word, expected, predicted)``.

    A prediction is correct when it is one of the accepted splits. A failure is
    reported against the first accepted split.
    """
    correct = 0
    failures = []
    for word, accepted in entries.items():
        predicted = tuple(syllabify(word))
        # Compared after fusing across separators: the engine returns syllables,
        # the dictionaries return hyphenation points. See gold.fuse.
        if accepts(accepted, predicted):
            correct += 1
        else:
            failures.append((word, min(accepted), fuse(predicted)))
    return correct, len(entries), failures


def edge_cases() -> Dict[str, Accepted]:
    """The curated edge cases: word -> every split a cited source accepts."""
    with open(EDGE_CASES, encoding="utf-8") as handle:
        entries = json.load(handle)["entries"]
    return {e["word"]: frozenset(fuse(tuple(a["split"].split("."))) for a in e["accepted"])
            for e in entries}


def classify(word: str, expected: Split, predicted: Split) -> str:
    """Bucket a failure by what the engine got wrong."""
    if "".join(predicted) != word:
        # The output does not spell the input. Always a bug, never a
        # convention difference.
        return "corruption (output does not reconstruct the word)"

    if len(predicted) > len(expected):
        return "over-split (predicted hiatus, gold has diphthong)"
    if len(predicted) < len(expected):
        return "under-split (predicted diphthong, gold has hiatus)"

    # Same syllable count: a boundary sits in the wrong place. Locate the first
    # divergent boundary and name the material it falls in.
    boundary = 0
    for exp, pred in zip(expected, predicted):
        if exp != pred:
            break
        boundary += len(exp)
    left = word[max(0, boundary - 2):boundary]
    right = word[boundary:boundary + 2]
    around = left + right
    if any(c not in VOWELS for c in around if c.isalpha()):
        cluster = "".join(c for c in around if c.isalpha() and c not in VOWELS)
        return f"boundary in consonant cluster ({cluster or '?'})"
    return "boundary between vowels"


def taxonomy(failures: List[Tuple[str, Split, Split]]) -> collections.Counter:
    return collections.Counter(classify(w, e, p) for w, e, p in failures)


def _row(name: str, correct: int, total: int) -> str:
    pct = 100.0 * correct / total if total else 0.0
    return f"| {name} | {pct:.2f}% | {correct:,} / {total:,} |"


RESULTS = os.path.join(os.path.dirname(__file__), "results.json")


#: Language tag, support, syllabification, stress. The order follows the docs standard.
LANGUAGES = (
    ("pt-PT", "supported", "yes", "yes"),
    ("pt-BR", "supported", "yes", "yes, not scored"),
    ("es-CO", "not supported", "no", "no"),
    ("fr-FR", "not supported", "no", "no"),
    ("it-IT", "not supported", "no", "no"),
    ("de-DE", "not supported", "no", "no"),
    ("nl-NL", "not supported", "no", "no"),
    ("da-DK", "not supported", "no", "no"),
    ("kab", "not supported", "no", "no"),
    ("hi-IN", "not supported", "no", "no"),
    ("bn-IN", "not supported", "no", "no"),
    ("mwr", "not supported", "no", "no"),
)


def language_table(stress_words: int) -> List[str]:
    """Markdown rows of ``LANGUAGES``; the stress gold column holds its word count."""
    rows = ["| language | support | syllabification | stress | stress gold |",
            "|---|---|---|---|---|"]
    for tag, support, syllables, stress in LANGUAGES:
        gold = f"{stress_words:,} words" if stress == "yes" else "none"
        rows.append(f"| {tag} | {support} | {syllables} | {stress} | {gold} |")
    return rows


def render_markdown(results: dict) -> str:
    """The ``docs/accuracy.md`` page for the scores in ``results``.

    ``results`` holds ``scores`` (``[name, correct, total]`` rows, one of them
    ``agreement (gold)``), and ``stress``, ``self_check`` and ``round_trip``
    as ``[correct, total]``. The page is rendered from these numbers only.
    """
    scores = results["scores"]
    gold_size = next(total for name, _, total in scores if name == "agreement (gold)")
    round_trip = results["round_trip"]
    lines = [
        "# Accuracy",
        "",
        "<!-- agent-hint",
        "covers: the syllabification and stress scores of the engine against its gold sets",
        "source: `benchmark/report.py:render_markdown`, `benchmark/results.json`, `benchmark/gold.py`, `benchmark/stress_gold.py`",
        "generated: yes, by benchmark/report.py; edit the generator, not the page",
        "verify: python -m pytest tests/test_accuracy_page.py",
        "see: `docs/gold.md`, `docs/advanced.md`",
        "-->",
        "",
        "Generated by `python -m benchmark.report --markdown docs/accuracy.md`,",
        "which also writes the numbers to `benchmark/results.json`.",
        "Do not edit this page by hand. The gold and the method are described in",
        "[Gold sets and method](gold.md).",
        "",
        "## Scope",
        "",
        "The engine reads Portuguese only and has no language argument.",
        "The stress gold is the pt-PT Infopédia IPA. The syllabification gold",
        "mixes pt-PT and pt-BR dictionaries and gives no score per lect.",
        "",
        *language_table(results["stress"][1]),
        "",
        "## Syllabification",
        "",
        f"The gold set holds the {gold_size:,} words on which two or more",
        "reference sources (Infopédia, Michaelis, en.wiktionary, pt.wiktionary)",
        "give the same split. A prediction is correct when it is one of the",
        "accepted splits.",
        "The Portal da Língua Portuguesa is generated by rule and is scored as its",
        "own tier, never as gold.",
        "",
        "| set | accepted match | |",
        "|---|---|---|",
        *(_row(name, correct, total) for name, correct, total in scores),
        "",
        f"{round_trip[0]:,} of {round_trip[1]:,} scoreable words reconstruct exactly.",
        "",
        "## Stress",
        "",
        "The stress gold is the IPA of the Infopédia pt-PT rows of the lexicon.",
        "The engine reads no IPA.",
        "",
        "| | | |",
        "|---|---|---|",
        _row("stress accuracy", *results["stress"]),
        _row("gold self-check", *results["self_check"]),
        "",
        "",
        "---",
        "[← Prev](gold.md) · [Home](index.md) · [Next →](stress_export.md)",
        "",
    ]
    return "\n".join(lines)


def write_markdown(path: str, results: dict) -> None:
    """Write ``results`` to ``RESULTS`` and the page to ``path``."""
    with open(RESULTS, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(results))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", help="local parquet instead of the HF download")
    parser.add_argument("--enwiktionary", help="local Kaikki en.wiktionary Portuguese JSONL(.gz)")
    parser.add_argument("--ptwiktionary", help="local pt.wiktionary pages-articles XML(.bz2) dump")
    parser.add_argument("--cache", default=os.path.expanduser("~/.cache/silabificador"),
                        help="where the Wiktionary dumps are downloaded")
    parser.add_argument("--examples", type=int, default=5, help="failures to print per bucket")
    parser.add_argument("--markdown", help="also write the scoreboard to this markdown file")
    args = parser.parse_args()

    enwikt = args.enwiktionary or wiktionary.download(wiktionary.ENWIKT_URL, args.cache)
    ptwikt = args.ptwiktionary or wiktionary.download(wiktionary.PTWIKT_URL, args.cache)
    gold = goldlib.load(args.parquet, enwikt, ptwikt)

    print("PROVENANCE")
    for line in goldlib.summary(gold):
        print("  " + line)

    print("\nSCOREBOARD (prediction is one of the accepted splits; full sets, no sampling)")
    sets = [("edge cases (cited)", edge_cases()), *gold.tiers()]
    kept: Dict[str, List[Tuple[str, Split, Split]]] = {}
    scores: List[Tuple[str, int, int]] = []
    for name, entries in sets:
        correct, total, failures = _score(entries)
        kept[name] = failures
        scores.append((name, correct, total))
        pct = 100.0 * correct / total if total else 0.0
        print(f"  {name:<28} {pct:6.2f}%   {correct:>6}/{total:<6}")

    # The taxonomy is printed for the gold and for the single-source tiers,
    # where most of the unverified mass lives.
    for name in ("edge cases (cited)", "agreement (gold)", "infopedia-only", "michaelis-only",
                 "wiktionary-only"):
        failures = kept[name]
        print(f"\nERROR TAXONOMY -- {name}: {len(failures)} failures")
        by_bucket: Dict[str, List] = collections.defaultdict(list)
        for word, expected, predicted in failures:
            by_bucket[classify(word, expected, predicted)].append((word, expected, predicted))
        for bucket, count in taxonomy(failures).most_common():
            share = 100.0 * count / len(failures) if failures else 0.0
            print(f"  {count:>5}  ({share:4.1f}%)  {bucket}")
            for word, expected, predicted in sorted(by_bucket[bucket])[:args.examples]:
                print(f"           {word:<24} gold={'.'.join(expected):<26} got={'.'.join(predicted)}")

    print("\nSTRESS (gold: the Infopédia IPA of the lexicon, which the engine never reads)")
    stress = stresslib.load(args.parquet)
    agree, checked, _ = stresslib.self_check(stress)
    print(f"  gold                {len(stress):>6} words   "
          f"(Infopédia pt-PT rows only; IPA and spelling verified to align)")
    print(f"  gold self-check     {100.0 * agree / checked:6.2f}%   {agree}/{checked}   "
          f"on simple words, the written accent IS the stress -- and it agrees")

    correct = sum(1 for word, index in stress.items() if stressed_index(word) == index)
    print(f"  stress accuracy     {100.0 * correct / len(stress):6.2f}%   {correct}/{len(stress)}")

    wrong = [(w, i) for w, i in stress.items() if stressed_index(w) != i]
    endings = collections.Counter(w[-2:] for w, _ in wrong)
    print(f"  {len(wrong)} wrong; commonest endings: "
          + ", ".join(f"-{e} ({n})" for e, n in endings.most_common(5)))
    for word, index in sorted(wrong)[:args.examples]:
        syllables = syllabify(word)
        got = stressed_index(word)
        print(f"           {word:<20} gold=[{syllables[index]}]  got=[{syllables[got]}]")

    print("\nROUND-TRIP INVARIANT (every scoreable word)")
    every = set().union(*gold.sources.values())
    broken = [w for w in every if "".join(syllabify(w)) != w]
    print(f"  {len(every) - len(broken)}/{len(every)} words reconstruct exactly; {len(broken)} corrupted")
    for word in sorted(broken)[:args.examples]:
        print(f"    {word:<24} -> {'.'.join(syllabify(word))}")

    if args.markdown:
        write_markdown(args.markdown, {
            "scores": [list(row) for row in scores],
            "stress": [correct, len(stress)],
            "self_check": [agree, checked],
            "round_trip": [len(every) - len(broken), len(every)],
        })


if __name__ == "__main__":
    main()
