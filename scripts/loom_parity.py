"""Compare the orthography2ipa IR with the silabificador fragment against syllabify on the agreement gold.

    python scripts/loom_parity.py [--cache ~/.cache/silabificador]

Needs the gold extras (pandas, pyarrow, huggingface_hub) and the two Wiktionary dumps
that `python -m benchmark.report` downloads into the cache. Prints the count of words
in and the words that differ.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import loom_fragment  # noqa: E402
from benchmark import gold  # noqa: E402
from orthography2ipa.ir import layout  # noqa: E402
from orthography2ipa.ir.compiler import build_ir  # noqa: E402
from orthography2ipa.ir.interpreter import Interpreter  # noqa: E402
from silabificador.syl import syllabify  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=os.path.expanduser("~/.cache/silabificador"))
    args = parser.parse_args()
    cache = Path(args.cache)
    gs = gold.load(enwiktionary=str(cache / "kaikki.org-dictionary-Portuguese.jsonl.gz"),
                   ptwiktionary=str(cache / "ptwiktionary-latest-pages-articles.xml.bz2"))
    ir = Interpreter(layout.encode(build_ir("pt-PT", fragments=[loom_fragment.fragment()])))
    words = sorted(gs.agreement)
    differ = [w for w in words if ir.syllables(w) != syllabify(w)]
    print(f"{len(words)} agreement words in, {len(differ)} differ")
    print(" ".join(differ))


if __name__ == "__main__":
    main()
