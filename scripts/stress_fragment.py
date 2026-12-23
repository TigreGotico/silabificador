"""Write or check the orthography2ipa stress fragment of silabificador.

The fragment holds the primary-stress data that the IR keys of orthography2ipa
(docs/ir/o2i-ir-v1.md, 3.8.1) can express. docs/stress_export.md maps every
rule to its key and lists the rules that no key can express.

    python scripts/stress_fragment.py             # write fragments/stress.json
    python scripts/stress_fragment.py --check     # fail when the file is stale

The check ignores ``source.version``: a release changes it and no table.
"""
import argparse
import json
import sys
from pathlib import Path

from silabificador import stress
from silabificador.version import VERSION_STR

IR_VERSION = 1
PATH = Path(__file__).resolve().parent.parent / "fragments" / "stress.json"


def _by_length(endings):
    return sorted(endings, key=lambda ending: (-len(ending), ending))


def fragment() -> dict:
    """The stress fragment of the installed silabificador."""
    return {
        "ir_version": IR_VERSION,
        "source": {"package": "silabificador", "version": VERSION_STR, "ir_version": IR_VERSION},
        "stress": {
            "marked": sorted(stress.STRESS_ACCENTS | stress.TILDE),
            "final": _by_length(stress.OXYTONE_ENDINGS),
            "penult": _by_length(stress.PAROXYTONE_ENDINGS),
            "antepenult": [],
            "default": -2,
            "cliticless": sorted(stress.CLITICS),
            "compound_last": 1,
        },
    }


def text(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def stale(committed: dict, fresh: dict) -> bool:
    for data in (committed, fresh):
        data["source"].pop("version")
    return committed != fresh


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare the committed file with a fresh one")
    parser.add_argument("--out", type=Path, default=PATH)
    args = parser.parse_args()
    if args.check:
        if stale(json.loads(args.out.read_text(encoding="utf-8")), fragment()):
            print(f"{args.out} is stale: run python scripts/stress_fragment.py", file=sys.stderr)
            return 1
        print(f"{args.out} is current")
        return 0
    args.out.write_text(text(fragment()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
