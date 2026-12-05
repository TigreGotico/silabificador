# Stress export

<!-- agent-hint
covers: the map from the stress rules of silabificador to the stress keys of the orthography2ipa IR, and the rules that no key expresses
source: `scripts/stress_fragment.py`, `fragments/stress.json`, `silabificador/stress.py`
generated: no
verify: python scripts/stress_fragment.py --check
see: `docs/api.md`, `tests/test_stress_export.py`
-->

`fragments/stress.json` holds the primary-stress data of silabificador in the
shape of the `stress` object of the orthography2ipa IR (`docs/ir/o2i-ir-v1.md`,
3.8.1). The file has no key that the IR does not define. Its `source` object names
the package, its version and the IR version.

```
python scripts/stress_fragment.py          # write fragments/stress.json
python scripts/stress_fragment.py --check  # exit 1 when the file is stale
```

`--check` regenerates the fragment and compares it with the file. It ignores
`source.version`, which a release changes. The test suite runs the check.

## Written syllables

The IR decision list runs on written syllables, and so does the stress of silabificador. A pt-PT phonetic transcription can have one syllable fewer than the written division, where an *i*, *e* or *u* before a vowel is a glide (*rádio*, *história*, *série*). The glide applies after stress placement, so the index of the fragment counts the written syllables that `syllabify` gives.

## Map

| Rule of silabificador | IR key | Value |
|---|---|---|
| A written acute or circumflex accent names the stressed syllable | `stress.marked` | `á é í ó ú â ê ô î û` |
| A tilde carries the stress when no accent does | `stress.marked` | `ã õ` |
| Endings `r l z x n ps i is u us im ins um uns om ons y w` give the last syllable | `stress.final` | those endings, longest first |
| Inflections `as es os am em ens` give the penultimate syllable | `stress.penult` | those endings, longest first |
| No written accent gives a stress before the penultimate syllable | `stress.antepenult` | empty list |
| Any other ending is paroxytone | `stress.default` | `-2` |
| The monosyllables and the other function words of `CLITICS` carry no stress | `stress.cliticless` | the sorted `CLITICS` set |
| The last element of a hyphenated compound carries the primary stress | `stress.compound_last` | `1` |

The tilde and the accent share one key. The IR returns the first syllable that
holds a marked character, and silabificador returns the last accent, then the
last tilde. A word with an accent after a tilde is the only case that differs, and
the stress gold holds none.

## Keys with no rule in silabificador

The fragment omits these keys, and the IR reads an absent key as empty.

| IR key | Reason |
|---|---|
| `stress.mark_diphthongs` | Silabificador divides the written word and reads no IPA. Its hiatus tables are in the syllable fragment. |
| `stress.tonic_after_diphthong` | It moves a glide in the IPA of a stressed syllable. Silabificador has no IPA. |
| `stress.prefixes` | Silabificador has no list of unstressed prefixes. |
| `stress.secondary_mark` | The mark is a character of the IPA output. |
| `stress.alternating` | Silabificador has no alternating secondary stress. |

## Rules that no key expresses

Each row names the key that the IR needs.

| Rule | Why no key holds it | Key needed |
|---|---|---|
| A -zinho or -zito diminutive has its primary stress on the *zi*, whatever accent the base has (*mãozinha*, *pézinho*) | `marked` is tested first and returns the accent of the base. `penult` matches endings only and cannot exclude *cozinha* or *vizinho*. | An ordered list of rules, each with a pattern, an exclusion list and an index, tested before `marked` |
| Both stresses of a z-diminutive (`stressed_indices`, the base stress second) | The IR has one primary index per word, and `secondary_stress_positions` has only the alternating rule. | A key for a secondary index of a pattern rule |
| The base of a z-diminutive from `diminutive_bases.json` (*cafezinho* from *café*) | It is data for the secondary stress above. | The same key, with a word table |
| Consonant-final loanwords from `loanword_stress.json` (*internet*, *covid*) | `final` matches an ending, and a whole word as an ending also matches every longer word that ends with it. | A whole-word table of stress indices, tested before the ending lists |
| An enclitic pronoun after a hyphen keeps the primary on its host (*dá-lo*, *deu-te*) | `compound_last` puts the primary on the last element, and the pronoun is cliticless. | A value of `compound_last` that skips a cliticless last element after a hyphen |
| A cliticless word is an element of a compound, not a word (*chapéu de chuva*) | `cliticless` tests a whole word. | Accepted as it is: the IR reads the elements as separate words |
| The pre-1990 grave accent marks a secondary stress (*sòmente*) | The IR has no source for a secondary stress except `alternating`. | A key for a set of secondary marked characters |
| A secondary stress on each earlier element of a compound | The IR demotes earlier elements by `compound_last`, and it computes each element alone. | None: the IR gives the same result |
| An unstressed monosyllable element carries no secondary stress | The IR reads the element as cliticless. | None |
| *sob* is unstressed in the IR spec and stressed in silabificador | `cliticless` is one list per spec, and silabificador leaves *sob* out so that *sob-roda* keeps its prefix stress. | None: the spec decides |

## Planned keys for the base tables

Two tables give the base of a derived word, and the base stress is the secondary stress of the word.
The fragment does not emit these keys, because the IR defines no key for them.
The names below are planned, not emitted.

| Table | Planned key | Value | Status |
|---|---|---|---|
| `mente_bases.json`, `diminutive_bases.json` | `stress.noncohering.suffixes` | `mente`, `zinho`, `zinha`, `zito`, `zita` and their plurals: each suffix is a prosodic word with its own primary stress | planned, not emitted |
| both tables | `stress.noncohering.exceptions` | words that carry the suffix letters without the suffix (*cozinha*, *vizinho*, *semente*, *demente*) | planned, not emitted |
| both tables | `stress.noncohering.bases` | derived word to base word and suffix (*rapidamente* to *rápida* and `mente`, *cafezinho* to *café* and `zinho`) | planned, not emitted |

## Parity test

`tests/stress_reader.py` is a reader of the fragment. It applies only the eight keys of the map, with the semantics of the IR document, on written syllables. `tests/test_stress_export.py` compares its primary index with `stressed_index` on the 500 words of the syllable gold sample, the final-consonant stress rows, and a list of words for each class. The classes with a strict xfail are:

| Class | Cause |
|---|---|
| Listed final-consonant loanword | whole-word table |
| z-diminutive with an accented base | ordered rule |
| Enclitic pronoun host | `compound_last` exception |
| Listed unstressed word, such as *uma* or *pelas* | `cliticless` gives no stress where `stressed_index` gives an index |

---
[← Accuracy](accuracy.md) · [Home](index.md)
