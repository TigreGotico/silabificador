# API Reference

<!-- agent-hint
covers: every public name with its signature and return shape
source: `silabificador/__init__.py`, `silabificador/syllable.py`, `silabificador/stress.py`
generated: no
verify: python -I -c 'import re, silabificador as s; n = re.findall(r"^## \x60(\w+)\x60", open("docs/api.md").read(), re.M); assert sorted(n) == sorted(s.__all__)'
see: `docs/quickstart.md`, `docs/advanced.md`
-->

This page lists everything importable from `silabificador`. Signatures and
return shapes match the implementation exactly.

Every function gives the written division of a word. A pt-PT phonetic transcription can have one syllable fewer, where a post-tonic or pretonic *i*, *e* or *u* before a vowel is a glide: `syllabify("rádio")` gives `['rá', 'di', 'o']`, and the transcription can have two syllables. Stress placement counts the written syllables.

## `syllabify`

```python
from silabificador import syllabify

syllabify(word: str) -> List[str]
```

Divides a Portuguese word into syllables.

- **word**: a Portuguese word. The function normalizes case to lowercase and
  strips leading and trailing whitespace.
- **returns**: a list of syllable strings, in order.

```python
from silabificador import syllabify

syllabify("computador")     # ['com', 'pu', 'ta', 'dor']
syllabify("Brasil")         # ['bra', 'sil']
syllabify("português")      # ['por', 'tu', 'guês']
```

`"".join(result)` always reconstructs the lowercased input. A hyphen, space,
or apostrophe stays on the syllable it follows, and is never dropped:

```python
syllabify("guarda-chuva")       # ['guar', 'da-', 'chu', 'va']
syllabify("ab-reagir")          # ['ab-', 're', 'a', 'gir']
syllabify("ajudante de campo")  # ['a', 'ju', 'dan', 'te ', 'de ', 'cam', 'po']
syllabify("pau-d'água")         # ['pau-', "d'á", 'gua']
```

An apostrophe marks an elided vowel (AO90 Base XVIII), not the end of a word.
The consonant before it starts the next syllable, and the stress rules read
`d'água` as one word.

A word with no vowel in it has no syllable to find, and the function returns
it whole:

```python
syllabify("psst")   # ['psst']
syllabify("")       # []
```

## `analyze`

```python
from silabificador import analyze

analyze(word: str) -> List[Syllable]
```

The same split, with each syllable decomposed. Use it when you need the
constituents, for example in a phonemizer, a stress rule, or a rhyme index,
rather than the plain strings.

```python
from silabificador import analyze

for s in analyze("transportar"):
    print(s.onset, s.nucleus, s.coda)
# tr a ns
# p  o r
# t  a r
```

## `stressed_index`

```python
from silabificador import stressed_index

stressed_index(word: str) -> int
```

Returns the index of the syllable that carries the primary stress, or `0` for
an empty word.

The index counts written syllables, as `syllabify` gives them. In `rádio` it is `0`
(`RÁ.di.o`), whatever the phonetic syllable count is.

```python
from silabificador import stressed_index

stressed_index("computador")   # 3   com.pu.ta.DOR
stressed_index("casa")         # 0   CA.sa
stressed_index("sílaba")       # 0   SÍ.la.ba
```

## `stressed_indices`

```python
from silabificador import stressed_indices

stressed_indices(word: str) -> tuple[int, ...]
```

Returns the index of every stressed syllable, the primary first. Every index counts written syllables. An ordinary word has one. A -zinho or -zito diminutive is a prosodic word of its own: the primary stress is on the suffix, and the stressed syllable of the base comes second.

The base is the word without the suffix, with a final *n* read as *m* (*homenzinho* from *homem*), and it takes the usual stress rules. Two cases need a word list from `silabificador/data/diminutive_bases.json`: a base that loses its accent before the *z* (*cafezinho* from *café*, AO1990 Base XIII 2), and a base in *z* (*rapazinho* from *rapaz*, not *rapa* + *zinho*).

The build scripts rebuild `mente_bases.json` and `diminutive_bases.json` from the tugalex word list. Run `python scripts/build_mente_bases.py --check` and `python scripts/build_diminutive_bases.py --check` to compare each committed table with a rebuild, and run the same commands without `--check` to write it.

```python
stressed_indices("casa")        # (0,)         CA.sa
stressed_indices("mãozinha")    # (1, 0)       MÃO.ZI.nha
stressed_indices("animalzinho") # (3, 2)       a.ni.MAL.ZI.nho
stressed_indices("homenzinho")  # (2, 0)       HO.men.ZI.nho
stressed_indices("cafezinho")   # (2, 1)       ca.FE.ZI.nho
stressed_indices("rapazinho")   # (2, 1)       ra.PA.ZI.nho
stressed_indices("cozinha")     # (1,)         co.ZI.nha, not a diminutive
```

## `Syllable`

A frozen dataclass.

| field | meaning |
|---|---|
| `onset` | consonants before the nucleus (`tr`, `qu`, `lh`) |
| `glide_on` | the glide spelled inside a `qu`/`gu` onset, for example the `u` of *qua*dro |
| `nucleus` | the vowel that heads the syllable |

| field | meaning |
|---|---|
| `glide_off` | the offglide of a falling diphthong, for example the `i` of p*ai* |
| `coda` | consonants after the nucleus |
| `separator` | a hyphen, space, or apostrophe held by this syllable |

| field | meaning |
|---|---|
| `surface` | the syllable as written |
| `stressed` | true for the syllable that carries the word's primary stress. Exactly one syllable does |
| `secondary` | true for a syllable that carries a secondary stress (compounds only) |

`str(syllable)` returns `surface`. The class stores this value rather than
recomposing it from the fields, because a separator can sit anywhere inside a
syllable (`d'á`), and reassembling in onset-nucleus-coda order would
reorder the letters.

`glide_on` is reported, not additive: it is already part of `onset`, because
the `u` of `qu` belongs to that digraph. `str(analyze("quadro")[0])` returns
`"qua"`, not `"quua"`.

## `Syllabifier`

```python
from silabificador import Syllabifier

s = Syllabifier()
s.syllabify("computador")   # ['com', 'pu', 'ta', 'dor']
s.analyze("casa")           # [Syllable(onset='c', ...), ...]
s.stressed_index("casa")    # 0
```

A stateless wrapper with the functions as methods. There is nothing to
configure, and it loads no model.

## The layers

The engine has six modules, each with one job. They are importable, and
reading them documents the rules directly.

| module | job |
|---|---|
| `silabificador.phonotactics` | what Portuguese licenses: data only, no logic |
| `silabificador.graphemes` | orthography to grapheme units (layer 1) |
| `silabificador.nucleus` | nucleus and glide resolution (layer 2) |

| module | job |
|---|---|
| `silabificador.morphology` | morpheme boundaries, which outrank the rules |
| `silabificador.parser` | syllable assembly (layer 3) |
| `silabificador.stress` | which syllable bears the stress |

---
[← Quickstart](quickstart.md) · [Home](index.md) · [Advanced →](advanced.md)
