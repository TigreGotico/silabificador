"""Morpheme boundaries, which outrank phonotactics -- and which are lexical.

Portuguese does not resyllabify across a morpheme boundary that speakers still
feel. The dictionaries write *sub.li.mi.nar*, not *su.bli.mi.nar*, though ``bl``
is a perfectly good onset; and *dis.tri.bu.i.dor*, not *dis.tri.bui.dor*, though
``ui`` is a perfectly good diphthong. Onset maximization and the diphthong rules
are right about the language and wrong about these words.

The catch, and the reason this module is a lexicon rather than a rule:

    sub.li.mi.nar     but   su.bli.me     (*sublimis* is one morpheme)
    ab.le.gar         but   a.bran.dar    (*brandar*, not *ab* + *randar*)
    dis.tri.bu.i.dor  but   cui.da.do     (*cuidado* has no seam in it)
    a.ju.i.zar        but   flui.do       (*fluido* has no seam in it)

Every pair has the same letters in the same shape and the opposite answer. What
separates them is whether the word is *analysable* -- whether the prefix or stem
is still a live morpheme in it -- and that is a fact about the word's history,
not about its spelling. A string rule cannot see it. Neither can a bigger string
rule. This is the one place where the engine needs to be told.

What belongs here
-----------------
Three properties keep this a lexicon of morphemes rather than a list of answers,
and an entry that lacks any of them does not belong:

* Entries are **morphemes**, not syllabifications. The tables say *sublocar is
  sub + locar*; the ordinary rules then derive ``sub.lo.car`` from that, exactly
  as they derive every other word. Nothing in the tables states a syllable
  boundary. The stem file ``data/stems.csv`` does, inside a stem only, for the
  boundaries that a stem inherits from its base (:data:`LISTED_STEMS`).
* Entries **generalize**. One ``loc`` stem covers *sublocar, sublocação,
  sublocatário, sublocador, sublocatária* -- including the words nobody tested.
  An entry that covers exactly one word is a symptom, not a fix.
* Entries are **falsifiable**. Each is a claim about etymology, checkable in a
  dictionary and removable when wrong.

The tables are built from the *dev* half of the gold and never from the held-out
half, so the benchmark reports whether they generalize to words they were not
built from.

References
----------
* Cunha, C. & Cintra, L. (1984). *Nova Gramática do Português Contemporâneo*,
  "Prefixos" and "Divisão silábica" -- the prefix boundary is respected when the
  prefix is still felt.
* Rio-Torto, G. (2016). *Gramática Derivacional do Português*, on productive vs
  lexicalized prefixation.
"""
from __future__ import annotations

import csv
import re
from importlib import resources
from typing import Dict, Sequence, Set, Tuple

from .graphemes import Grapheme


_LIQUIDS = frozenset("lr")

#: Consonant-final Latinate prefixes, listed with the stems that still contain
#: them as live morphemes. They do *not* block by default -- *abacate*, *adorar*,
#: *sobejar*, *desaparecer* all resyllabify freely, and the prefix is long dead
#: in them. Only the analysable words are listed, by stem, so that one entry
#: covers every derivative: ``loc`` gives sublocar, sublocação, sublocatário,
#: sublocador, none of which needs its own line.
#:
#: Each stem is a Latin root that survives as a morpheme:
#:   leg-   *legare*, to send      (ablegar, ablegado, ablegação, adlegação)
#:   lig-   *ligare*, to bind      (adligante, adligação)
#:   limin- *limen*, threshold     (subliminar, subliminal)
#:   loc-   *locare*, to let       (sublocar, sublocação, sublocatário)
#:   linh-  *linha*, line          (sublinhar, sublinha, sublinhado)
#:   linear                        (sublinear)
#:   lux-   *luxação*, dislocation (subluxação)
#:
#: Every entry has a source that writes the prefix boundary. AO90 Base XX 1
#: names the class -- "vários compostos cujos prefixos terminam em b ou d:
#: ab-legação, ad-ligar, sub-lunar" -- without listing it, so the members come
#: from the dictionaries: en.wiktionary marks *sub.li.nhar* as the prescriptive
#: split, the Portal da Língua Portuguesa gives *sub.li.ne.ar* as an example of
#: the exception, and Infopédia writes *sub.lu.xa.ção*. A stem that no source
#: splits does not belong here: *subloja* and *sublanço* are absent for that
#: reason. *obliquar* is absent too: every source writes *o.bli.quar* and
#: *o.bli.qui.da.de*.
#:
#: The stem is doing real work: ``limin`` and not ``lim``, because *subliminar*
#: is sub + limen while *sublime* is Latin *sublimis*, one morpheme, su.bli.me.
#: The two words are identical for their first six letters.
#:
#: Only a boundary before a **liquid** is recorded. A consonant-final prefix
#: before a liquid would otherwise form a false complex onset (su.bli.mi.nar);
#: before a vowel the dictionaries resyllabify anyway (su.bal.ter.no,
#: de.sa.pa.re.cer), so there is nothing to say.
LATINATE_PREFIX_STEMS = {
    "ab": ("leg", "loc", "rog"),
    "ad": ("leg", "lig"),
    "ob": ("rog",),
    "sub": ("limin", "loc", "lig", "lunar", "lacustre", "lamelar", "lenhoso",
            "licenc", "licenç", "linh", "linear", "lux"),
}
_PREFIXES_LONGEST_FIRST = sorted(LATINATE_PREFIX_STEMS, key=len, reverse=True)

# Not implemented, deliberately: the *productive* prefixes (ciber-, hiper-,
# super-, inter-). Infopédia often keeps them intact -- ci.ber.as.sé.di.o,
# hi.per.es.pe.ci.a.li.zar -- but it does not do so consistently (it also writes
# hi.pe.ra.gu.do, hi.pe.ra.ti.vi.da.de, and a.dre.na.li.na beside ad.re.nal),
# and the Portal da Língua Portuguesa never does it at all: implementing the
# convention moves 177 of its words to wrong. The two authorities disagree, so
# the words are absent from the agreement gold and there is no fact here to
# encode. It is a house style, not a property of Portuguese, and the benchmark
# reports it as such.

#: Verb stems ending in a vowel, before a suffix that opens with ``i``. The
#: ``u``/``a`` belongs to the stem and the ``i`` to the suffix, so the seam
#: between them is a hiatus, however much it looks like a diphthong:
#: dis.tri.bu.i.dor (*distribuir*), des.tru.i.ção (*destruir*), a.ju.i.zar
#: (*juízo*), abs.tra.i.men.to (*abstrair*). Contrast *cuidado*, which has no
#: seam and keeps its diphthong.
#:
#: Before a vowel the seam ``i`` is tonic, and AO90 Base X 1.º accents a tonic
#: ``i`` "quando antecedidas de uma vogal com que não formam ditongo": imbuía,
#: possuía. An unaccented ``i`` before a vowel is no seam, so the noun *imbuia*
#: keeps its diphthong: im.bui.a (Priberam; VOP gives im.bu.i.a for Brazil).
#:
#: Matched anywhere in the word, so a prefixed derivative is covered for free:
#: *redistribuidor* needs no entry of its own.
#:
#: Short stems are excluded on purpose: ``us`` would seize *usina*, and ``flu``
#: would seize *fluido*, whose ``ui`` is a root diphthong with no seam in it. A
#: stem that cannot be pointed at an infinitive does not belong here.
VOWEL_FINAL_STEMS = (
    # -uir verbs (Latin -uere) and everything derived from them.
    "distribu", "contribu", "retribu", "atribu", "destru", "constru", "instru",
    "substitu", "constitu", "restitu", "institu", "prostitu",
    "polu", "dilu", "inclu", "conclu", "exclu", "diminu", "imbu", "possu",
    "continu",
    # -air verbs (Latin -ahere) and their nominalizations.
    "abstra", "distra", "subtra", "retra",
    # juízo, juiz and their family: pre.ju.í.zo, a.ju.i.zar, en.ju.i.zar.
    # Safe as a two-letter stem only because the seam test requires a following
    # ``i``, and no Portuguese word has ``jui`` without it.
    "ju",
)

#: Nouns in -idade from adjectives in -uo and -ue: ár.du.o gives ar.du.i.da.de,
#: in.gé.nu.o gives in.ge.nu.i.da.de, té.nu.e gives te.nu.i.da.de. The ``u`` is a
#: nucleus in the base: Mateus & d'Andrade (1998, p. 20) write that a [+high]
#: segment before a [-high] vowel "is perceived by Portuguese speakers as
#: syllabic, that is, a vowel and not a glide", and such segments "are syllable
#: nuclei at the base level" (p. 21). The suffix replaces the final vowel of the
#: base and keeps its ``u``, so the ``ui`` is two nuclei, as AO90 Base XX 4
#: divides "flu-idez". A ``u`` after ``g`` or ``q`` is part of the onset and
#: never a nucleus (AO90 Base XX 5), so con.ti.gui.da.de is not touched.
_PLAIN_VOWELS = "aeiouãõâêô"

_UO_IDADE = re.compile(r"(?<=[^gq]u)idades?$")

#: Deverbal suffixes that open with ``i`` after the ``u`` of a verb in -uir:
#: a.flu.i.men.to (*afluir*), in.flu.i.dor (*influir*), in.tu.i.ção (*intuir*).
#: AO90 Base VIII 2 b) writes that in derivatives of words with a Latin ``ui``
#: such as *fluido* and *gratuito* "as vogais grafadas *u* e *i* se separem:
#: *fluídico,fluidez* (*u-i*)", and Base XX 4 divides "*flu-idez*" and
#: "*flu-iu*". The suffix is anchored at the end of the word, so a root
#: diphthong such as *cuidado* or *fluido* keeps its ``ui``. After ``g`` or
#: ``q`` the ``u`` is part of the onset: ar.gui.ção.
#:
#: After the ``a`` or ``o`` of a verb in -air or -oer only -mento splits:
#: Priberam prints de·ca·i·men·to and ca·i·men·to, Michaelis de·po·i·men·to,
#: and AO90 Base XIV 1.º lists *depoimento* among words where an unstressed
#: ``i`` follows "uma vogal da sílaba anterior". The same dictionaries print
#: trai·dor and trai·ção, so -dor and -ção keep the diphthong there.
_DEVERBAL_SEAM = re.compile(
    r"(?<=[^gq]u)i(?:mentos?|ç(?:ão|ões)|dor(?:a|es|as)?|delas?"
    r"|diç[oa]s?|douros?|tiv[oa]s?)$|(?<=[^gq][ao])imentos?$")

#: Words that end like a -uir seam but have none: *circuição* comes from
#: *circuito*, not from a verb, and Infopédia writes cir.cui.ção. *puimento*
#: comes from *puir*, yet Infopédia writes pui.men.to beside pu.i.dou.ro, so no
#: rule separates it from its family.
_DIPHTHONG_KEPT = frozenset({"puimento", "circuição"})


def _prefix_boundary(word: str) -> int:
    """Character offset of a prefix boundary, or 0 for none."""
    for prefix in _PREFIXES_LONGEST_FIRST:
        if word.startswith(prefix):
            stem = word[len(prefix):]
            if stem[:1] in _LIQUIDS and stem.startswith(LATINATE_PREFIX_STEMS[prefix]):
                return len(prefix)
            return 0
    return 0


def _seam_boundary(word: str) -> int:
    """Character offset of a stem/suffix seam that forces a hiatus, or 0."""
    suffix = _UO_IDADE.search(word) or (
        word not in _DIPHTHONG_KEPT and _DEVERBAL_SEAM.search(word))
    if suffix:
        return suffix.start()
    for stem in VOWEL_FINAL_STEMS:
        start = word.find(stem)
        if start < 0:
            continue
        end = start + len(stem)
        after = word[end + 1:end + 2]
        if word.startswith("i", end) and after and after not in _PLAIN_VOWELS:
            return end
        if word.startswith("í", end):
            return end
    return 0


def _load_listed_stems() -> Dict[str, Tuple[int, ...]]:
    """Read ``data/stems.csv``: each stem, with the offsets where a syllable begins."""
    listed: Dict[str, Tuple[int, ...]] = {}
    path = resources.files(__package__).joinpath("data", "stems.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pieces = row["split"].split(".")
            listed[row["stem"]] = tuple(sum(len(p) for p in pieces[:k])
                                        for k in range(1, len(pieces)))
    return listed


#: Stems whose syllable boundaries no rule reaches, from ``data/stems.csv``.
#: Each row holds a stem, its split, the base word that explains the split and
#: a source. Every dot in the split is a point where a syllable must begin; the
#: edges of the stem are not boundaries. The stem matches anywhere in a word, so
#: one row reaches every derivative: ``ru.in`` (from *ruína*) gives ar.ru.i.nar,
#: ar.ru.i.na.do and ru.i.no.so. A row whose stem is a whole word, such as
#: ``ad.le.ri.a.no``, also reaches its inflections.
#:
#: Most rows are a hiatus that a derivative inherits from a base with a
#: stressed, accented hiatus. AO90 Base X 1 accents the stressed ``i``/``u`` of
#: the base (ruína, proíbe, raízes, saída), but the derivative moves the stress,
#: the accent goes, and the letters alone read a falling diphthong: *rui.no.so*.
#: Mateus & d'Andrade (1998, p. 27) write that the glides of the falling
#: diphthongs "are lexically marked", so the hiatus is a fact about the stem.
LISTED_STEMS = _load_listed_stems()


def _listed_boundaries(word: str) -> Set[int]:
    """Character offsets where a listed stem starts a syllable."""
    found: Set[int] = set()
    for stem, offsets in LISTED_STEMS.items():
        start = word.find(stem)
        if start >= 0:
            found.update(start + offset for offset in offsets)
    return found


def boundaries(word: str, units: Sequence[Grapheme]) -> Set[int]:
    """Grapheme indices that must begin a syllable, whatever phonotactics says."""
    offsets = {offset for offset in (_prefix_boundary(word), _seam_boundary(word)) if offset}
    offsets |= _listed_boundaries(word)
    if not offsets:
        return set()

    found: Set[int] = set()
    position = 0
    for index, unit in enumerate(units):
        if position in offsets:
            found.add(index)
        position += len(unit)
    return found
