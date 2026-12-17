"""Text -> phonemes -> articulatory targets.

Two layers:

* **lexicon** — CMUdict, vendored (gzipped) so the renderer needs no network and no dependency.
* **targets** — ARPAbet phonemes mapped onto formant triples drawn from the genome's
  ``vowel_grid``. The grid is the *only* place vowel identity is expressed, so retuning a vowel
  means editing the genome, not this file.

Anything not in CMUdict falls through to a letter-to-sound rule set. Rule output is tagged so the
caller can count it — an OOV rate that silently reads as zero is how a lexicon gap becomes a
phantom pronunciation.
"""

from __future__ import annotations

import gzip
import pathlib
import re
from dataclasses import dataclass

_LEXICON = pathlib.Path(__file__).resolve().parent.parent / "lexicon" / "cmudict.dict.gz"

VOWELS = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
}
STOPS = {"P", "B", "T", "D", "K", "G"}
FRICATIVES = {"F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"}
AFFRICATES = {"CH", "JH"}
NASALS = {"M", "N", "NG"}
LIQUIDS = {"L", "R"}
GLIDES = {"W", "Y"}

# ARPAbet -> genome vowel_grid key. Diphthongs are (start, end) pairs.
_ARP_VOWEL = {
    "IY": "i", "IH": "ɪ", "EY": "e", "EH": "ɛ", "AE": "æ", "AA": "ɑ",
    "AH": "ʌ", "AO": "ɔ", "OW": "o", "UH": "ʊ", "UW": "u",
}
_ARP_DIPHTHONG = {
    "AY": ("ɑ", "i"), "OY": ("ɔ", "i"), "AW": ("ɑ", "ʊ"),
}
_ER_TARGET = (490.0, 1350.0, 1690.0)  # rhotic: low F3 is the whole cue

# Consonant formant loci: (F1, F2, F3). Where a consonant is mainly a *transition* into the next
# vowel, these are the loci the transition aims at, not steady-state values.
_CONSONANT_TARGETS: dict[str, tuple[float, float, float]] = {
    "M": (250.0, 1100.0, 2300.0),
    "N": (250.0, 1700.0, 2600.0),
    "NG": (250.0, 2300.0, 2750.0),
    "L": (360.0, 1300.0, 2700.0),
    "R": (310.0, 1060.0, 1380.0),
    "W": (300.0, 610.0, 2200.0),
    "Y": (300.0, 2200.0, 3000.0),
}

# Fricative noise bands, and where the noise is shaped before the parallel branch.
_FRICATIVE_BAND: dict[str, tuple[float, float]] = {
    "S": (4500.0, 8000.0),
    "Z": (4500.0, 8000.0),
    "SH": (2200.0, 4200.0),
    "ZH": (2200.0, 4200.0),
    "F": (1200.0, 7000.0),
    "V": (1200.0, 7000.0),
    "TH": (1400.0, 6500.0),
    "DH": (1400.0, 6500.0),
    "HH": (500.0, 3000.0),
}

# Base durations in ms. Prosody scales these; they are not the final timings.
_DURATION_MS: dict[str, float] = {
    "stop_closure": 45.0,
    "stop_burst": 9.0,
    "fricative": 88.0,
    "affricate_closure": 40.0,
    "nasal": 62.0,
    "liquid": 58.0,
    "glide": 52.0,
    "vowel_stressed": 132.0,
    "vowel_unstressed": 74.0,
    "vowel_reduced": 56.0,
    "silence": 0.0,
}

_ABBREV = {
    "dr.": "doctor", "mr.": "mister", "mrs.": "missus", "ms.": "miz", "st.": "saint",
    "vs.": "versus", "etc.": "et cetera", "e.g.": "for example", "i.e.": "that is",
    "you're": "you are", "don't": "do not", "can't": "cannot", "won't": "will not",
    "i'm": "i am", "it's": "it is", "that's": "that is", "we're": "we are",
    "i'll": "i will", "i've": "i have", "let's": "let us", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "doesn't": "does not",
}

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


# --------------------------------------------------------------------------- lexicon


def _load_lexicon() -> dict[str, list[list[str]]]:
    lex: dict[str, list[list[str]]] = {}
    if not _LEXICON.exists():
        return lex
    with gzip.open(_LEXICON, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(";;;"):
                continue
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            word = parts[0].lower()
            if word.endswith(")"):  # cmudict alternate pronunciations: word(2)
                continue
            lex.setdefault(word, []).append(parts[1:])
    return lex


_LEX: dict[str, list[list[str]]] | None = None


def lexicon() -> dict[str, list[list[str]]]:
    global _LEX
    if _LEX is None:
        _LEX = _load_lexicon()
    return _LEX


def _int_to_words(n: int) -> list[str]:
    if n < 0:
        return ["minus", *_int_to_words(-n)]
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        t, r = divmod(n, 10)
        return [_TENS[t], *([_ONES[r]] if r else [])]
    if n < 1000:
        h, r = divmod(n, 100)
        return [_ONES[h], "hundred", *_int_to_words(r)] if r else [_ONES[h], "hundred"]
    for div, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")):
        if n >= div:
            q, r = divmod(n, div)
            return [*_int_to_words(q), name, *_int_to_words(r)] if r else [*_int_to_words(q), name]
    return [str(n)]


def normalize_text(text: str) -> list[str]:
    """Lowercase, expand abbreviations and contractions, spell out integers, drop punctuation."""
    t = text.lower()
    for k, v in _ABBREV.items():
        t = t.replace(k, v)
    t = re.sub(r"(\d[\d,]*)", lambda m: " ".join(_int_to_words(int(m.group(1).replace(",", "")))), t)
    t = re.sub(r"[^a-z\s']", " ", t)
    t = t.replace("'", "")
    return t.split()


# --------------------------------------------------------------------------- phonemes


@dataclass(frozen=True)
class Phoneme:
    """One phone with its articulatory targets and base duration."""

    symbol: str
    kind: str                       # vowel | stop | fricative | affricate | nasal | liquid | glide
    targets: tuple[tuple[float, float, float], ...]   # one per segment; 2 for a diphthong
    duration_ms: float
    stressed: bool = False
    from_lexicon: bool = True

    @property
    def voiced(self) -> bool:
        return self.kind in {"vowel", "nasal", "liquid", "glide"} or self.symbol in {"B", "D", "G",
                                                                                    "V", "DH",
                                                                                    "Z", "ZH", "JH"}


def _vowel_targets(sym: str, stressed: bool, grid: dict) -> tuple[tuple[float, float, float], ...]:
    def g(key: str) -> tuple[float, float, float]:
        f1, f2, f3 = grid[key]
        return (float(f1), float(f2), float(f3))

    if sym == "ER":
        return (_ER_TARGET,)
    if sym in _ARP_DIPHTHONG:
        a, b = _ARP_DIPHTHONG[sym]
        return (g(a), g(b))
    if sym == "AH":
        return (g("ʌ" if stressed else "ə"),)
    key = _ARP_VOWEL.get(sym, "ə")
    return (g(key),)


def _duration_for(sym: str, kind: str, stressed: bool, reduced: bool) -> float:
    if kind == "vowel":
        if reduced:
            return _DURATION_MS["vowel_reduced"]
        return _DURATION_MS["vowel_stressed"] if stressed else _DURATION_MS["vowel_unstressed"]
    if kind == "stop":
        return _DURATION_MS["stop_closure"] + _DURATION_MS["stop_burst"]
    if kind == "affricate":
        return _DURATION_MS["affricate_closure"] + _DURATION_MS["fricative"]
    if kind == "fricative":
        return _DURATION_MS["fricative"]
    if kind == "nasal":
        return _DURATION_MS["nasal"]
    if kind == "liquid":
        return _DURATION_MS["liquid"]
    if kind == "glide":
        return _DURATION_MS["glide"]
    return 60.0


def _classify(base: str) -> str:
    b = base.rstrip("012")
    if b in VOWELS:
        return "vowel"
    if b in STOPS:
        return "stop"
    if b in FRICATIVES:
        return "fricative"
    if b in AFFRICATES:
        return "affricate"
    if b in NASALS:
        return "nasal"
    if b in LIQUIDS:
        return "liquid"
    if b in GLIDES:
        return "glide"
    return "other"


_LTS_VOWEL = {"a": "AE", "e": "EH", "i": "IH", "o": "AA", "u": "AH", "y": "IH"}


def _letter_to_sound(word: str) -> list[str]:
    """Crude fallback. Tagged by the caller so OOV rate is visible, never silent."""
    out: list[str] = []
    for i, ch in enumerate(word):
        if ch in _LTS_VOWEL:
            out.append(_LTS_VOWEL[ch] + ("1" if i == 0 else "0"))
        elif ch in "bcdfghjklmnpqrstvwxz":
            out.append(ch.upper())
    return out or ["AH0"]


def phonemize(
    text: str,
    grid: dict,
    prefer_lexicon: bool = True,
) -> tuple[list[Phoneme], dict]:
    """Text -> a phoneme sequence plus a provenance dict.

    ``provenance`` reports ``oov`` (words absent from the lexicon) and ``total_words``. Assert on
    it in tests: a lexicon gap that reports nothing is a silent mispronunciation.
    """
    words = normalize_text(text)
    lex = lexicon() if prefer_lexicon else {}
    phones: list[Phoneme] = []
    oov: list[str] = []

    for word in words:
        entries = lex.get(word)
        from_lex = bool(entries)
        raw = entries[0] if entries else _letter_to_sound(word)
        if not from_lex:
            oov.append(word)
        for tok in raw:
            base = tok.rstrip("012")
            stress = tok[-1] if tok and tok[-1].isdigit() else ""
            kind = _classify(base)
            stressed = stress in ("1", "2")
            reduced = stress == "0" and base == "AH"
            if kind == "vowel":
                targets = _vowel_targets(base, stressed, grid)
            elif kind in _CONSONANT_TARGETS:
                targets = (_CONSONANT_TARGETS[base],)
            else:
                targets = ()  # stops/fricatives get their shape from the noise/burst stage
            phones.append(
                Phoneme(
                    symbol=tok,
                    kind=kind,
                    targets=targets,
                    duration_ms=_duration_for(base, kind, stressed, reduced),
                    stressed=stressed,
                    from_lexicon=from_lex,
                )
            )

    provenance = {"total_words": len(words), "oov": oov, "oov_rate": (len(oov) / len(words)) if words else 0.0}
    return phones, provenance


def fricative_band(sym: str) -> tuple[float, float]:
    return _FRICATIVE_BAND.get(sym.rstrip("012"), (2000.0, 6000.0))
