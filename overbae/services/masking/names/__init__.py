"""The name gazetteer: Bengali and Hindi surnames and given names, matched by rule.

``surnames.txt`` and ``given.txt`` hold one name per line, its spellings in any script separated
by ``|``. A leading ``*`` marks a name that is also an ordinary word.

A surname is a name, together with the one or two names before it. A given name is one only with
context: a surname, a relation word, an honorific, or a vocative or possessive marker. A surname
that is also a word needs a name before it or such context, and a capital if typed in Latin.
Only the name is returned, never the honorific or the suffix, so the judge keeps the sentence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from overbae.services.masking import lexicon, stoplist
from overbae.services.masking.patterns import WORD, Hit, neutral

DIRECTORY = Path(__file__).parent
_TOKEN = re.compile(f"{WORD}+")

_TITLES = "mr|mrs|ms|dr|shri|smt|sri|শ্রী|শ্রীমতী|ডাঃ|ডা|ডক্টর|श्री|श्रीमती|डॉ|डॉक्टर"
_ADDRESS_TERMS = (
    "babu|da|di|ji|dada|didi|bhai|bhaiya|bhabhi|kaku|kakima|mashi|saheb|sahab|"
    "বাবু|দা|দি|দাদা|দিদি|কাকু|কাকিমা|মাসি|বৌদি|जी|भाई|भाभी|साहब|बाबू"
)
# Vocative and possessive markers that follow a name as their own token ("X er", "X-ke").
_MARKERS = "er|ke|ko|ne|এর|কে|को|ने|का|की|के"


def _words(alternatives: str) -> frozenset[str]:
    return frozenset(lexicon.normalise(w).casefold() for w in alternatives.split("|"))


TITLES = _words(_TITLES)
AFTER = _words(f"{_ADDRESS_TERMS}|{_MARKERS}")
# Endings written onto a name: রিনার, তাপসদা, Tapasda. Longest first.
_INDIC_SUFFIXES = sorted(
    _words("দিকে|দাকে|বাবুর|বাবুকে|বাবু|দের|য়ের|ের|দার|দির|কে|দা|দি|র|जी"), key=len, reverse=True
)
_LATIN_SUFFIXES = ("babu", "ke", "er", "da", "di", "ji")


@dataclass(frozen=True)
class _Name:
    ordinary: bool


@cache
def _read(filename: str) -> dict[str, _Name]:
    found: dict[str, _Name] = {}
    for line in (DIRECTORY / filename).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        ordinary = line.startswith("*")
        for form in line.lstrip("*").split("|"):
            key = lexicon.normalise(form.strip()).casefold()
            if key and not (key.isascii() and len(key) < 3):
                found.setdefault(key, _Name(ordinary))
    return found


def surnames() -> dict[str, _Name]:
    return _read("surnames.txt")


def given() -> dict[str, _Name]:
    return _read("given.txt")


@cache
def _relations() -> frozenset[str]:
    return frozenset(term for term, kind in lexicon.terms().items() if kind == "RELATION")


@dataclass
class _Token:
    start: int
    end: int
    text: str
    key: str
    # Where the name itself ends, short of any suffix written onto it.
    stem_end: int = 0
    surname: _Name | None = None
    given: _Name | None = None
    suffixed: bool = False

    @property
    def capital(self) -> bool:
        return self.text[:1].isupper()

    @property
    def latin(self) -> bool:
        return self.text.isascii()


def _token(match: re.Match) -> _Token:
    text = match.group()
    key = text.casefold()
    token = _Token(match.start(), match.end(), text, key, stem_end=match.end())
    token.surname, token.given = surnames().get(key), given().get(key)
    if token.surname or token.given:
        return token
    suffixes = _LATIN_SUFFIXES if text.isascii() else _INDIC_SUFFIXES
    for suffix in suffixes:
        stem = key.removesuffix(suffix)
        if stem == key or len(stem) < (3 if text.isascii() else 2):
            continue
        surname, first = surnames().get(stem), given().get(stem)
        # "karke" and "joyer" are words: a Latin ordinary word never sheds a suffix.
        if text.isascii():
            surname = surname if surname and not surname.ordinary else None
            first = first if first and not first.ordinary else None
        if surname or first:
            token.surname, token.given, token.suffixed = surname, first, True
            token.stem_end = match.start() + len(stem)
            break
    return token


def _joined(text: str, left: _Token, right: _Token) -> bool:
    """Whether two tokens stand side by side: spaces or a hyphen, or the period of an initial or
    a title. A comma, a newline or the end of a sentence parts them."""
    gap = text[left.end : right.start]
    if gap.strip(" \t") in ("", "-"):
        return True
    return gap.strip(" \t") == "." and (len(left.key) == 1 or left.key in TITLES)


def _may_precede(token: _Token) -> bool:
    """Whether a token before a surname can be part of the name."""
    if token.given:
        return True
    if token.key in TITLES or token.key in AFTER or token.key in _relations():
        return False
    if stoplist.is_stop(token.key) or token.key in lexicon.terms():
        return False
    if token.latin:
        return token.capital
    return any(c.isalpha() for c in token.text)


def _context(text: str, tokens: list[_Token], i: int) -> bool:
    token = tokens[i]
    if token.suffixed:
        return True
    before = tokens[i - 1] if i and _joined(text, tokens[i - 1], token) else None
    after = tokens[i + 1] if i + 1 < len(tokens) and _joined(text, token, tokens[i + 1]) else None
    if before and (before.key in TITLES or before.key in _relations()):
        return True
    return bool(after and (after.key in AFTER or after.key in _relations()))


def _is_surname(text: str, tokens: list[_Token], i: int) -> bool:
    token = tokens[i]
    if not token.surname:
        return False
    named = bool(i and _joined(text, tokens[i - 1], token) and tokens[i - 1].given)
    if stoplist.is_stop(token.key):
        return named
    if not token.surname.ordinary:
        return True
    if token.latin and not token.capital:
        return named
    return named or _context(text, tokens, i)


def detect(text: str) -> list[Hit]:
    """Names in ``text``, which must already be NFKC-normalised."""
    flat = neutral(text)
    tokens = [_token(match) for match in _TOKEN.finditer(flat)]
    spans: list[tuple[int, int]] = []
    for i, token in enumerate(tokens):
        if _is_surname(flat, tokens, i):
            first = i
            for back in (1, 2):
                j = i - back
                if j < 0 or not _joined(flat, tokens[j], tokens[j + 1]):
                    break
                previous = tokens[j]
                # The second word back must itself look like a name.
                known = previous.given or (previous.latin and previous.capital)
                if not _may_precede(previous) or (back == 2 and not known):
                    break
                first = j
            last = i
            # Surname first: "Sharma Rahul".
            if i + 1 < len(tokens) and _joined(flat, token, tokens[i + 1]):
                following = tokens[i + 1]
                if following.given and not following.given.ordinary:
                    last = i + 1
            spans.append((tokens[first].start, tokens[last].stem_end))
        # A stop-list word (amar, "my") is a name only as part of a full name.
        elif token.given and not stoplist.is_stop(token.key) and _context(flat, tokens, i):
            spans.append((token.start, token.stem_end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return [Hit(start, end, "PERSON", source="names") for start, end in merged]
