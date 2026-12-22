"""Text clean-up after any speech model: course-term fixer and numbers-as-words -> digits.

term_fix: replaces word groups that SOUND like a course term with the term ('Beitorch' -> 'PyTorch'), using the
German sound code Koelner Phonetik plus spelling similarity; never across small words like 'und', never across
sentence ends. On all 6 correct reference texts it changes nothing (day lab, 17 Dec).
to_digits: 'fünfzehn' -> '15' with text2num, keeping the article 'ein/eine/...' as a word.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

_W = re.compile(r"[\wäöüß]+", re.UNICODE)


def _norm(t: str) -> list[str]:
    return _W.findall(unicodedata.normalize("NFC", t.lower()).replace("-", " "))


ARTICLES = {"ein", "eine", "einen", "einem", "einer", "eines"}
FUNCTION = {"und", "oder", "der", "die", "das", "den", "dem", "des", "mit", "von", "zu", "im", "in", "am", "an",
            "auf", "für", "ist", "sind", "wir", "ich", "es", "ein", "eine", "einen", "dann", "noch", "auch", "nicht"}


def to_digits(text: str) -> str:
    try:
        from text_to_num import alpha2digit
    except Exception:
        return text
    words, keep = text.split(), {}
    for i, w in enumerate(words):
        if w.strip(".,;:!?").lower() in ARTICLES:
            keep[i], words[i] = w, f"QQ{i}QQ"
    out = alpha2digit(" ".join(words), "de")
    for i, w in keep.items():
        out = out.replace(f"QQ{i}QQ", w)
    return out


def koelner(word: str) -> str:
    w = "".join(c for c in word.lower().replace("ä", "a").replace("ö", "o").replace("ü", "u").replace("ß", "s")
                if c.isalpha())
    codes = []
    for i, c in enumerate(w):
        prev, nxt = (w[i - 1] if i else ""), (w[i + 1] if i + 1 < len(w) else "")
        if c in "aeijouy":
            d = "0"
        elif c == "h":
            d = ""
        elif c == "b" or (c == "p" and nxt != "h"):
            d = "1"
        elif c in "dt":
            d = "8" if nxt in "csz" else "2"
        elif c in "fvw" or (c == "p" and nxt == "h"):
            d = "3"
        elif c in "gkq":
            d = "4"
        elif c == "c":
            if i == 0:
                d = "4" if nxt in "ahkloqrux" else "8"
            else:
                d = "8" if prev in "sz" or nxt not in "ahkoqux" else "4"
        elif c == "x":
            d = "8" if prev in "ckq" else "48"
        elif c == "l":
            d = "5"
        elif c in "mn":
            d = "6"
        elif c == "r":
            d = "7"
        elif c in "sz":
            d = "8"
        else:
            d = ""
        codes.append(d)
    out = ""
    for d in "".join(codes):
        if not out or d != out[-1]:
            out += d
    return out[:1] + out[1:].replace("0", "") if out else ""


def term_fix(text: str, terms: list[str]) -> str:
    words = text.split()
    cands = []
    for t in terms:
        code = "".join(koelner(x) for x in t.split())
        if len(code) >= 3:
            cands.append((t, len(t.split()), code, "".join(_norm(t))))
    i, out = 0, []
    while i < len(words):
        hit = None
        for t, n, code, key in cands:
            for w in ((n, n + 1) if n == 1 else (n,)):
                seg = words[i:i + w]
                if len(seg) < w:
                    continue
                plain = [x.strip(".,;:!?\"'„“”").lower() for x in seg]
                if any(x in FUNCTION for x in plain) and not any(x in FUNCTION for x in t.lower().split()):
                    continue
                cand = "".join(_norm(" ".join(seg)))
                if not cand or key in cand or any(x[-1:] in ".!?," for x in seg[:-1]):
                    continue
                same_sound = "".join(koelner(x) for x in plain) == code
                close = difflib.SequenceMatcher(None, cand, key).ratio()
                if (same_sound and close >= 0.5) or close >= 0.88:
                    score = close + same_sound
                    if hit is None or score > hit[0]:
                        hit = (score, w, t)
        if hit:
            last = words[i + hit[1] - 1]
            out.append(hit[2] + (last[-1] if last[-1:] in ".,;:!?" else ""))
            i += hit[1]
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)
