"""Technical terms of a lecture: read them from the slides and get them spelled right in the captions.

The slides are parsed in memory and forgotten; only the list of terms stays with the session. Whisper gets the
terms as a hint while decoding. For every model, `TermFixer` then repairs terms that were heard correctly but
written wrong ("pie torch" -> "PyTorch"). It is deliberately careful: a word is only replaced when it sounds the
same as the term, never because it looks similar, since a wrong "correction" would change what the lecturer said.
"""
from __future__ import annotations

import html
import io
import multiprocessing as mp
import re
import zipfile
from collections import Counter

MAX_TERMS = 60
MAX_TERM_CHARS = 40
MAX_PAGES = 400
MAX_UNPACKED = 30_000_000   # bytes of all slides together, unpacked: a tiny zip can hold gigabytes
MAX_PDF_TEXT = 2_000_000    # characters
READ_TIMEOUT_S = 20
READ_MEMORY = 1_500_000_000 # bytes of address space for the reading process (Linux)
_TOKEN = re.compile(r"[^\W_]+(?:[-.+#][^\W_]+)*[+#]*", re.UNICODE)
_LETTERS = re.compile(r"[\W_]+", re.UNICODE)


class UnreadableSlides(Exception):
    """The file cannot be used (message is shown to the lecturer)."""


# ====================================================================== slides -> terms
def _pptx_pages(data: bytes) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        slides = [i for i in z.infolist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", i.filename)]
        pages, left = [], MAX_UNPACKED
        for info in slides[:MAX_PAGES]:
            # other methods unpack everything at once, whatever size we ask for; PowerPoint never uses them
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) or info.file_size > left:
                raise UnreadableSlides("This PowerPoint file cannot be read.")
            with z.open(info) as fh:
                raw = fh.read(left + 1)
            left -= len(raw)
            if left < 0:
                raise UnreadableSlides("This PowerPoint file cannot be read.")
            xml = raw.decode("utf-8", "replace")
            paragraphs = re.split(r"</a:p>", xml)  # one word can be split over several runs, so join runs directly
            pages.append("\n".join(html.unescape("".join(re.findall(r"<a:t>([^<]*)</a:t>", p))) for p in paragraphs))
        return pages


def _pdf_pages(data: bytes) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise UnreadableSlides("PDF support is not installed on this server (pip install pypdf). Use a .pptx file.")
    pages, left = [], MAX_PDF_TEXT
    for page in PdfReader(io.BytesIO(data)).pages[:MAX_PAGES]:
        pages.append((page.extract_text() or "")[:left])
        left -= len(pages[-1])
        if left <= 0:
            break
    return pages


def _read_in_child(pipe) -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (READ_MEMORY, READ_MEMORY))
    except (ImportError, ValueError, OSError):
        pass  # Windows: the time limit has to do
    try:
        pipe.send((True, slide_terms(pipe.recv_bytes())))
    except UnreadableSlides as exc:
        pipe.send((False, str(exc)))


def read_slides(data: bytes, timeout: float = READ_TIMEOUT_S, child=_read_in_child) -> list[str]:
    """slide_terms() in a process of its own that is stopped after `timeout`: a file made to waste time or memory
    must not slow down the captions of everybody on this server. Blocking."""
    ctx = mp.get_context("spawn")
    ours, theirs = ctx.Pipe()
    proc = ctx.Process(target=child, args=(theirs,), name="campuscaption-slides", daemon=True)
    proc.start()
    theirs.close()
    try:
        ours.send_bytes(data)
        if not ours.poll(timeout):
            raise UnreadableSlides("Reading this file takes too long. Try a smaller one.")
        ok, value = ours.recv()
    except (EOFError, OSError) as exc:
        raise UnreadableSlides("This file could not be read.") from exc
    finally:
        proc.kill()
        proc.join(5)
        ours.close()
    if not ok:
        raise UnreadableSlides(value)
    return value


def slide_terms(data: bytes) -> list[str]:
    """The terms of a .pptx or .pdf file worth telling the speech model, most useful first."""
    try:
        if data[:4] == b"PK\x03\x04":
            pages = _pptx_pages(data)
        elif data[:5] == b"%PDF-":
            pages = _pdf_pages(data)
        else:
            raise UnreadableSlides("Please choose a PowerPoint (.pptx) or PDF file.")
    except UnreadableSlides:
        raise
    except Exception as exc:
        raise UnreadableSlides("This file could not be read. Is it password-protected?") from exc
    terms = pick_terms(pages)
    if not terms:
        raise UnreadableSlides("No technical terms found. Slides that are only pictures cannot be read.")
    return terms


def _special(word: str) -> bool:
    """Spelled in a way no speech model guesses: PyTorch, ReLU, GPU, Scikit-learn, GPT-4, C++."""
    return bool(re.search(r"[a-zäöüß][A-ZÄÖÜ]|^[A-ZÄÖÜ]{2,6}s?$|[A-Za-z]-?\d|[+#]$|\w-\w", word))


# Short words that slides like to print in capitals ("WAS IST ...", "THE END"); they are not acronyms.
_HEADLINE_WORDS = set("""was ist wie wo wer der die das und oder ein eine im in am an auf aus bei mit von vor zu zum zur
für nach nicht noch nur ab bis es er sie wir ihr ich so ja nein ziel ende teil frage fragen thema heute danke the and
or of to in on is it at by for from how why what who when we you no yes not end part goal today thanks next""".split())


def pick_terms(pages: list[str]) -> list[str]:
    seen: Counter[str] = Counter()
    on_pages: Counter[str] = Counter()
    for page in pages:
        found = [w for w in _TOKEN.findall(page) if 2 <= len(w) <= MAX_TERM_CHARS and not w[0].isdigit()]
        seen.update(found)
        on_pages.update(set(found))
    score: dict[str, float] = {}
    for w, n in seen.items():
        if len(pages) >= 4 and on_pages[w] > 0.6 * len(pages):
            continue  # on nearly every slide: the footer (university, lecturer, course)
        if w.isupper() and (w.lower() in _HEADLINE_WORDS or w.lower() in seen or w.capitalize() in seen):
            continue
        if _special(w):
            score[w] = 10 + min(n, 5)
        elif len(w) >= 9 and w[0].isupper():
            score[w] = min(n, 5) + min(len(w), 20) / 10  # long nouns: Gradientenabstieg, Backpropagation
    best: dict[str, str] = {}
    for w in sorted(score, key=lambda w: -score[w]):
        best.setdefault(letters(w), w)  # one spelling per term
    return list(best.values())[:MAX_TERMS]


# ====================================================================== captions -> right spelling
def letters(text: str) -> str:
    return _LETTERS.sub("", text).lower()


def sound(text: str) -> str:
    """A rough German/English sound key: "pie torch" and "PyTorch" give the same one."""
    s = letters(text)
    for a, b in (("sch", "S"), ("tch", "C"), ("ch", "C"), ("ph", "f"), ("th", "t"), ("ck", "k"), ("qu", "kw"),
                 ("ie", "i"), ("y", "i"), ("c", "k"), ("v", "w"), ("z", "s"), ("ß", "s"), ("ä", "e")):
        s = s.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", s)


class TermFixer:
    MAX_WORDS = 4     # a term may come out as up to this many words
    MIN_SOUND = 6     # shorter sounds are too easy to confuse with ordinary words

    def __init__(self, terms: list[str]) -> None:
        # Acronyms stay a hint for the model only: "IT" must never turn the word "it" into capitals.
        self._exact = {letters(t): t for t in terms
                       if len(letters(t)) >= 6 or (len(letters(t)) >= 4 and _special(t) and not t.isupper())}
        self._sound = {sound(t): t for t in terms if len(sound(t)) >= self.MIN_SOUND}

    def __call__(self, text: str) -> str:
        if not self._exact or not text:
            return text
        words, out, i = text.split(), [], 0
        while i < len(words):
            for n in range(min(self.MAX_WORDS, len(words) - i), 0, -1):
                chunk = words[i:i + n]
                if any(re.search(r"[.,;:!?]$", w) for w in chunk[:-1]):
                    continue  # never join across punctuation
                head = re.match(r"^\W*", chunk[0]).group()
                tail = re.search(r"[^\w+#]*$", chunk[-1]).group()
                term = self._find(" ".join(chunk), n)
                if term:
                    out.append(head + term + tail)
                    i += n
                    break
            else:
                out.append(words[i])
                i += 1
        return " ".join(out)

    def _find(self, chunk: str, n: int) -> str | None:
        key = letters(chunk)
        term = self._exact.get(key)
        if term:
            # a plain word is already right ("gradient" at a sentence start); only fix split or special spellings
            return term if n > 1 or _special(term) else None
        return self._sound.get(sound(chunk))
