"""CJK text helpers shared by the chunker, the lexical index and the snippet builder.

Chinese and Japanese text has no spaces between words, which breaks two things
in a retrieval stack built for Latin scripts:

* SQLite's ``unicode61`` tokenizer turns a whole unbroken clause into one
  token, so BM25 cannot match any word inside it;
* a "word" count (``text.split()``) treats a 300-character paragraph as one
  word, so the chunker never splits long CJK text.

Both are solved here without a segmentation dependency:

* :func:`fts_text` puts an invisible separator around every CJK character that
  touches another word character, so ``unicode61`` indexes one token per CJK
  character while keeping ASCII words and numbers intact.
* :func:`strip_highlight` maps FTS5's highlighted copy of the transformed text
  back to the original chunk text, translating marker positions into character
  offsets of the chunk.

The chunker counts words itself (:func:`contextsearch.chunking.count_words`):
one word per Latin word and one per CJK character.
"""

from __future__ import annotations

import re

# U+2063 INVISIBLE SEPARATOR. Neither a letter nor a number, so unicode61 treats
# it as a token separator, and it is not whitespace, so the original text can be
# restored exactly by dropping it again.
FTS_SPACER = "\u2063"

# Hiragana, Katakana, CJK Unified Ideographs (+ Ext A, compatibility) and Hangul syllables.
CJK_CLASS = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
CJK_RUN = re.compile(f"[{CJK_CLASS}]+")
_CJK_CHAR = re.compile(f"[{CJK_CLASS}]")
_WORD_CHAR = re.compile(r"\w", re.UNICODE)


def has_cjk(text: str) -> bool:
    """True when the text contains at least one CJK character."""
    return bool(_CJK_CHAR.search(text))


def is_cjk(ch: str) -> bool:
    return bool(ch) and bool(_CJK_CHAR.match(ch))


def fts_text(text: str) -> str:
    """Text as it is stored in the FTS index: CJK characters separated by :data:`FTS_SPACER`.

    A separator is inserted between two adjacent word characters when at least
    one of them is CJK. That makes every CJK character its own token, while
    Latin words, numbers and punctuation keep the tokenization they always had.
    Text without CJK is returned unchanged.
    """
    if not has_cjk(text):
        return text
    out: list[str] = []
    prev = ""
    prev_word = False
    prev_cjk = False
    for ch in text:
        cur_word = bool(_WORD_CHAR.match(ch))
        cur_cjk = bool(_CJK_CHAR.match(ch))
        if prev and prev_word and cur_word and (prev_cjk or cur_cjk):
            out.append(FTS_SPACER)
        out.append(ch)
        prev, prev_word, prev_cjk = ch, cur_word, cur_cjk
    return "".join(out)


def strip_highlight(marked: str, open_mark: str, close_mark: str) -> tuple[str, list[tuple[int, int]]]:
    """Undo FTS5 ``highlight()`` on indexed text: returns (original text, spans in it).

    ``marked`` is the highlighted copy produced from :func:`fts_text` output.
    Spacers are dropped and the remaining text is the original chunk text;
    highlight spans are returned as ``(start, end)`` character offsets into it.
    Adjacent highlighted tokens (one per CJK character) are merged into one span.
    """
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    opened_at: int | None = None
    for ch in marked:
        if ch == open_mark:
            opened_at = pos
        elif ch == close_mark:
            if opened_at is not None:
                if spans and opened_at <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], pos))
                else:
                    spans.append((opened_at, pos))
                opened_at = None
        elif ch == FTS_SPACER:
            continue
        else:
            chars.append(ch)
            pos += 1
    return "".join(chars), spans
