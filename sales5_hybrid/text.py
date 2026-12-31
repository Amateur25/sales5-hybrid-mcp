"""Bounded bilingual tokenization shared by offline indexing and retrieval."""

import re
import unicodedata

_PARTS = re.compile(r"[\u3400-\u9fff\U00020000-\U0002fa1f]+|[a-z0-9]+(?:[._/+-][a-z0-9]+)*")
MAX_TEXT_CHARS = 32768
MAX_TOKENS = 4096


def tokens(text: str) -> list[str]:
    """Return normalized Chinese unigrams/bigrams and ASCII/model terms.

    The result contains unique terms in encounter order. Compound ASCII model
    names retain their full spelling and searchable components. No user input
    becomes executable FTS syntax.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text[:MAX_TEXT_CHARS]).casefold()
    result: dict[str, None] = {}
    for match in _PARTS.finditer(normalized):
        term = match.group()
        if not term.isascii():
            terms = [*term, *(term[i:i + 2] for i in range(len(term) - 1))]
        else:
            terms = [term, *re.findall(r"[a-z0-9]+", term)]
        for value in terms:
            result.setdefault(value, None)
            if len(result) >= MAX_TOKENS:
                return list(result)
    return list(result)


def fts_query(query: str) -> str | None:
    """Build a bounded OR query of safely quoted terms, or None if empty."""
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    terms = tokens(query[:2048])[:64]
    return " OR ".join('"' + value.replace('"', '""') + '"' for value in terms) or None
