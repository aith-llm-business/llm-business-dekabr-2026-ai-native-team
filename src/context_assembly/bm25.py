from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .models import KBChunk

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+(?:[-/][a-zа-яё0-9]+)*", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "и",
        "в",
        "во",
        "на",
        "по",
        "из",
        "с",
        "со",
        "к",
        "ко",
        "от",
        "до",
        "для",
        "не",
        "но",
        "а",
        "или",
        "что",
        "как",
        "при",
        "это",
        "если",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "are",
        "is",
        "to",
        "in",
        "of",
        "on",
        "at",
        "by",
        "or",
        "be",
    }
)


def _normalize_token(token: str) -> str:
    lowered = token.lower().replace("ё", "е")
    # Короткие аббревиатуры и GDS-коды (BB, RO, CXL, 0PC, NON-REF) оставляем без обрезки
    if len(lowered) <= 4 or any(ch.isdigit() for ch in lowered) or "-" in lowered:
        return lowered
    # Простая нормализация длинных слов (префиксная основа для RU/EN словоформ)
    if re.fullmatch(r"[а-я]+", lowered) and len(lowered) >= 6:
        return lowered[:5]
    if re.fullmatch(r"[a-z]+", lowered) and len(lowered) >= 6:
        return lowered[:5]
    return lowered


def tokenize(text: str) -> list[str]:
    """Токенизация RU/EN текста с сохранением GDS-кодов и числовых маркеров."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        norm = _normalize_token(raw)
        if norm and norm not in _STOPWORDS:
            tokens.append(norm)
        # Для составных кодов вроде non-ref или dd/mm добавляем и части
        if "-" in raw or "/" in raw:
            for part in re.split(r"[-/]", raw):
                part_norm = _normalize_token(part)
                if part_norm and part_norm not in _STOPWORDS and len(part_norm) >= 2:
                    tokens.append(part_norm)
    return tokens


@dataclass(frozen=True)
class RawKBChunk:
    """Сырой чанк базы знаний до ранжирования."""

    chunk_id: str
    doc_id: str
    title: str
    text: str


class BM25Retriever:
    """Полнотекстовый Okapi BM25-поисковик по секциям базы знаний."""

    def __init__(
        self,
        chunks: list[RawKBChunk],
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: int = 2,
    ) -> None:
        self._chunks = chunks
        self._k1 = k1
        self._b = b
        self._doc_tokens: list[list[str]] = [
            tokenize(chunk.title) * title_boost + tokenize(chunk.text) for chunk in chunks
        ]
        self._doc_term_freqs: list[Counter[str]] = [Counter(tokens) for tokens in self._doc_tokens]
        self._doc_lengths: list[int] = [len(tokens) for tokens in self._doc_tokens]
        self._avg_dl: float = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 1.0
        )

        df: Counter[str] = Counter()
        for freqs in self._doc_term_freqs:
            for term in freqs:
                df[term] += 1

        total_docs = len(self._chunks)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            for term, doc_freq in df.items()
        }

    def search(
        self,
        query: str,
        top_k: int = 3,
        excluded_docs: set[str] | None = None,
    ) -> list[KBChunk]:
        """Возвращает top_k наиболее релевантных чанков с ненулевой оценкой BM25."""
        query_terms = tokenize(query)
        if not query_terms or not self._chunks:
            return []

        excluded = excluded_docs or set()
        scored: list[tuple[float, RawKBChunk]] = []
        for idx, chunk in enumerate(self._chunks):
            if chunk.doc_id in excluded:
                continue
            freqs = self._doc_term_freqs[idx]
            dl = self._doc_lengths[idx]
            score = 0.0
            for term in set(query_terms):
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                numerator = tf * (self._k1 + 1.0)
                denominator = tf + self._k1 * (1.0 - self._b + self._b * dl / self._avg_dl)
                score += idf * (numerator / denominator)
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            KBChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                title=chunk.title,
                score=round(score, 4),
                text=chunk.text,
            )
            for score, chunk in scored[:top_k]
        ]
