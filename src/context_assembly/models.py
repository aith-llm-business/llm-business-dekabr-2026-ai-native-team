from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

SourceType = Literal["gds", "email", "screenshot"]
LanguageCode = Literal["ru", "en"]
ProductType = Literal["hotel", "flight", "unknown", "out_of_scope"]
ContextStatus = Literal["ready", "needs_confirmation", "blocked"]
MarkupSource = Literal["contract", "base", "none"]
MarkupStatus = Literal["valid", "expired", "unavailable"]


@dataclass(frozen=True)
class ContextRequest:
    """Входной запрос на сборку контекста для Offer Copilot."""

    raw_quote: str
    source_type: SourceType = "gds"
    client_id: str | None = None
    language: LanguageCode | None = None
    reference_date: str = "2026-12-17"


@dataclass(frozen=True)
class MarkupContext:
    """Результат подбора наценки из версионированного справочника."""

    status: MarkupStatus
    source: MarkupSource
    percent: float | None
    catalog_version: str
    catalog_valid_until: str
    contract_id: str | None = None


@dataclass(frozen=True)
class GeoContext:
    """Часовые пояса и заметки по местным сборам для отеля или аэропортов."""

    matched_entities: list[str] = field(default_factory=list)
    timezones: list[str] = field(default_factory=list)
    utc_offsets: list[str] = field(default_factory=list)
    local_tax_notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class KBChunk:
    """Найденный фрагмент базы знаний поставщиков."""

    chunk_id: str
    doc_id: str
    title: str
    score: float
    text: str


@dataclass(frozen=True)
class AssembledContext:
    """Собранный контекст, передаваемый в LLM и детерминированный пайплайн."""

    status: ContextStatus
    product_type: ProductType
    resolved_language: LanguageCode | None
    client_id: str | None
    client_segment: str | None
    markup: MarkupContext
    geo: GeoContext
    kb_chunks: list[KBChunk]
    warnings: list[str]
    sanitized_quote: str
    llm_context_prompt: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
