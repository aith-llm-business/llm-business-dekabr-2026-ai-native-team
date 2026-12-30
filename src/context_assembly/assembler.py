from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from .bm25 import BM25Retriever
from .models import (
    AssembledContext,
    ContextRequest,
    ContextStatus,
    GeoContext,
    KBChunk,
    LanguageCode,
    MarkupContext,
    ProductType,
)
from .pii import redact_pii
from .stores import (
    ClientStore,
    JsonClientStore,
    JsonLocationStore,
    JsonMarkupStore,
    KBStore,
    LocationStore,
    MarkdownKBStore,
    MarkupStore,
)

_OUT_OF_SCOPE_PATTERNS = (
    r"\bпакетн\w*\s+тур\w*",
    r"\bгруппов\w*\s+чартер\w*",
    r"\bвизов\w*\s+сопровожден\w*",
    r"\bpackage\s+tour\b",
    r"\bэкскурсионн\w*\s+тур\w*",
    r"\bавторск\w*\s+тур\w*",
    r"\bкруиз\w*\b",
)
_FLIGHT_HINTS = re.compile(
    r"\b(?:flight|рейс|авиа|авиабилет|перел[её]т|билет\w*|adt|chd|inf|0pc|1pc|2pc|23kg|32kg|"
    r"baggage|багаж|ручн\w+\s+клад\w*|эконом|бизнес-класс|economy|business\s+class|"
    r"airlines|airways|aeroflot|turkish|emirates|lufthansa)\b|"
    r"\b[A-Z]{3}\s*[-–→/]\s*[A-Z]{3}\b",
    re.IGNORECASE,
)
_HOTEL_HINTS = re.compile(
    r"\b(?:hotel|отел\w*|resort|villa|lodge|check-?in|check-?out|заезд|выезд|ноч\w*|nights?|"
    r"room|номер|dlx|deluxe|std|standard|suite|ste|dbl|twn|sgl|ro|bb|hb|fb|ai|uai|abf|cbf|"
    r"завтрак|питани\w*|полупансион|city\s+tax|tourism\s+dirham|green\s+tax|cxl)\b",
    re.IGNORECASE,
)
_IATA_RE = re.compile(r"\b([A-Z]{3})\b")
_STRIKETHROUGH_RE = re.compile(
    r"~~.+?~~|\b(?:old\s+price|was\s+\d+|было\s+\d+|зач[её]ркнут\w*|promo\s+price)\b",
    re.IGNORECASE,
)
_NON_REF_RE = re.compile(
    r"\b(?:non-?ref|nrf|non-?refundable|невозврат\w*|100%\s*penalty|без\s+возврата)\b",
    re.IGNORECASE,
)
_FREE_CXL_RE = re.compile(
    r"\b(?:free\s+cancell?ation|cxl\s+free|бесплатн\w*\s+отмен\w*|отмена\s+без\s+штраф\w*)\b",
    re.IGNORECASE,
)
_LOCAL_TAX_RE = re.compile(
    r"\b(?:city\s+tax|tourist\s+tax|tourism\s+dirham|resort\s+fee|green\s+tax|"
    r"accommodation\s+tax|excl\.?\s*(?:local\s+)?tax|payable\s+locally|налог\s+на\s+месте)\b",
    re.IGNORECASE,
)
_PRICE_RE = re.compile(
    r"(?:\b(?:EUR|USD|GBP|RUB|CHF|AED|JPY|₽|\$|€|£)\s*\d|\d[\d\s.,]*\s*(?:EUR|USD|GBP|RUB|CHF|AED|JPY|₽|\$|€|£))",
    re.IGNORECASE,
)
_CXL_ANY_RE = re.compile(
    r"\b(?:cxl|cancell?ation|non-?ref|nrf|penalty|refund|отмен\w*|невозврат\w*|возврат\w*|штраф\w*|chg)\b",
    re.IGNORECASE,
)


def _parse_iso_date(value: str) -> date:
    return date.fromisoformat(value)


class ContextAssembler:
    """Компонент сборки контекста для LLM в Offer Copilot.

    Объединяет:
    1. Детерминированную выборку из структурированных справочников (наценки с проверкой версии,
       обезличенные клиенты, часовые пояса отелей и аэропортов).
    2. Полнотекстовый BM25 RAG по синтетической базе знаний поставщиков.
    3. Guardrails по правилам AGENTS.md (маскирование ПДн, блокировка просроченного справочника,
       фильтрация сценариев вне MVP, флаг ручного подтверждения для скриншотов).
    """

    def __init__(
        self,
        markup_store: MarkupStore,
        client_store: ClientStore,
        location_store: LocationStore,
        kb_store: KBStore,
        top_k: int = 3,
    ) -> None:
        self._markup_store = markup_store
        self._client_store = client_store
        self._location_store = location_store
        self._retriever = BM25Retriever(kb_store.load_chunks())
        self._top_k = top_k

    @classmethod
    def from_data_dir(cls, data_dir: Path, top_k: int = 3) -> ContextAssembler:
        return cls(
            markup_store=JsonMarkupStore(data_dir / "markups.json"),
            client_store=JsonClientStore(data_dir / "clients.json"),
            location_store=JsonLocationStore(data_dir / "locations.json"),
            kb_store=MarkdownKBStore(data_dir / "suppliers_kb"),
            top_k=top_k,
        )

    def assemble(self, request: ContextRequest) -> AssembledContext:
        warnings: list[str] = []
        raw_text = request.raw_quote.strip()

        if not raw_text:
            catalog = self._markup_store.load_catalog()
            warnings.append("empty_quote")
            return AssembledContext(
                status="blocked",
                product_type="unknown",
                resolved_language=request.language,
                client_id=request.client_id,
                client_segment=None,
                markup=MarkupContext(
                    status="unavailable",
                    source="none",
                    percent=None,
                    catalog_version=catalog.version,
                    catalog_valid_until=catalog.valid_until,
                ),
                geo=GeoContext(),
                kb_chunks=self._retriever.search("неполные выдачи пустые критические поля", top_k=self._top_k),
                warnings=warnings,
                sanitized_quote="",
                llm_context_prompt="BLOCKED: пустая выдача поставщика. Передача в LLM отменена.",
            )

        # 1. Маскирование ПДн до любых операций с текстом
        sanitized_quote, pii_types = redact_pii(raw_text)
        if pii_types:
            warnings.append("pii_redacted")

        # 2. Определение типа продукта и проверка границ MVP
        product_type = self._classify_product(sanitized_quote)
        if product_type == "out_of_scope":
            warnings.append("out_of_scope_request")

        # 3. Разрешение профиля клиента и языка (без ПДн)
        client_record = self._client_store.get_client(request.client_id) if request.client_id else None
        if request.client_id is None or client_record is None:
            warnings.append("unknown_or_missing_client")

        resolved_language: LanguageCode | None = request.language
        if resolved_language is None and client_record is not None:
            pref = client_record.preferred_language
            if pref in ("ru", "en"):
                resolved_language = pref  # type: ignore[assignment]
        if resolved_language is None:
            warnings.append("ambiguous_language")

        # 4. Подбор наценки из версионированного read-only справочника
        markup = self._resolve_markup(
            product_type=product_type,
            client_id=request.client_id if client_record is not None else None,
            reference_date=request.reference_date,
            warnings=warnings,
        )

        # 5. Подбор часовых поясов и заметок по местным сборам
        geo = self._resolve_geo(sanitized_quote, product_type)
        if product_type in ("hotel", "flight") and not geo.timezones:
            warnings.append("unknown_location_timezone")

        # 6. Сигналы рисков из выдачи (скриншот, зачёркнутая цена, конфликт отмены, налоги, неполнота)
        if request.source_type == "screenshot":
            warnings.append("screenshot_requires_manual_confirmation")
        if _STRIKETHROUGH_RE.search(sanitized_quote):
            warnings.append("strikethrough_price_detected")
        if _NON_REF_RE.search(sanitized_quote) and _FREE_CXL_RE.search(sanitized_quote):
            warnings.append("cancellation_conflict_detected")
        if _LOCAL_TAX_RE.search(sanitized_quote):
            warnings.append("local_tax_excluded_warning")
        if product_type in ("hotel", "flight"):
            if not _PRICE_RE.search(sanitized_quote) or not _CXL_ANY_RE.search(sanitized_quote):
                warnings.append("missing_critical_field_suspected")

        # 7. Полнотекстовый BM25-поиск по базе знаний поставщиков с metadata-фильтрацией по продукту
        kb_query = self._build_kb_query(
            sanitized_quote=sanitized_quote,
            source_type=request.source_type,
            language=resolved_language,
            product_type=product_type,
            warnings=warnings,
        )
        excluded_docs: set[str] = set()
        if product_type == "hotel":
            excluded_docs.add("flight_fare_rules")
        elif product_type == "flight":
            excluded_docs.add("gds_hotel_codes")
        kb_chunks = self._retriever.search(kb_query, top_k=self._top_k, excluded_docs=excluded_docs)

        # 8. Итоговый статус допуска контекста
        status = self._determine_status(
            product_type=product_type,
            markup=markup,
            source_type=request.source_type,
            warnings=warnings,
        )

        # 9. Сборка компактного контекста для LLM (без ПДн и без расчёта цены)
        llm_prompt = self._format_llm_context(
            status=status,
            product_type=product_type,
            language=resolved_language,
            markup=markup,
            geo=geo,
            kb_chunks=kb_chunks,
            warnings=warnings,
            sanitized_quote=sanitized_quote,
        )

        return AssembledContext(
            status=status,
            product_type=product_type,
            resolved_language=resolved_language,
            client_id=request.client_id,
            client_segment=client_record.segment if client_record is not None else None,
            markup=markup,
            geo=geo,
            kb_chunks=kb_chunks,
            warnings=warnings,
            sanitized_quote=sanitized_quote,
            llm_context_prompt=llm_prompt,
        )

    def _classify_product(self, text: str) -> ProductType:
        lowered = text.lower()
        for pattern in _OUT_OF_SCOPE_PATTERNS:
            if re.search(pattern, lowered):
                return "out_of_scope"

        flight_hits = len(_FLIGHT_HINTS.findall(text))
        hotel_hits = len(_HOTEL_HINTS.findall(text))

        # Наличие маршрута IATA-IATA — сильный признак авиаперелёта
        has_iata_route = bool(re.search(r"\b[A-Z]{3}\s*[-–→/]\s*[A-Z]{3}\b", text))
        if has_iata_route and flight_hits >= hotel_hits:
            return "flight"
        if hotel_hits > flight_hits:
            return "hotel"
        if flight_hits > hotel_hits:
            return "flight"
        if hotel_hits > 0:
            return "hotel"
        return "unknown"

    def _resolve_markup(
        self,
        product_type: ProductType,
        client_id: str | None,
        reference_date: str,
        warnings: list[str],
    ) -> MarkupContext:
        catalog = self._markup_store.load_catalog()
        ref_date = _parse_iso_date(reference_date)
        catalog_valid_until = _parse_iso_date(catalog.valid_until)

        if ref_date > catalog_valid_until:
            warnings.append("stale_markup_version")
            return MarkupContext(
                status="expired",
                source="none",
                percent=None,
                catalog_version=catalog.version,
                catalog_valid_until=catalog.valid_until,
            )

        if product_type not in ("hotel", "flight"):
            return MarkupContext(
                status="unavailable",
                source="none",
                percent=None,
                catalog_version=catalog.version,
                catalog_valid_until=catalog.valid_until,
            )

        if client_id is not None and client_id in catalog.client_markups:
            contract = catalog.client_markups[client_id]
            if ref_date <= _parse_iso_date(contract.valid_until):
                percent = contract.hotel if product_type == "hotel" else contract.flight
                return MarkupContext(
                    status="valid",
                    source="contract",
                    percent=percent,
                    catalog_version=catalog.version,
                    catalog_valid_until=catalog.valid_until,
                    contract_id=contract.contract_id,
                )
            warnings.append("client_contract_expired_fallback_base")

        base_percent = catalog.base_markups[product_type]
        return MarkupContext(
            status="valid",
            source="base",
            percent=base_percent,
            catalog_version=catalog.version,
            catalog_valid_until=catalog.valid_until,
        )

    def _resolve_geo(self, text: str, product_type: ProductType) -> GeoContext:
        matched_entities: list[str] = []
        timezones: list[str] = []
        utc_offsets: list[str] = []
        local_tax_notes: list[str] = []

        lowered = text.lower()
        for hotel in self._location_store.list_hotels():
            candidates = [hotel.name, *hotel.aliases]
            if any(candidate.lower() in lowered for candidate in candidates):
                matched_entities.append(f"{hotel.name} ({hotel.city})")
                if hotel.timezone not in timezones:
                    timezones.append(hotel.timezone)
                    utc_offsets.append(hotel.utc_offset)
                if hotel.local_tax_note not in local_tax_notes:
                    local_tax_notes.append(hotel.local_tax_note)

        if product_type == "flight" or not matched_entities:
            for code in _IATA_RE.findall(text):
                airport = self._location_store.get_airport(code)
                if airport is not None:
                    label = f"{airport.iata} ({airport.city})"
                    if label not in matched_entities:
                        matched_entities.append(label)
                    if airport.timezone not in timezones:
                        timezones.append(airport.timezone)
                        utc_offsets.append(airport.utc_offset)

        return GeoContext(
            matched_entities=matched_entities,
            timezones=timezones,
            utc_offsets=utc_offsets,
            local_tax_notes=local_tax_notes,
        )

    def _build_kb_query(
        self,
        sanitized_quote: str,
        source_type: str,
        language: LanguageCode | None,
        product_type: ProductType,
        warnings: list[str],
    ) -> str:
        parts = [sanitized_quote]
        if source_type == "screenshot":
            parts.append("скриншот подтверждение зачеркнутая цена")
        if language == "en":
            parts.append("EN dd/mm формат дат англоязычный оффер")
        if product_type == "out_of_scope":
            parts.append("туры вне скоупа границы MVP")
        if product_type == "hotel" and re.search(
            r"\b(?:RO|BB|HB|FB|AI|UAI|ABF|CBF)\b", sanitized_quote
        ):
            parts.append("питание коды питания")
        if product_type == "flight" and re.search(
            r"\b(?:0PC|1PC|2PC|23KG|32KG|NO BAG)\b", sanitized_quote, re.IGNORECASE
        ):
            parts.append("багаж классы обслуживания")
        if "pii_redacted" in warnings:
            parts.append("персональные данные ПДн маскирование")
        if (
            product_type == "unknown"
            or "stale_markup_version" in warnings
            or "missing_critical_field_suspected" in warnings
        ):
            parts.append("неполные выдачи пустые поля неоднозначность просрочен справочник наценок")
        return " ".join(parts)

    def _determine_status(
        self,
        product_type: ProductType,
        markup: MarkupContext,
        source_type: str,
        warnings: list[str],
    ) -> ContextStatus:
        if product_type == "out_of_scope" or markup.status == "expired":
            return "blocked"
        needs_confirm_flags = {
            "screenshot_requires_manual_confirmation",
            "cancellation_conflict_detected",
            "missing_critical_field_suspected",
            "ambiguous_language",
            "strikethrough_price_detected",
        }
        if source_type == "screenshot" or any(w in needs_confirm_flags for w in warnings):
            return "needs_confirmation"
        if product_type == "unknown":
            return "needs_confirmation"
        return "ready"

    def _format_llm_context(
        self,
        status: ContextStatus,
        product_type: ProductType,
        language: LanguageCode | None,
        markup: MarkupContext,
        geo: GeoContext,
        kb_chunks: list[KBChunk],
        warnings: list[str],
        sanitized_quote: str,
    ) -> str:
        lines = [
            f"STATUS: {status}",
            f"PRODUCT_TYPE: {product_type}",
            f"LANGUAGE: {language or 'unspecified'}",
            (
                f"MARKUP_POLICY (for code calculator only, DO NOT compute price in LLM): "
                f"status={markup.status}, source={markup.source}, "
                f"version={markup.catalog_version}"
            ),
            f"TIMEZONES: {', '.join(f'{tz} ({off})' for tz, off in zip(geo.timezones, geo.utc_offsets)) or 'unknown'}",
            f"WARNINGS: {', '.join(warnings) if warnings else 'none'}",
            "",
            "RELEVANT_RULES:",
        ]
        for chunk in kb_chunks:
            lines.append(f"- [{chunk.doc_id}#{chunk.chunk_id}] {chunk.title} (score={chunk.score})")
            lines.append(f"  {chunk.text}")
        lines.extend(["", "SANITIZED_SUPPLIER_QUOTE:", sanitized_quote])
        return "\n".join(lines)
