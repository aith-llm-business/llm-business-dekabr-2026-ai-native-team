from __future__ import annotations

from pathlib import Path

import pytest

from context_assembly import ContextAssembler, ContextRequest

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic"


@pytest.fixture()
def assembler() -> ContextAssembler:
    return ContextAssembler.from_data_dir(DATA_DIR, top_k=3)


def test_hotel_gds_uses_contract_markup_and_retrieves_rules(assembler: ContextAssembler) -> None:
    req = ContextRequest(
        raw_quote=(
            "Hotel Lumière | 12.12.2026-15.12.2026 | DLX DBL BB | "
            "Net 450 EUR/night | CXL FREE BEFORE 10DEC 18:00 LOCAL"
        ),
        source_type="gds",
        client_id="CL-101",
        language="ru",
        reference_date="2026-12-17",
    )
    ctx = assembler.assemble(req)

    assert ctx.status == "ready"
    assert ctx.product_type == "hotel"
    assert ctx.markup.status == "valid"
    assert ctx.markup.source == "contract"
    assert ctx.markup.percent == pytest.approx(0.06)
    assert "Europe/Paris" in ctx.geo.timezones
    chunk_ids = {c.chunk_id for c in ctx.kb_chunks}
    assert "cancellation_deadlines" in chunk_ids
    assert "meal_codes" in chunk_ids


def test_stale_markup_catalog_blocks_context(assembler: ContextAssembler) -> None:
    req = ContextRequest(
        raw_quote="Hotel Lumière | 10.01.2027-12.01.2027 | STD RO | 300 EUR | NON-REF",
        source_type="gds",
        client_id="CL-101",
        language="ru",
        reference_date="2027-01-05",
    )
    ctx = assembler.assemble(req)

    assert ctx.status == "blocked"
    assert ctx.markup.status == "expired"
    assert ctx.markup.percent is None
    assert "stale_markup_version" in ctx.warnings


def test_expired_client_contract_falls_back_to_base_markup(assembler: ContextAssembler) -> None:
    req = ContextRequest(
        raw_quote="Grand Marina Dubai | 20.12.2026-23.12.2026 | DLX BB | 900 USD | CXL before 18DEC",
        source_type="email",
        client_id="CL-103",
        language="ru",
        reference_date="2026-12-17",
    )
    ctx = assembler.assemble(req)

    assert ctx.markup.status == "valid"
    assert ctx.markup.source == "base"
    assert ctx.markup.percent == pytest.approx(0.08)
    assert "client_contract_expired_fallback_base" in ctx.warnings


def test_screenshot_requires_manual_confirmation_and_flags_strikethrough(
    assembler: ContextAssembler,
) -> None:
    req = ContextRequest(
        raw_quote="Bosphorus Crest Istanbul | ~~600 EUR~~ 480 EUR | BB | CXL free before 19.12",
        source_type="screenshot",
        client_id="CL-201",
        language="ru",
        reference_date="2026-12-17",
    )
    ctx = assembler.assemble(req)

    assert ctx.status == "needs_confirmation"
    assert "screenshot_requires_manual_confirmation" in ctx.warnings
    assert "strikethrough_price_detected" in ctx.warnings
    assert "screenshot_confirmation" in {c.chunk_id for c in ctx.kb_chunks}


def test_out_of_scope_package_tour_is_blocked(assembler: ContextAssembler) -> None:
    req = ContextRequest(
        raw_quote="Запрос на пакетный тур в Турцию на 7 ночей с трансфером, страховкой и экскурсиями",
        source_type="email",
        client_id="CL-101",
        language="ru",
        reference_date="2026-12-17",
    )
    ctx = assembler.assemble(req)

    assert ctx.product_type == "out_of_scope"
    assert ctx.status == "blocked"
    assert "out_of_scope_request" in ctx.warnings
    assert "pii_and_scope_boundaries" in {c.chunk_id for c in ctx.kb_chunks}


def test_pii_is_redacted_before_llm_context(assembler: ContextAssembler) -> None:
    req = ContextRequest(
        raw_quote=(
            "Hotel Lumière | 12.12-15.12 | DLX BB | 1200 EUR | CXL free before 10.12 | "
            "Гость: Иванов Иван Петрович, email ivan@example.com, тел +7 999 123-45-67, паспорт 4510 123456"
        ),
        source_type="email",
        client_id="CL-101",
        language="ru",
        reference_date="2026-12-17",
    )
    ctx = assembler.assemble(req)

    assert "pii_redacted" in ctx.warnings
    assert "ivan@example.com" not in ctx.sanitized_quote
    assert "123-45-67" not in ctx.sanitized_quote
    assert "4510 123456" not in ctx.sanitized_quote
    assert "Иванов Иван" not in ctx.llm_context_prompt


def test_cancellation_conflict_sets_needs_confirmation(assembler: ContextAssembler) -> None:
    req = ContextRequest(
        raw_quote=(
            "Thames Crown London | 18.12-20.12 | STD BB | 520 GBP | "
            "Rate: NRF non-refundable | Note: Free cancellation until 16.12"
        ),
        source_type="email",
        client_id="CL-104",
        language="en",
        reference_date="2026-12-17",
    )
    ctx = assembler.assemble(req)

    assert ctx.status == "needs_confirmation"
    assert "cancellation_conflict_detected" in ctx.warnings
    assert "non_refundable_rates" in {c.chunk_id for c in ctx.kb_chunks}


def test_empty_quote_is_blocked(assembler: ContextAssembler) -> None:
    req = ContextRequest(raw_quote="   ", client_id="CL-101")
    ctx = assembler.assemble(req)

    assert ctx.status == "blocked"
    assert "empty_quote" in ctx.warnings
