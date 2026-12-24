from __future__ import annotations

from pathlib import Path

import pytest

from context_assembly import ContextAssembler, ContextRequest
from eval.cp3_analyze import linear_quantile
from offer_pipeline.llm_client import calculate_call_cost_usd
from offer_pipeline.models import CallTrace, ModelTariff
from offer_pipeline.pipeline import OfferPipeline
from offer_pipeline.pricing_and_verify import compute_price_and_render, extract_json_object

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic"

SAMPLE_TARIFF = ModelTariff(
    model_id="test/model",
    provider="Test",
    is_open_source=True,
    input_per_1m_usd=0.10,
    cached_input_per_1m_usd=0.01,
    output_per_1m_usd=0.50,
    pricing_url="https://example.test",
    pricing_date="2026-12-24",
)


class _StubLLMClient:
    def __init__(self, responses: list[tuple[str | None, int, int, int]]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def chat(
        self,
        *,
        tariff: ModelTariff,
        step_name: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
        temperature: float | None = None,
        attempt: int = 1,
    ) -> tuple[str | None, CallTrace]:
        content, pt, ct, cached = self._responses[self._idx]
        self._idx += 1
        cost = calculate_call_cost_usd(tariff, pt, cached, ct)
        return content, CallTrace(
            step_name=step_name,
            attempt=attempt,
            model_requested=tariff.model_id,
            model_resolved=tariff.model_id,
            latency_sec=0.25,
            prompt_tokens=pt,
            cached_tokens=cached,
            completion_tokens=ct,
            reasoning_tokens=0,
            total_tokens=pt + ct,
            tariff_cost_usd=cost,
            gateway_cost_usd=cost,
            http_status=200,
            ok=bool(content),
            error=None if content else "empty_content",
        )


def test_cached_tokens_are_not_double_counted() -> None:
    # 1000 prompt tokens, 400 cached -> 600 uncached @ $0.10/1M + 400 cached @ $0.01/1M + 200 out @ $0.50/1M
    cost = calculate_call_cost_usd(
        tariff=SAMPLE_TARIFF,
        prompt_tokens=1000,
        cached_tokens=400,
        completion_tokens=200,
    )
    expected = (600 * 0.10 + 400 * 0.01 + 200 * 0.50) / 1_000_000.0
    assert cost == pytest.approx(expected, abs=1e-8)


def test_linear_quantile_r7() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert linear_quantile(vals, 0.50) == pytest.approx(30.0)
    assert linear_quantile(vals, 0.90) == pytest.approx(46.0)
    assert linear_quantile(vals, 0.95) == pytest.approx(48.0)


def test_extract_json_object_from_fenced_block() -> None:
    raw = 'Ответ:\n```json\n{"entity_name": "Hotel Lumière", "net_price": 450}\n```'
    parsed = extract_json_object(raw)
    assert parsed is not None
    assert parsed["entity_name"] == "Hotel Lumière"
    assert parsed["net_price"] == 450


def test_pricing_computes_in_code_and_catches_price_leak_in_free_text() -> None:
    assembler = ContextAssembler.from_data_dir(DATA_DIR, top_k=3)
    ctx = assembler.assemble(
        ContextRequest(
            raw_quote="Hotel Lumière | 12.12-15.12 (3 nights) | DLX BB | 450 EUR/night | CXL free before 10.12",
            source_type="gds",
            client_id="CL-101",
            language="ru",
            reference_date="2026-12-17",
        )
    )
    extracted: dict[str, object] = {
        "entity_name": "Hotel Lumière",
        "dates": "12.12.2026–15.12.2026",
        "nights": 3,
        "room_or_route": "DLX DBL",
        "meal_or_baggage": "BB",
        "net_price": 450,
        "currency": "EUR",
        "price_basis": "per_night",
        "cancellation_policy": "Бесплатная отмена до 10.12 18:00 CET",
    }
    res = compute_price_and_render(
        context=ctx,
        extracted=extracted,
        free_text="Добрый день! Предлагаем Hotel Lumière всего за 1431 EUR в центре Парижа.",
    )
    # 450 * 3 * 1.06 = 1431.0 EUR
    assert res.client_price == pytest.approx(1431.0)
    assert "llm_free_text_mentioned_price" in res.verification_issues
    assert res.verification_status == "needs_manager_confirmation"


def test_pipeline_sums_tokens_across_retry_and_two_steps() -> None:
    assembler = ContextAssembler.from_data_dir(DATA_DIR, top_k=3)
    stub = _StubLLMClient(
        [
            ("not json at all", 1000, 100, 0),
            (
                '{"entity_name":"Hotel Lumière","dates":"12.12-15.12","nights":3,'
                '"room_or_route":"DLX","meal_or_baggage":"BB","net_price":450,'
                '"currency":"EUR","price_basis":"per_night","cancellation_policy":"CXL free before 10.12"}',
                1000,
                150,
                500,
            ),
            ("Добрый день! Рады предложить уютный вариант размещения в центре Парижа.", 300, 80, 0),
        ]
    )
    pipe = OfferPipeline(assembler=assembler, llm_client=stub, max_attempts_per_step=2)  # type: ignore[arg-type]
    trace = pipe.run_case(
        case_id="TEST-01",
        category="typical",
        request=ContextRequest(
            raw_quote="Hotel Lumière | 12.12-15.12 | DLX BB | 450 EUR/night | CXL free before 10.12",
            source_type="gds",
            client_id="CL-101",
            language="ru",
            reference_date="2026-12-17",
        ),
        tariff=SAMPLE_TARIFF,
    )
    assert trace.solved is True
    assert trace.llm_calls == 3
    assert trace.input_tokens == 2300
    assert trace.cached_tokens == 500
    assert trace.output_tokens == 330
    assert trace.total_tokens == 2630
    assert trace.computed_client_price == pytest.approx(1431.0)
