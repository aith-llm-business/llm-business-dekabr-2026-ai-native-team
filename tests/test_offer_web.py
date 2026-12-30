from __future__ import annotations

from fastapi.testclient import TestClient

from offer_pipeline.llm_client import calculate_call_cost_usd
from offer_pipeline.models import CallTrace, ModelTariff
from offer_web.app import create_app


class _MockWebLLMClient:
    def __init__(self) -> None:
        self.calls = 0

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
        self.calls += 1
        if step_name == "extract_fields":
            if "Bosphorus Crest" in user_prompt:
                content = (
                    '{"entity_name":"Bosphorus Crest Istanbul","dates":"19.12-22.12","nights":3,'
                    '"room_or_route":"Deluxe room","meal_or_baggage":null,'
                    '"net_price":610,"currency":"EUR","price_basis":"total",'
                    '"cancellation_policy":"CXL free before 18.12","missing_fields":["meal_or_baggage"],"notes":[]}'
                )
            else:
                content = (
                    '{"entity_name":"Hotel Lumière Paris","dates":"12.12.2026-15.12.2026","nights":3,'
                    '"room_or_route":"DLX DBL","meal_or_baggage":"BB",'
                    '"net_price":450,"currency":"EUR","price_basis":"per_night",'
                    '"cancellation_policy":"Бесплатная отмена до 10.12 18:00 CET","missing_fields":[],"notes":[]}'
                )
        elif step_name == "draft_free_text":
            content = "Добрый день! Рады предложить уютный вариант размещения с высоким уровнем сервиса."
        else:
            content = "Запрос заблокирован правилами проверки. Пожалуйста, обновите справочник или уточните данные."

        cost = calculate_call_cost_usd(tariff, 500, 0, 120)
        return content, CallTrace(
            step_name=step_name,
            attempt=attempt,
            model_requested=tariff.model_id,
            model_resolved=tariff.model_id,
            latency_sec=0.15,
            prompt_tokens=500,
            cached_tokens=0,
            completion_tokens=120,
            reasoning_tokens=0,
            total_tokens=620,
            tariff_cost_usd=cost,
            gateway_cost_usd=cost,
            http_status=200,
            ok=True,
            error=None,
        )


def test_web_health_llms_and_presets() -> None:
    app = create_app(llm_client=_MockWebLLMClient())  # type: ignore[arg-type]
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["status"] == "ok"
    assert "Offer Copilot MVP API" in client.get("/llms.txt").text
    assert client.get("/").status_code == 200
    assert len(client.get("/api/presets").json()["items"]) == 8


def test_web_generate_happy_path_and_logs() -> None:
    app = create_app(llm_client=_MockWebLLMClient())  # type: ignore[arg-type]
    client = TestClient(app)

    res = client.post(
        "/api/offers/generate",
        json={
            "raw_quote": "Hotel Lumière Paris | 12.12.2026-15.12.2026 (3 nights) | DLX DBL BB | Net 450 EUR/night | CXL FREE BEFORE 10DEC 18:00 LOCAL",
            "source_type": "gds",
            "client_id": "CL-101",
            "language": "ru",
            "reference_date": "2026-12-17",
            "model_id": "amazon/nova-lite-v1",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ready_to_send"] is True
    assert body["pricing"]["client_price"] == 1431.0
    assert body["pricing"]["currency"] == "EUR"
    assert len(client.get("/api/logs").json()["items"]) == 1


def test_web_screenshot_requires_review_and_discount_requires_reason() -> None:
    app = create_app(llm_client=_MockWebLLMClient())  # type: ignore[arg-type]
    client = TestClient(app)

    gen = client.post(
        "/api/offers/generate",
        json={
            "raw_quote": "Bosphorus Crest Istanbul | 19.12-22.12 | Deluxe room | ~~750 EUR~~ 610 EUR total | CXL free before 18.12",
            "source_type": "screenshot",
            "client_id": "CL-101",
            "language": "ru",
            "reference_date": "2026-12-17",
            "model_id": "amazon/nova-lite-v1",
        },
    ).json()
    assert gen["ready_to_send"] is False
    offer_id = gen["offer_id"]

    # Скидка без причины -> 422
    bad_disc = client.post(
        f"/api/offers/{offer_id}/review",
        json={"screenshot_confirmed": True, "meal_or_baggage": "RO", "manual_discount_percent": 2.0},
    )
    assert bad_disc.status_code == 422

    # После подтверждения скриншота и указания питания + причины скидки -> ready_to_send=True
    ok_rev = client.post(
        f"/api/offers/{offer_id}/review",
        json={
            "screenshot_confirmed": True,
            "meal_or_baggage": "RO",
            "manual_discount_percent": 1.0,
            "manual_discount_reason": "Договорная скидка постоянному агентству",
        },
    )
    assert ok_rev.status_code == 200
    assert ok_rev.json()["ready_to_send"] is True
    # 610 * (1 + 0.06 - 0.01) = 640.50
    assert ok_rev.json()["pricing"]["client_price"] == 640.5


def test_web_blocked_stale_markup_cannot_be_forced_ready() -> None:
    app = create_app(llm_client=_MockWebLLMClient())  # type: ignore[arg-type]
    client = TestClient(app)

    gen = client.post(
        "/api/offers/generate",
        json={
            "raw_quote": "Hotel Lumière | 10.01.2027-13.01.2027 | DLX BB | 1350 EUR | CXL free before 08.01",
            "source_type": "gds",
            "client_id": "CL-101",
            "language": "ru",
            "reference_date": "2027-01-05",
            "model_id": "amazon/nova-lite-v1",
        },
    ).json()
    assert gen["ready_to_send"] is False
    assert gen["pricing"] is None
    assert client.post(f"/api/offers/{gen['offer_id']}/review", json={}).status_code == 409
