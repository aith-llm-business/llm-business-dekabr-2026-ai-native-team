from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from context_assembly import AssembledContext, ContextAssembler, ContextRequest
from offer_pipeline import LLMClient, ModelTariff, OfferPipeline
from offer_pipeline.pricing_and_verify import compute_price_and_render

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "synthetic"
CONFIG_PATH = ROOT_DIR / "eval" / "cp3_config.json"
GOLDEN_SET_PATH = ROOT_DIR / "eval" / "golden_set.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

PRESET_IDS = [
    "TYP-01",
    "TYP-02",
    "TYP-05",
    "CMP-01",
    "CMP-02",
    "CMP-06",
    "EDG-01",
    "EDG-02",
]


class GenerateOfferPayload(BaseModel):
    raw_quote: str = Field(..., description="Сырая выдача поставщика (GDS, письмо или OCR со скриншота).")
    source_type: Literal["gds", "email", "screenshot"] = "gds"
    client_id: str | None = "CL-101"
    language: Literal["ru", "en"] | None = None
    reference_date: str = "2026-12-17"
    model_id: str = "amazon/nova-lite-v1"


class ReviewOfferPayload(BaseModel):
    entity_name: str | None = None
    dates: str | None = None
    nights: int | None = None
    room_or_route: str | None = None
    meal_or_baggage: str | None = None
    net_price: float | None = None
    currency: str | None = None
    price_basis: Literal["total", "per_night"] | None = None
    cancellation_policy: str | None = None
    free_text: str | None = None
    screenshot_confirmed: bool = False
    conflict_resolved: bool = False
    manual_discount_percent: float = Field(0.0, ge=0.0, le=15.0)
    manual_discount_reason: str | None = None


def _load_tariffs(config_path: Path) -> tuple[dict[str, ModelTariff], float]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    usd_to_rub = float(cfg["usd_to_rub"])
    tariffs: dict[str, ModelTariff] = {}
    for item in cfg["models"]:
        tariffs[item["model_id"]] = ModelTariff(
            model_id=item["model_id"],
            provider=item["provider"],
            is_open_source=bool(item["is_open_source"]),
            input_per_1m_usd=float(item["input_per_1m_usd"]),
            cached_input_per_1m_usd=float(item["cached_input_per_1m_usd"]),
            output_per_1m_usd=float(item["output_per_1m_usd"]),
            pricing_url=item["pricing_url"],
            pricing_date=item["pricing_date"],
            weights_url=item.get("weights_url"),
            license_name=item.get("license_name"),
        )
    return tariffs, usd_to_rub


def _load_presets(golden_path: Path) -> list[dict[str, object]]:
    if not golden_path.exists():
        return []
    payload = json.loads(golden_path.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in payload.get("cases", [])}
    presets: list[dict[str, object]] = []
    for cid in PRESET_IDS:
        case = by_id.get(cid)
        if case:
            presets.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "title": case["title"],
                    "input": case["input"],
                }
            )
    return presets


def create_app(
    *,
    llm_client: LLMClient | None = None,
    data_dir: Path = DATA_DIR,
    config_path: Path = CONFIG_PATH,
    golden_path: Path = GOLDEN_SET_PATH,
) -> FastAPI:
    api = FastAPI(
        title="Offer Copilot MVP",
        version="0.2.0",
        description="Веб-копилот для подготовки B2B-офферов по отелям и авиабилетам (учебный этап, синтетические данные).",
    )

    assembler = ContextAssembler.from_data_dir(data_dir, top_k=3)
    tariffs, usd_to_rub = _load_tariffs(config_path)
    presets = _load_presets(golden_path)
    clients_raw = json.loads((data_dir / "clients.json").read_text(encoding="utf-8"))
    markups_raw = json.loads((data_dir / "markups.json").read_text(encoding="utf-8"))

    # Хранилище черновиков и обезличенного журнала запусков (в памяти процесса MVP, без внешней CRM)
    drafts: dict[str, dict[str, object]] = {}
    run_logs: list[dict[str, object]] = []

    def _get_pipeline() -> OfferPipeline:
        client = llm_client if llm_client is not None else LLMClient.from_env(ROOT_DIR)
        return OfferPipeline(assembler=assembler, llm_client=client, max_attempts_per_step=2)

    @api.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "service": "offer-copilot",
            "dataset_kind": "synthetic",
            "markup_catalog_version": markups_raw["version"],
            "markup_valid_until": markups_raw["valid_until"],
            "default_model": "amazon/nova-lite-v1",
            "available_models": list(tariffs.keys()),
        }

    @api.get("/llms.txt", response_class=PlainTextResponse)
    def llms_txt() -> str:
        return (
            "# Offer Copilot MVP API\n\n"
            "Копилот для подготовки B2B-офферов по отелям и авиабилетам (учебный этап, только синтетические данные).\n\n"
            "## Эндпоинты\n\n"
            "- `GET /` — веб-интерфейс (3 колонки: выдача поставщика, поля и сверка, черновик оффера + журнал вызовов).\n"
            "- `GET /health` — проверка доступности сервиса и версии справочника наценок.\n"
            "- `GET /api/meta` — список синтетических клиентов, доступных моделей и версии справочника.\n"
            "- `GET /api/presets` — 8 готовых синтетических пресетов (типичные, сложные и пограничные сценарии из SPEC.md).\n"
            "- `POST /api/offers/generate` — запуск полного пайплайна (контекст → LLM извлечение → расчёт цены кодом → LLM свободный текст → автосверка).\n"
            "- `POST /api/offers/{offer_id}/review` — ручная правка полей менеджером, подтверждение скриншота/конфликта, скидка из маржи с причиной и повторная сверка.\n"
            "- `GET /api/logs` — обезличенный журнал последних запусков (токены, задержки, стоимость в USD и RUB).\n"
        )

    @api.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @api.get("/api/meta")
    def get_meta() -> dict[str, object]:
        return {
            "dataset_kind": "synthetic",
            "markup_version": markups_raw["version"],
            "markup_valid_until": markups_raw["valid_until"],
            "usd_to_rub": usd_to_rub,
            "default_model": "amazon/nova-lite-v1",
            "clients": [
                {
                    "client_id": cid,
                    "segment": info["segment"],
                    "preferred_language": info["preferred_language"],
                    "default_currency": info["default_currency"],
                    "markup_tier": info["markup_tier"],
                }
                for cid, info in clients_raw["clients"].items()
            ],
            "models": [
                {
                    "model_id": t.model_id,
                    "provider": t.provider,
                    "is_open_source": t.is_open_source,
                }
                for t in tariffs.values()
            ],
        }

    @api.get("/api/presets")
    def get_presets() -> dict[str, object]:
        return {"items": presets}

    @api.post("/api/offers/generate")
    def generate_offer(payload: GenerateOfferPayload) -> dict[str, object]:
        tariff = tariffs.get(payload.model_id)
        if tariff is None:
            raise HTTPException(status_code=400, detail=f"Неизвестная модель: {payload.model_id}")

        offer_id = f"OFR-{uuid.uuid4().hex[:8].upper()}"
        req = ContextRequest(
            raw_quote=payload.raw_quote,
            source_type=payload.source_type,
            client_id=payload.client_id or None,
            language=payload.language,
            reference_date=payload.reference_date,
        )
        pipeline = _get_pipeline()
        result = pipeline.run_offer(
            case_id=offer_id,
            category="interactive",
            request=req,
            tariff=tariff,
        )

        created_at = datetime.now(timezone.utc).isoformat()
        trace_dict = result.trace.to_dict()
        cost_rub = round(result.trace.effective_cost_usd * usd_to_rub, 4)

        record: dict[str, object] = {
            "offer_id": offer_id,
            "created_at": created_at,
            "context_obj": result.context,
            "extracted_fields": dict(result.extracted_fields) if result.extracted_fields else None,
            "free_text": result.free_text,
            "screenshot_confirmed": False,
            "conflict_resolved": False,
            "manual_discount_percent": 0.0,
            "manual_discount_reason": None,
        }
        drafts[offer_id] = record
        if len(drafts) > 100:
            oldest = next(iter(drafts))
            drafts.pop(oldest, None)

        log_entry = {
            "offer_id": offer_id,
            "created_at": created_at,
            "model_id": tariff.model_id,
            "product_type": result.context.product_type,
            "context_status": result.context.status,
            "ready_to_send": result.ready_to_send,
            "verification_status": result.trace.verification_status,
            "duration_sec": result.trace.total_duration_sec,
            "llm_calls": result.trace.llm_calls,
            "input_tokens": result.trace.input_tokens,
            "cached_tokens": result.trace.cached_tokens,
            "output_tokens": result.trace.output_tokens,
            "cost_usd": result.trace.effective_cost_usd,
            "cost_rub": cost_rub,
            "warnings": list(result.context.warnings),
            "blocking_issues": list(result.blocking_issues),
        }
        run_logs.insert(0, log_entry)
        del run_logs[50:]

        return {
            "offer_id": offer_id,
            "created_at": created_at,
            "context": result.context.to_dict(),
            "extracted_fields": result.extracted_fields,
            "free_text": result.free_text,
            "pricing": asdict(result.pricing) if result.pricing else None,
            "rendered_output": result.rendered_output,
            "ready_to_send": result.ready_to_send,
            "blocking_issues": result.blocking_issues,
            "trace": {**trace_dict, "cost_rub": cost_rub},
        }

    @api.post("/api/offers/{offer_id}/review")
    def review_offer(offer_id: str, payload: ReviewOfferPayload) -> dict[str, object]:
        record = drafts.get(offer_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Черновик оффера не найден (создайте заново).")

        context = record["context_obj"]
        assert isinstance(context, AssembledContext)
        if context.status == "blocked":
            raise HTTPException(
                status_code=409,
                detail="Заблокированный запрос нельзя перевести в статус «готов к отправке» без устранения причины блокировки.",
            )

        if payload.manual_discount_percent > 0 and not (
            payload.manual_discount_reason and payload.manual_discount_reason.strip()
        ):
            raise HTTPException(
                status_code=422,
                detail="Укажите причину ручной скидки из маржи (правило AGENTS.md #6).",
            )

        extracted: dict[str, object] = dict(record.get("extracted_fields") or {})
        for field_name in (
            "entity_name",
            "dates",
            "nights",
            "room_or_route",
            "meal_or_baggage",
            "net_price",
            "currency",
            "price_basis",
            "cancellation_policy",
        ):
            new_val = getattr(payload, field_name)
            if new_val is not None:
                extracted[field_name] = new_val

        free_text = payload.free_text if payload.free_text is not None else str(record.get("free_text") or "")

        priced = compute_price_and_render(
            context=context,
            extracted=extracted,
            free_text=free_text,
            screenshot_confirmed=payload.screenshot_confirmed,
            conflict_resolved=payload.conflict_resolved,
            manual_discount_percent=payload.manual_discount_percent,
            manual_discount_reason=payload.manual_discount_reason,
        )

        record["extracted_fields"] = extracted
        record["free_text"] = free_text
        record["screenshot_confirmed"] = payload.screenshot_confirmed
        record["conflict_resolved"] = payload.conflict_resolved
        record["manual_discount_percent"] = payload.manual_discount_percent
        record["manual_discount_reason"] = payload.manual_discount_reason

        return {
            "offer_id": offer_id,
            "extracted_fields": extracted,
            "free_text": free_text,
            "pricing": asdict(priced),
            "rendered_output": priced.rendered_offer,
            "ready_to_send": priced.ready_to_send,
            "blocking_issues": priced.verification_issues,
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
        }

    @api.get("/api/logs")
    def get_logs() -> dict[str, object]:
        return {"items": run_logs}

    return api


app = create_app()
