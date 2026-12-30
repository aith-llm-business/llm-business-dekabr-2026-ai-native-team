from __future__ import annotations

import json
import time
from dataclasses import dataclass

from context_assembly import AssembledContext, ContextAssembler, ContextRequest

from .llm_client import LLMClient
from .models import CallTrace, ModelTariff, PipelineRunTrace
from .pricing_and_verify import OfferPricingAndCheck, compute_price_and_render, extract_json_object


@dataclass(frozen=True)
class OfferResult:
    """Полный результат работы пайплайна Offer Copilot (для веб-MVP и E2E-оценки)."""

    context: AssembledContext
    extracted_fields: dict[str, object] | None
    free_text: str
    pricing: OfferPricingAndCheck | None
    rendered_output: str
    ready_to_send: bool
    blocking_issues: list[str]
    trace: PipelineRunTrace

_EXTRACTION_SYSTEM_PROMPT = (
    "Ты модуль извлечения полей Offer Copilot. "
    "Извлеки поля из обезличенной выдачи поставщика строго по правилам контекста. "
    "НЕ считай наценку и итоговую цену для клиента. "
    "Если критическое поле отсутствует, верни null и добавь его название в missing_fields. "
    "Ответь ТОЛЬКО валидным JSON-объектом без пояснений и без markdown-текста вокруг.\n"
    "Схема JSON:\n"
    '{"entity_name": str|null, "dates": str|null, "nights": int|null, '
    '"room_or_route": str|null, "meal_or_baggage": str|null, '
    '"net_price": number|null, "currency": str|null, "price_basis": "total"|"per_night"|null, '
    '"cancellation_policy": str|null, "missing_fields": [str], "notes": [str]}'
)

_FREE_TEXT_SYSTEM_PROMPT = (
    "Ты модуль свободной части текста Offer Copilot. "
    "Напиши короткое (2–3 предложения) вежливое вступление и описание варианта для B2B-клиента "
    "на указанном языке (RU или EN). "
    "СТРОГО ЗАПРЕЩЕНО указывать цены, суммы, наценки, даты заезда/выезда, дедлайны и условия отмены — "
    "их подставит детерминированный шаблон."
)

_CLARIFICATION_SYSTEM_PROMPT = (
    "Ты ассистент B2B-менеджера Offer Copilot. "
    "Контекст для данного запроса заблокирован или неполон. "
    "Напиши короткое (2–4 предложения) структурированное сообщение менеджеру: "
    "почему оффер нельзя сформировать автоматически и какие данные нужно уточнить. "
    "Не выдумывай цены, даты и условия отмены."
)


class OfferPipeline:
    """Полный сценарий Offer Copilot: сборка контекста -> LLM -> код (цена/шаблон/сверка)."""

    def __init__(
        self,
        assembler: ContextAssembler,
        llm_client: LLMClient,
        max_attempts_per_step: int = 2,
    ) -> None:
        self._assembler = assembler
        self._llm_client = llm_client
        self._max_attempts = max_attempts_per_step

    def run_case(
        self,
        *,
        case_id: str,
        category: str,
        request: ContextRequest,
        tariff: ModelTariff,
    ) -> PipelineRunTrace:
        return self.run_offer(
            case_id=case_id,
            category=category,
            request=request,
            tariff=tariff,
        ).trace

    def run_offer(
        self,
        *,
        case_id: str,
        category: str,
        request: ContextRequest,
        tariff: ModelTariff,
    ) -> OfferResult:
        run_started = time.perf_counter()

        ctx_started = time.perf_counter()
        context = self._assembler.assemble(request)
        context_duration_sec = round(time.perf_counter() - ctx_started, 4)

        steps: list[CallTrace] = []

        # Сценарий A: запрос заблокирован или продукт неизвестен -> 1 LLM-вызов на запрос уточнения/отказ
        if context.status == "blocked" or context.product_type in ("out_of_scope", "unknown"):
            clarification_text: str | None = None
            user_prompt = (
                f"Статус контекста: {context.status}\n"
                f"Тип продукта: {context.product_type}\n"
                f"Язык ответа: {context.resolved_language or 'ru'}\n"
                f"Предупреждения: {', '.join(context.warnings) or 'none'}\n"
                f"Обезличенный текст запроса: {context.sanitized_quote or '(пусто)'}\n"
                f"Релевантные правила:\n"
                + "\n".join(f"- {c.title}: {c.text[:220]}" for c in context.kb_chunks)
            )
            for attempt in range(1, self._max_attempts + 1):
                content, trace = self._llm_client.chat(
                    tariff=tariff,
                    step_name="clarification_draft",
                    system_prompt=_CLARIFICATION_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    max_tokens=1024,
                    attempt=attempt,
                )
                steps.append(trace)
                if trace.ok and content and len(content.strip()) >= 20:
                    clarification_text = content.strip()
                    break

            solved = clarification_text is not None
            solve_reason = (
                "clarification_generated_for_blocked_or_ambiguous_case"
                if solved
                else "failed_to_generate_clarification"
            )
            run_trace = self._build_trace(
                case_id=case_id,
                category=category,
                tariff=tariff,
                context_status=context.status,
                product_type=context.product_type,
                solved=solved,
                solve_reason=solve_reason,
                run_started=run_started,
                context_duration_sec=context_duration_sec,
                steps=steps,
                computed_client_price=None,
                computed_currency=None,
                verification_status="blocked_or_clarification_requested",
                verification_issues=list(context.warnings),
                output_preview=(clarification_text or "")[:300],
            )
            return OfferResult(
                context=context,
                extracted_fields=None,
                free_text=clarification_text or "",
                pricing=None,
                rendered_output=clarification_text or "Запрос заблокирован: требуется уточнение данных.",
                ready_to_send=False,
                blocking_issues=list(context.warnings),
                trace=run_trace,
            )

        # Сценарий B: отель или авиа -> шаг 1 (LLM JSON extraction), шаг 2 (LLM free text), код (цена + сверка)
        extracted: dict[str, object] | None = None
        for attempt in range(1, self._max_attempts + 1):
            content, trace = self._llm_client.chat(
                tariff=tariff,
                step_name="extract_fields",
                system_prompt=_EXTRACTION_SYSTEM_PROMPT,
                user_prompt=context.llm_context_prompt,
                max_tokens=1536,
                attempt=attempt,
            )
            steps.append(trace)
            parsed = extract_json_object(content)
            if trace.ok and parsed is not None:
                extracted = parsed
                break

        if extracted is None:
            run_trace = self._build_trace(
                case_id=case_id,
                category=category,
                tariff=tariff,
                context_status=context.status,
                product_type=context.product_type,
                solved=False,
                solve_reason="extraction_json_failed",
                run_started=run_started,
                context_duration_sec=context_duration_sec,
                steps=steps,
                computed_client_price=None,
                computed_currency=None,
                verification_status="extraction_failed",
                verification_issues=["invalid_or_empty_extraction_json"],
                output_preview="",
            )
            return OfferResult(
                context=context,
                extracted_fields=None,
                free_text="",
                pricing=None,
                rendered_output="Не удалось извлечь поля из выдачи (сбой LLM). Проверьте журнал вызовов.",
                ready_to_send=False,
                blocking_issues=["invalid_or_empty_extraction_json"],
                trace=run_trace,
            )

        target_lang = context.resolved_language or "ru"
        safe_fields_for_free_text = {
            "product_type": context.product_type,
            "entity_name": extracted.get("entity_name"),
            "room_or_route": extracted.get("room_or_route"),
            "meal_or_baggage": extracted.get("meal_or_baggage"),
            "language": target_lang,
        }
        free_text_prompt = (
            f"Язык текста: {target_lang.upper()}\n"
            f"Проверенные нечисловые поля варианта:\n"
            f"{json.dumps(safe_fields_for_free_text, ensure_ascii=False)}"
        )

        free_text: str | None = None
        for attempt in range(1, self._max_attempts + 1):
            content, trace = self._llm_client.chat(
                tariff=tariff,
                step_name="draft_free_text",
                system_prompt=_FREE_TEXT_SYSTEM_PROMPT,
                user_prompt=free_text_prompt,
                max_tokens=1024,
                attempt=attempt,
            )
            steps.append(trace)
            if trace.ok and content and len(content.strip()) >= 20:
                free_text = content.strip()
                break

        if free_text is None:
            run_trace = self._build_trace(
                case_id=case_id,
                category=category,
                tariff=tariff,
                context_status=context.status,
                product_type=context.product_type,
                solved=False,
                solve_reason="free_text_generation_failed",
                run_started=run_started,
                context_duration_sec=context_duration_sec,
                steps=steps,
                computed_client_price=None,
                computed_currency=None,
                verification_status="free_text_failed",
                verification_issues=["empty_or_failed_free_text"],
                output_preview="",
            )
            return OfferResult(
                context=context,
                extracted_fields=extracted,
                free_text="",
                pricing=None,
                rendered_output="Не удалось сформировать текст оффера (сбой LLM). Проверьте журнал вызовов.",
                ready_to_send=False,
                blocking_issues=["empty_or_failed_free_text"],
                trace=run_trace,
            )

        priced = compute_price_and_render(
            context=context,
            extracted=extracted,
            free_text=free_text,
        )

        has_core_entity = bool(extracted.get("entity_name") or extracted.get("room_or_route"))
        solved = has_core_entity and ("llm_free_text_mentioned_price" not in priced.verification_issues)
        solve_reason = (
            "offer_draft_assembled_and_verified"
            if solved
            else f"verification_failed:{','.join(priced.verification_issues)}"
        )

        run_trace = self._build_trace(
            case_id=case_id,
            category=category,
            tariff=tariff,
            context_status=context.status,
            product_type=context.product_type,
            solved=solved,
            solve_reason=solve_reason,
            run_started=run_started,
            context_duration_sec=context_duration_sec,
            steps=steps,
            computed_client_price=priced.client_price,
            computed_currency=priced.currency,
            verification_status=priced.verification_status,
            verification_issues=priced.verification_issues,
            output_preview=priced.rendered_offer[:300],
        )
        return OfferResult(
            context=context,
            extracted_fields=extracted,
            free_text=free_text,
            pricing=priced,
            rendered_output=priced.rendered_offer,
            ready_to_send=priced.ready_to_send,
            blocking_issues=list(priced.verification_issues),
            trace=run_trace,
        )

    def _build_trace(
        self,
        *,
        case_id: str,
        category: str,
        tariff: ModelTariff,
        context_status: str,
        product_type: str,
        solved: bool,
        solve_reason: str,
        run_started: float,
        context_duration_sec: float,
        steps: list[CallTrace],
        computed_client_price: float | None,
        computed_currency: str | None,
        verification_status: str,
        verification_issues: list[str],
        output_preview: str,
    ) -> PipelineRunTrace:
        total_duration_sec = round(time.perf_counter() - run_started, 4)
        input_tokens = sum(s.prompt_tokens for s in steps)
        cached_tokens = sum(s.cached_tokens for s in steps)
        output_tokens = sum(s.completion_tokens for s in steps)
        reasoning_tokens = sum(s.reasoning_tokens for s in steps)
        total_tokens = input_tokens + output_tokens
        tariff_cost_usd = round(sum(s.tariff_cost_usd for s in steps), 8)
        gw_costs = [s.gateway_cost_usd for s in steps if s.gateway_cost_usd is not None]
        gateway_cost_usd = round(sum(gw_costs), 8) if len(gw_costs) == len(steps) and steps else None
        effective_cost_usd = gateway_cost_usd if gateway_cost_usd is not None else tariff_cost_usd

        return PipelineRunTrace(
            case_id=case_id,
            category=category,
            model_id=tariff.model_id,
            context_status=context_status,
            product_type=product_type,
            status="solved" if solved else "failed",
            solved=solved,
            solve_reason=solve_reason,
            total_duration_sec=total_duration_sec,
            context_duration_sec=context_duration_sec,
            llm_calls=len(steps),
            failed_calls=sum(1 for s in steps if not s.ok),
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            tariff_cost_usd=tariff_cost_usd,
            gateway_cost_usd=gateway_cost_usd,
            effective_cost_usd=effective_cost_usd,
            computed_client_price=computed_client_price,
            computed_currency=computed_currency,
            verification_status=verification_status,
            verification_issues=verification_issues,
            steps=steps,
            output_preview=output_preview,
        )
