from __future__ import annotations

import json
import re
from dataclasses import dataclass

from context_assembly.models import AssembledContext

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_PRICE_MENTION_RE = re.compile(r"\b\d[\d\s.,]*\s*(?:EUR|USD|GBP|RUB|CHF|₽|\$|€|£)\b", re.IGNORECASE)
_FREE_CXL_LEAK_RE = re.compile(
    r"\b(?:free\s+cancell?ation|бесплатн\w*\s+отмен\w*|отмена\s+без\s+штраф\w*)\b",
    re.IGNORECASE,
)
_NON_REF_POLICY_RE = re.compile(
    r"\b(?:non-?ref|nrf|non-?refundable|невозврат\w*|100%\s*penalty|без\s+возврата)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OfferPricingAndCheck:
    """Результат детерминированного расчёта цены, шаблона и автосверки (код, не LLM)."""

    base_total: float | None
    markup_percent: float | None
    manual_discount_percent: float
    client_price: float | None
    currency: str | None
    formula: str | None
    verification_status: str
    ready_to_send: bool
    verification_issues: list[str]
    rendered_offer: str


def extract_json_object(raw_text: str | None) -> dict[str, object] | None:
    """Извлекает первый валидный JSON-объект из ответа модели."""
    if not raw_text:
        return None
    text = raw_text.strip()
    candidates = [text]
    fenced = _JSON_BLOCK_RE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _to_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.replace(" ", "").replace("\u00a0", "").replace(",", ".")
        match = re.search(r"\d+(?:\.\d+)?", cleaned)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                return None
    return None


def _to_int(value: object) -> int | None:
    val = _to_float(value)
    if val is None:
        return None
    return int(round(val))


def compute_price_and_render(
    *,
    context: AssembledContext,
    extracted: dict[str, object],
    free_text: str,
    screenshot_confirmed: bool = False,
    conflict_resolved: bool = False,
    manual_discount_percent: float = 0.0,
    manual_discount_reason: str | None = None,
) -> OfferPricingAndCheck:
    """Выполняет детерминированный расчёт цены, подстановку шаблона и автосверку по AGENTS.md."""
    issues: list[str] = []

    net_price = _to_float(extracted.get("net_price"))
    nights = _to_int(extracted.get("nights"))
    price_basis = str(extracted.get("price_basis") or "total").lower()
    currency_raw = extracted.get("currency")
    currency = str(currency_raw).upper().strip() if currency_raw else None

    if manual_discount_percent > 0 and not (manual_discount_reason and manual_discount_reason.strip()):
        issues.append("manual_discount_missing_reason")

    base_total: float | None = None
    client_price: float | None = None
    formula: str | None = None
    markup_pct = context.markup.percent

    if context.markup.status != "valid" or markup_pct is None:
        issues.append("markup_unavailable_or_expired")
    elif net_price is None:
        issues.append("missing_net_price")
    else:
        if price_basis == "per_night" and nights and nights > 0:
            base_total = round(net_price * nights, 2)
            base_expr = f"{net_price:g} × {nights} н."
        else:
            base_total = round(net_price, 2)
            base_expr = f"{net_price:g}"
        effective_multiplier = 1.0 + markup_pct - (manual_discount_percent / 100.0)
        client_price = round(base_total * effective_multiplier, 2)
        disc_part = f" − скидка {manual_discount_percent:g}%" if manual_discount_percent > 0 else ""
        formula = f"{base_expr} × (1 + {markup_pct * 100:g}%{disc_part}) = {client_price:.2f} {currency or ''}".strip()

    dates = extracted.get("dates")
    cancellation = extracted.get("cancellation_policy")
    tariff_or_meal = extracted.get("meal_or_baggage") or extracted.get("room_or_route")

    if not dates:
        issues.append("missing_dates")
    if not cancellation:
        issues.append("missing_cancellation_policy")
    if not tariff_or_meal:
        issues.append("missing_tariff_or_meal")

    if "screenshot_requires_manual_confirmation" in context.warnings and not screenshot_confirmed:
        issues.append("screenshot_requires_manual_confirmation")
    if "cancellation_conflict_detected" in context.warnings and not conflict_resolved:
        issues.append("cancellation_conflict_detected")
    if "strikethrough_price_detected" in context.warnings and not screenshot_confirmed:
        issues.append("strikethrough_price_detected")
    if "ambiguous_language" in context.warnings and not context.resolved_language:
        issues.append("ambiguous_language")

    # Проверяем, что LLM не нарушил границу и не вставил цену или обещание отмены в свободную часть
    if _PRICE_MENTION_RE.search(free_text):
        issues.append("llm_free_text_mentioned_price")
    if _FREE_CXL_LEAK_RE.search(free_text):
        issues.append("llm_free_text_mentioned_cancellation")

    # Проверяем противоречие в самом поле отмены (NON-REF + free cancellation)
    cxl_str = str(cancellation or "")
    if _NON_REF_POLICY_RE.search(cxl_str) and _FREE_CXL_LEAK_RE.search(cxl_str):
        if "cancellation_conflict_detected" not in issues:
            issues.append("cancellation_conflict_detected")

    ready_to_send = len(issues) == 0 and context.status != "blocked"
    verification_status = "ready_for_manager_review" if ready_to_send else "needs_manager_confirmation"

    lang = context.resolved_language or "ru"
    price_str = f"{client_price:.2f} {currency or ''}".strip() if client_price is not None else "требует расчёта"
    if lang == "en":
        template_block = (
            f"Offer summary (verified by code):\n"
            f"- Option: {extracted.get('entity_name') or 'N/A'}\n"
            f"- Dates: {dates or 'MISSING'}\n"
            f"- Room / Fare: {extracted.get('room_or_route') or 'N/A'} | {extracted.get('meal_or_baggage') or 'MISSING'}\n"
            f"- Cancellation: {cancellation or 'MISSING'}\n"
            f"- Total price: {price_str}"
        )
    else:
        template_block = (
            f"Параметры оффера (подставлено шаблоном):\n"
            f"- Вариант: {extracted.get('entity_name') or 'не указано'}\n"
            f"- Даты: {dates or 'НЕ УКАЗАНО'}\n"
            f"- Номер / Тариф: {extracted.get('room_or_route') or 'не указано'} | {extracted.get('meal_or_baggage') or 'НЕ УКАЗАНО'}\n"
            f"- Условия отмены: {cancellation or 'НЕ УКАЗАНО'}\n"
            f"- Итоговая цена: {price_str}"
        )

    rendered = f"{free_text.strip()}\n\n{template_block}"
    return OfferPricingAndCheck(
        base_total=base_total,
        markup_percent=markup_pct,
        manual_discount_percent=manual_discount_percent,
        client_price=client_price,
        currency=currency,
        formula=formula,
        verification_status=verification_status,
        ready_to_send=ready_to_send,
        verification_issues=issues,
        rendered_offer=rendered,
    )
