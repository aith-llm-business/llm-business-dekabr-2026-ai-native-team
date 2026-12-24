from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

RunStatus = Literal["solved", "failed"]


@dataclass(frozen=True)
class ModelTariff:
    """Публичный тариф модели API в USD за 1 млн токенов."""

    model_id: str
    provider: str
    is_open_source: bool
    input_per_1m_usd: float
    cached_input_per_1m_usd: float
    output_per_1m_usd: float
    pricing_url: str
    pricing_date: str
    weights_url: str | None = None
    license_name: str | None = None


@dataclass(frozen=True)
class CallTrace:
    """Детализация одного HTTP-вызова LLM API (включая повторы и ошибки)."""

    step_name: str
    attempt: int
    model_requested: str
    model_resolved: str | None
    latency_sec: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    tariff_cost_usd: float
    gateway_cost_usd: float | None
    http_status: int | None
    ok: bool
    error: str | None = None


@dataclass(frozen=True)
class PipelineRunTrace:
    """Полный журнал одного запуска пайплайна Offer Copilot (1 запрос = 1 запуск)."""

    case_id: str
    category: str
    model_id: str
    context_status: str
    product_type: str
    status: RunStatus
    solved: bool
    solve_reason: str
    total_duration_sec: float
    context_duration_sec: float
    llm_calls: int
    failed_calls: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    tariff_cost_usd: float
    gateway_cost_usd: float | None
    effective_cost_usd: float
    computed_client_price: float | None
    computed_currency: str | None
    verification_status: str
    verification_issues: list[str] = field(default_factory=list)
    steps: list[CallTrace] = field(default_factory=list)
    output_preview: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
