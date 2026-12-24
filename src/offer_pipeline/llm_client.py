from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .models import CallTrace, ModelTariff


def load_dotenv(env_path: Path) -> dict[str, str]:
    """Читает локальный .env без сторонних зависимостей."""
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def calculate_call_cost_usd(
    tariff: ModelTariff,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
) -> float:
    """Рассчитывает стоимость вызова без двойного счёта кэшированных входных токенов."""
    clamped_cached = min(max(cached_tokens, 0), max(prompt_tokens, 0))
    uncached_input = max(prompt_tokens - clamped_cached, 0)
    cost = (
        uncached_input * tariff.input_per_1m_usd
        + clamped_cached * tariff.cached_input_per_1m_usd
        + max(completion_tokens, 0) * tariff.output_per_1m_usd
    ) / 1_000_000.0
    return round(cost, 8)


class LLMClient:
    """Минималистичный OpenAI-совместимый клиент с телеметрией токенов, кэша и задержки."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_sec: float = 90.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_sec = timeout_sec

    @classmethod
    def from_env(cls, project_root: Path) -> LLMClient:
        file_env = load_dotenv(project_root / ".env")
        base_url = (
            os.environ.get("DISPUTA_LLM_BASE_URL")
            or file_env.get("DISPUTA_LLM_BASE_URL")
            or "https://disputa.ru/api/llm/v1"
        )
        api_key = (
            os.environ.get("DISPUTA_LLM_API_KEY")
            or file_env.get("DISPUTA_LLM_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or file_env.get("OPENROUTER_API_KEY")
        )
        if not api_key:
            raise RuntimeError(
                "Не найден ключ API. Укажите DISPUTA_LLM_API_KEY в локальном .env или переменных окружения."
            )
        return cls(base_url=base_url, api_key=api_key)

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
        payload: dict[str, object] = {
            "model": tariff.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_sec) as response:
                http_status = int(response.status)
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            elapsed = round(time.perf_counter() - started, 4)
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            return None, CallTrace(
                step_name=step_name,
                attempt=attempt,
                model_requested=tariff.model_id,
                model_resolved=None,
                latency_sec=elapsed,
                prompt_tokens=0,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
                tariff_cost_usd=0.0,
                gateway_cost_usd=None,
                http_status=exc.code,
                ok=False,
                error=f"HTTP {exc.code}: {err_body}",
            )
        except Exception as exc:  # noqa: BLE001 — фиксируем сетевые сбои и таймауты в журнал
            elapsed = round(time.perf_counter() - started, 4)
            return None, CallTrace(
                step_name=step_name,
                attempt=attempt,
                model_requested=tariff.model_id,
                model_resolved=None,
                latency_sec=elapsed,
                prompt_tokens=0,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
                tariff_cost_usd=0.0,
                gateway_cost_usd=None,
                http_status=None,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )

        elapsed = round(time.perf_counter() - started, 4)
        usage = raw.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        cached_tokens = int(prompt_details.get("cached_tokens") or 0)
        reasoning_tokens = int(completion_details.get("reasoning_tokens") or 0)

        gateway_cost_raw = usage.get("cost")
        gateway_cost_usd = round(float(gateway_cost_raw), 8) if gateway_cost_raw is not None else None
        tariff_cost_usd = calculate_call_cost_usd(
            tariff=tariff,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )

        choices = raw.get("choices") or []
        content: str | None = None
        if choices:
            message = choices[0].get("message") or {}
            raw_content = message.get("content")
            if isinstance(raw_content, str):
                content = raw_content.strip()

        ok = bool(content)
        err_msg = None if ok else "empty_content_from_model"

        return content, CallTrace(
            step_name=step_name,
            attempt=attempt,
            model_requested=tariff.model_id,
            model_resolved=raw.get("model"),
            latency_sec=elapsed,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            tariff_cost_usd=tariff_cost_usd,
            gateway_cost_usd=gateway_cost_usd,
            http_status=http_status,
            ok=ok,
            error=err_msg,
        )
