from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "eval" / "cp3_config.json"
RUNS_PATH = ROOT_DIR / "eval" / "cp3_runs.jsonl"
SUMMARY_JSON_PATH = ROOT_DIR / "eval" / "cp3_summary.json"
REPORT_MD_PATH = ROOT_DIR / "eval" / "cp3_report.md"
CHART_SVG_PATH = ROOT_DIR / "docs" / "cp3-cost-comparison.svg"


def linear_quantile(values: list[float], q: float) -> float | None:
    """Линейная интерполяция квантиля (метод R-7 / numpy default 'linear')."""
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return float(ordered[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


@dataclass
class MetricQuantiles:
    p50: float | None
    p90: float | None
    p95: float | None


@dataclass
class ModelEconomics:
    model_id: str
    display_name: str
    provider: str
    is_open_source: bool
    runs_total: int
    runs_with_metrics: int
    solved_tasks: int
    failed_tasks: int
    total_llm_calls: int
    failed_llm_calls: int
    total_input_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    total_reasoning_tokens: int
    total_tokens: int
    total_tariff_cost_usd: float
    total_effective_cost_usd: float
    total_effective_cost_rub: float
    var_cost_per_solved_usd: float | None
    var_cost_per_solved_rub: float | None
    monthly_budget_at_expected_rub: float | None
    full_cost_per_solved_at_expected_rub: float | None
    duration_q: MetricQuantiles
    input_tokens_q: MetricQuantiles
    output_tokens_q: MetricQuantiles
    total_tokens_q: MetricQuantiles


def compute_quantiles(values: list[float], ndigits: int = 2) -> MetricQuantiles:
    p50 = linear_quantile(values, 0.50)
    p90 = linear_quantile(values, 0.90)
    p95 = linear_quantile(values, 0.95)
    return MetricQuantiles(
        p50=round(p50, ndigits) if p50 is not None else None,
        p90=round(p90, ndigits) if p90 is not None else None,
        p95=round(p95, ndigits) if p95 is not None else None,
    )


def analyze() -> dict[str, object]:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    runs = [
        json.loads(line)
        for line in RUNS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    usd_to_rub = float(cfg["usd_to_rub"])
    expected_tasks = int(cfg["expected_monthly_tasks"])
    fixed_ext_rub = float(cfg["fixed_external_services_rub_per_month"])

    model_summaries: list[ModelEconomics] = []
    runs_by_model: dict[str, list[dict[str, object]]] = {}
    for run in runs:
        runs_by_model.setdefault(str(run["model_id"]), []).append(run)

    for mcfg in cfg["models"]:
        mid = str(mcfg["model_id"])
        mruns = runs_by_model.get(mid, [])
        measured = [r for r in mruns if int(r["llm_calls"]) > 0]

        durations = [float(r["total_duration_sec"]) for r in measured]
        in_toks = [float(r["input_tokens"]) for r in measured]
        out_toks = [float(r["output_tokens"]) for r in measured]
        # Сначала складываем вход + выход каждого запуска, затем считаем квантили
        tot_toks = [float(r["input_tokens"]) + float(r["output_tokens"]) for r in measured]

        solved = sum(1 for r in mruns if bool(r["solved"]))
        failed = len(mruns) - solved
        total_tariff_usd = sum(float(r["tariff_cost_usd"]) for r in mruns)
        total_eff_usd = sum(float(r["effective_cost_usd"]) for r in mruns)
        total_eff_rub = total_eff_usd * usd_to_rub

        if solved > 0:
            var_usd: float | None = total_eff_usd / solved
            var_rub: float | None = total_eff_rub / solved
            monthly_rub: float | None = fixed_ext_rub + expected_tasks * var_rub
            full_per_task_rub: float | None = monthly_rub / expected_tasks
        else:
            var_usd = None
            var_rub = None
            monthly_rub = None
            full_per_task_rub = None

        model_summaries.append(
            ModelEconomics(
                model_id=mid,
                display_name=str(mcfg["display_name"]),
                provider=str(mcfg["provider"]),
                is_open_source=bool(mcfg["is_open_source"]),
                runs_total=len(mruns),
                runs_with_metrics=len(measured),
                solved_tasks=solved,
                failed_tasks=failed,
                total_llm_calls=sum(int(r["llm_calls"]) for r in mruns),
                failed_llm_calls=sum(int(r["failed_calls"]) for r in mruns),
                total_input_tokens=sum(int(r["input_tokens"]) for r in mruns),
                total_cached_tokens=sum(int(r["cached_tokens"]) for r in mruns),
                total_output_tokens=sum(int(r["output_tokens"]) for r in mruns),
                total_reasoning_tokens=sum(int(r["reasoning_tokens"]) for r in mruns),
                total_tokens=sum(int(r["input_tokens"]) + int(r["output_tokens"]) for r in mruns),
                total_tariff_cost_usd=round(total_tariff_usd, 6),
                total_effective_cost_usd=round(total_eff_usd, 6),
                total_effective_cost_rub=round(total_eff_rub, 4),
                var_cost_per_solved_usd=round(var_usd, 6) if var_usd is not None else None,
                var_cost_per_solved_rub=round(var_rub, 4) if var_rub is not None else None,
                monthly_budget_at_expected_rub=round(monthly_rub, 2) if monthly_rub is not None else None,
                full_cost_per_solved_at_expected_rub=(
                    round(full_per_task_rub, 4) if full_per_task_rub is not None else None
                ),
                duration_q=compute_quantiles(durations, 2),
                input_tokens_q=compute_quantiles(in_toks, 1),
                output_tokens_q=compute_quantiles(out_toks, 1),
                total_tokens_q=compute_quantiles(tot_toks, 1),
            )
        )

    # Расчёт собственного сервера для той же open-source модели
    srv = cfg["local_server"]
    oss_model_id = str(srv["model_id"])
    oss_econ = next(m for m in model_summaries if m.model_id == oss_model_id)
    if oss_econ.solved_tasks <= 0:
        raise RuntimeError(f"Open-source модель {oss_model_id} не решила ни одной задачи.")

    # Средние токены на 1 решённую задачу (уже включают неудачные попытки и ретраи!)
    in_per_solved = oss_econ.total_input_tokens / oss_econ.solved_tasks
    out_per_solved = oss_econ.total_output_tokens / oss_econ.solved_tasks
    calls_per_solved = oss_econ.total_llm_calls / oss_econ.solved_tasks

    prefill_sec_per_solved = in_per_solved / float(srv["prefill_tps"])
    decode_sec_per_solved = out_per_solved / float(srv["sustained_batched_decode_tps"])
    gpu_sec_per_solved = prefill_sec_per_solved + decode_sec_per_solved

    work_sec_per_month = (
        int(srv["working_days_per_month"]) * int(srv["working_hours_per_day"]) * 3600
    )
    effective_gpu_sec_per_month = (
        work_sec_per_month
        * float(srv["max_utilization_under_sla"])
        / float(srv["peak_to_average_ratio"])
    )
    max_solved_tasks_per_month = int(math.floor(effective_gpu_sec_per_month / gpu_sec_per_solved))

    amortization_rub = float(srv["capex_total_rub"]) / int(srv["amortization_months"])
    colocation_rub = float(srv["colocation_rack_rub_per_month"])
    maintenance_rub = float(srv["maintenance_ops_rub_per_month"])
    idle_power_rub = (
        float(srv["idle_power_kw"])
        * float(srv["pue_factor"])
        * int(srv["hours_per_month_total"])
        * float(srv["electricity_rub_per_kwh"])
    )
    local_fixed_rub_per_month = (
        amortization_rub + colocation_rub + maintenance_rub + idle_power_rub + fixed_ext_rub
    )
    local_var_rub_per_solved = (
        (gpu_sec_per_solved / 3600.0)
        * float(srv["active_incremental_power_kw"])
        * float(srv["pue_factor"])
        * float(srv["electricity_rub_per_kwh"])
    )
    local_monthly_at_expected_rub = (
        local_fixed_rub_per_month + expected_tasks * local_var_rub_per_solved
    )
    local_full_per_solved_at_expected_rub = local_monthly_at_expected_rub / expected_tasks

    # Точки пересечения (break-even): fixed_ext + V * api_var = local_fixed + V * local_var
    intersections: dict[str, dict[str, object]] = {}
    for m in model_summaries:
        if m.var_cost_per_solved_rub is None:
            intersections[m.model_id] = {"tasks_per_month": None, "within_single_server_capacity": False}
            continue
        diff = m.var_cost_per_solved_rub - local_var_rub_per_solved
        if diff <= 0:
            intersections[m.model_id] = {
                "tasks_per_month": None,
                "within_single_server_capacity": False,
                "note": "API дешевле даже по переменной составляющей",
            }
        else:
            be_tasks = (local_fixed_rub_per_month - fixed_ext_rub) / diff
            be_monthly_rub = fixed_ext_rub + be_tasks * m.var_cost_per_solved_rub
            intersections[m.model_id] = {
                "tasks_per_month": round(be_tasks),
                "monthly_rub": round(be_monthly_rub, 2),
                "within_single_server_capacity": be_tasks <= max_solved_tasks_per_month,
            }

    local_summary = {
        "model_id": oss_model_id,
        "display_name": srv["display_name"],
        "gpu_spec": srv["gpu_spec"],
        "host_spec": srv["host_spec"],
        "in_tokens_per_solved": round(in_per_solved, 1),
        "out_tokens_per_solved": round(out_per_solved, 1),
        "calls_per_solved": round(calls_per_solved, 2),
        "gpu_sec_per_solved": round(gpu_sec_per_solved, 3),
        "max_solved_tasks_per_month": max_solved_tasks_per_month,
        "amortization_rub_per_month": round(amortization_rub, 2),
        "colocation_rub_per_month": round(colocation_rub, 2),
        "maintenance_rub_per_month": round(maintenance_rub, 2),
        "idle_electricity_rub_per_month": round(idle_power_rub, 2),
        "external_services_rub_per_month": round(fixed_ext_rub, 2),
        "total_fixed_rub_per_month": round(local_fixed_rub_per_month, 2),
        "var_electricity_rub_per_solved": round(local_var_rub_per_solved, 6),
        "monthly_budget_at_expected_rub": round(local_monthly_at_expected_rub, 2),
        "full_cost_per_solved_at_expected_rub": round(local_full_per_solved_at_expected_rub, 4),
        "intersections": intersections,
    }

    # Найдём пример одного запуска для пошагового ручного разбора расчёта
    sample_run = next(
        (r for r in runs if r["case_id"] == "TYP-01" and r["model_id"] == "claude-haiku-5-5"),
        runs[0],
    )
    sample_oss_run = next(
        (r for r in runs if r["case_id"] == "TYP-01" and r["model_id"] == oss_model_id),
        runs[0],
    )

    summary = {
        "currency": cfg["currency"],
        "usd_to_rub": usd_to_rub,
        "usd_to_rub_source": cfg["usd_to_rub_source"],
        "pricing_date": cfg["pricing_date"],
        "expected_monthly_tasks": expected_tasks,
        "fixed_external_services_rub_per_month": fixed_ext_rub,
        "quantile_method": "linear_interpolation_R7",
        "models": [asdict(m) for m in model_summaries],
        "local_server": local_summary,
        "sample_worked_runs": {
            "proprietary": sample_run,
            "open_source": sample_oss_run,
        },
    }
    return summary


def render_svg_chart(summary: dict[str, object]) -> str:
    """Генерирует векторный SVG-график: ось X — задачи/мес, ось Y — расходы/мес (₽)."""
    width, height = 1040, 600
    pad_l, pad_r, pad_t, pad_b = 105, 290, 70, 80
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    fixed_ext = float(summary["fixed_external_services_rub_per_month"])
    expected_x = int(summary["expected_monthly_tasks"])
    local = summary["local_server"]
    assert isinstance(local, dict)
    models = summary["models"]
    assert isinstance(models, list)

    cap_x = int(local["max_solved_tasks_per_month"])
    local_fixed = float(local["total_fixed_rub_per_month"])
    local_var = float(local["var_electricity_rub_per_solved"])

    # Диапазон X: от 0 до предела мощности 1 сервера (округлённого вверх до красивого шага)
    x_max = max(cap_x, 50_000)
    step_x = 10_000 if x_max <= 100_000 else 20_000 if x_max <= 200_000 else 25_000
    x_max = int(math.ceil(x_max / step_x) * step_x)

    # Диапазон Y: ограничиваем так, чтобы хорошо были видны и свой сервер, и пересечение с flagship API, и дешёвые API
    local_y_at_cap = local_fixed + cap_x * local_var
    y_max = max(local_y_at_cap * 2.1, 80_000.0)
    y_step = 20_000.0 if y_max <= 140_000 else 25_000.0
    y_max = math.ceil(y_max / y_step) * y_step

    def sx(x_val: float) -> float:
        return pad_l + (x_val / x_max) * plot_w

    def sy(y_val: float) -> float:
        clamped = min(max(y_val, 0.0), y_max)
        return pad_t + plot_h - (clamped / y_max) * plot_h

    colors = {
        "openai/gpt-oss-20b": "#2563eb",
        "amazon/nova-lite-v1": "#16a34a",
        "claude-haiku-5-5": "#d97706",
        "claude-sonnet-5-5": "#dc2626",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        '  <text x="520" y="32" text-anchor="middle" font-size="18" font-weight="700" fill="#111827">Полные расходы в месяц (₽): API-модели vs собственный сервер gpt-oss-20b</text>',
        f'  <text x="520" y="52" text-anchor="middle" font-size="12" fill="#4b5563">Валюта: RUB (курс ЦБ РФ 24.12.2026: {summary["usd_to_rub"]} ₽/$) · Включает фикс. внешние сервисы {int(fixed_ext):,} ₽/мес</text>'.replace(",", " "),
    ]

    # Сетка Y
    y_tick = 0.0
    while y_tick <= y_max + 1e-6:
        py = sy(y_tick)
        parts.append(f'  <line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + plot_w}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        label = f"{int(y_tick):,}".replace(",", " ")
        parts.append(f'  <text x="{pad_l - 10}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#374151">{label}</text>')
        y_tick += y_step

    # Сетка X
    x_tick = 0
    while x_tick <= x_max:
        px = sx(x_tick)
        parts.append(f'  <line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + plot_h}" stroke="#e5e7eb" stroke-width="1"/>')
        label = f"{x_tick // 1000}k" if x_tick >= 1000 else "0"
        parts.append(f'  <text x="{px:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" font-size="11" fill="#374151">{label}</text>')
        x_tick += step_x

    # Оси
    parts.append(f'  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#111827" stroke-width="1.5"/>')
    parts.append(f'  <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#111827" stroke-width="1.5"/>')
    parts.append(f'  <text x="{pad_l + plot_w / 2:.1f}" y="{height - 22}" text-anchor="middle" font-size="13" font-weight="600" fill="#111827">Число решённых задач в месяц</text>')
    parts.append(f'  <text x="26" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-size="13" font-weight="600" fill="#111827" transform="rotate(-90 26 {pad_t + plot_h / 2:.1f})">Полные расходы за месяц, ₽</text>')

    # Вертикальная линия ожидаемой нагрузки (3 000 задач/мес)
    exp_px = sx(expected_x)
    parts.append(f'  <line x1="{exp_px:.1f}" y1="{pad_t}" x2="{exp_px:.1f}" y2="{pad_t + plot_h}" stroke="#0ea5e9" stroke-width="1.5" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{exp_px + 5:.1f}" y="{pad_t + 16}" font-size="11" font-weight="600" fill="#0369a1">Ожидаемая нагрузка: {expected_x:,}/мес</text>'.replace(",", " "))

    # Вертикальная линия предела мощности 1 сервера
    cap_px = sx(cap_x)
    parts.append(f'  <line x1="{cap_px:.1f}" y1="{pad_t}" x2="{cap_px:.1f}" y2="{pad_t + plot_h}" stroke="#7c3aed" stroke-width="1.5" stroke-dasharray="6,4"/>')
    parts.append(f'  <text x="{cap_px - 6:.1f}" y="{pad_t + 34}" text-anchor="end" font-size="11" font-weight="600" fill="#6d28d9">Предел 1×RTX 4090: {cap_x:,}/мес</text>'.replace(",", " "))

    # Линии API-моделей (обрезаем аккуратно по верхней границе y_max)
    for m in models:
        var_rub = m["var_cost_per_solved_rub"]
        if var_rub is None:
            continue
        color = colors.get(m["model_id"], "#374151")
        y0 = fixed_ext
        if var_rub > 0 and (fixed_ext + x_max * var_rub) > y_max:
            x_end = (y_max - fixed_ext) / var_rub
            y_end = y_max
        else:
            x_end = float(x_max)
            y_end = fixed_ext + x_max * var_rub
        parts.append(
            f'  <line x1="{sx(0):.1f}" y1="{sy(y0):.1f}" x2="{sx(x_end):.1f}" y2="{sy(y_end):.1f}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )

    # Линия собственного сервера (останавливается на пределе мощности 1 сервера!)
    parts.append(
        f'  <line x1="{sx(0):.1f}" y1="{sy(local_fixed):.1f}" x2="{sx(cap_x):.1f}" y2="{sy(local_y_at_cap):.1f}" '
        f'stroke="#7c3aed" stroke-width="3"/>'
    )
    parts.append(
        f'  <circle cx="{sx(cap_x):.1f}" cy="{sy(local_y_at_cap):.1f}" r="5" fill="#7c3aed" stroke="#ffffff" stroke-width="1.5"/>'
    )

    # Точки пересечения в пределах графика
    intersections = local["intersections"]
    assert isinstance(intersections, dict)
    for mid, info in intersections.items():
        be_x = info.get("tasks_per_month")
        be_y = info.get("monthly_rub")
        if be_x is not None and be_y is not None and be_x <= cap_x and be_y <= y_max:
            ix, iy = sx(float(be_x)), sy(float(be_y))
            parts.append(f'  <circle cx="{ix:.1f}" cy="{iy:.1f}" r="5.5" fill="#111827" stroke="#ffffff" stroke-width="2"/>')
            lbl = f"Пересечение ({mid}): ~{int(be_x):,}/мес".replace(",", " ")
            parts.append(f'  <text x="{ix + 8:.1f}" y="{iy - 8:.1f}" font-size="11" font-weight="700" fill="#111827">{lbl}</text>')

    # Легенда справа
    leg_x = pad_l + plot_w + 18
    leg_y = pad_t + 10
    parts.append(f'  <rect x="{leg_x - 8}" y="{leg_y - 14}" width="268" height="265" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    parts.append(f'  <text x="{leg_x}" y="{leg_y + 4}" font-size="12" font-weight="700" fill="#111827">Модели и способы запуска</text>')

    cur_y = leg_y + 28
    for m in models:
        color = colors.get(m["model_id"], "#374151")
        var_rub = m["var_cost_per_solved_rub"]
        rate_txt = f"{var_rub:.3f} ₽/задачу" if var_rub is not None else "нет решённых"
        parts.append(f'  <line x1="{leg_x}" y1="{cur_y}" x2="{leg_x + 22}" y2="{cur_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'  <text x="{leg_x + 30}" y="{cur_y + 4}" font-size="11" font-weight="600" fill="#111827">{m["display_name"]}</text>')
        parts.append(f'  <text x="{leg_x + 30}" y="{cur_y + 18}" font-size="10" fill="#6b7280">перем.: {rate_txt}</text>')
        cur_y += 38

    parts.append(f'  <line x1="{leg_x}" y1="{cur_y}" x2="{leg_x + 22}" y2="{cur_y}" stroke="#7c3aed" stroke-width="3"/>')
    parts.append(f'  <text x="{leg_x + 30}" y="{cur_y + 4}" font-size="11" font-weight="600" fill="#111827">{local["display_name"]}</text>')
    parts.append(f'  <text x="{leg_x + 30}" y="{cur_y + 18}" font-size="10" fill="#6b7280">фикс.: {int(round(local_fixed)):,} ₽/мес + {local_var:.4f} ₽/зад.</text>'.replace(",", " "))

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_report_md(summary: dict[str, object]) -> str:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    usd_to_rub = float(summary["usd_to_rub"])
    expected_tasks = int(summary["expected_monthly_tasks"])
    fixed_ext = float(summary["fixed_external_services_rub_per_month"])
    models = summary["models"]
    assert isinstance(models, list)
    local = summary["local_server"]
    assert isinstance(local, dict)
    samples = summary["sample_worked_runs"]
    assert isinstance(samples, dict)

    def fmt_num(val: float | None, dec: int = 2) -> str:
        if val is None:
            return "—"
        return f"{val:,.{dec}f}".replace(",", " ")

    lines = [
        "# Отчёт по замеру экономики LLM-пайплайна (Чекпоинт 3)",
        "",
        "> Автоматически сгенерировано по обезличенному журналу `eval/cp3_runs.jsonl` скриптом `eval/cp3_analyze.py`.",
        f"> Валюта расчётов: **RUB** (курс ЦБ РФ на {summary['pricing_date']}: `{usd_to_rub} ₽/$`).",
        f"> Ожидаемый объём из Чекпоинта 1 (`README.md`): **{expected_tasks:,} решённых задач/мес** (оценка).".replace(",", " "),
        "",
        "## 1. Таблицы квантилей времени и токенов за полный запуск (замер)",
        "",
        "Метод расчёта квантилей: линейная интерполяция R-7 (`idx = q * (N - 1)`, стандарт NumPy `method='linear'`). "
        "Для строки «Всего токенов» сначала суммируются `входные + выходные` токены каждого запуска, затем вычисляются квантили.",
        "",
    ]

    for m in models:
        dq, iq, oq, tq = m["duration_q"], m["input_tokens_q"], m["output_tokens_q"], m["total_tokens_q"]
        lines.extend(
            [
                f"### `{m['model_id']}` ({m['provider']})",
                "",
                f"- Запусков всего: **{m['runs_total']}** (с измеренными значениями: **{m['runs_with_metrics']}**), "
                f"решено задач: **{m['solved_tasks']}**, неуспешных запусков: **{m['failed_tasks']}**, "
                f"LLM-вызовов всего: **{m['total_llm_calls']}** (ошибок/повторов вызовов: **{m['failed_llm_calls']}**).",
                "",
                "| Показатель за запуск | p50 | p90 | p95 |",
                "|---|---:|---:|---:|",
                f"| Время, с | {fmt_num(dq['p50'], 2)} | {fmt_num(dq['p90'], 2)} | {fmt_num(dq['p95'], 2)} |",
                f"| Входные токены | {fmt_num(iq['p50'], 1)} | {fmt_num(iq['p90'], 1)} | {fmt_num(iq['p95'], 1)} |",
                f"| Выходные токены | {fmt_num(oq['p50'], 1)} | {fmt_num(oq['p90'], 1)} | {fmt_num(oq['p95'], 1)} |",
                f"| Всего токенов | {fmt_num(tq['p50'], 1)} | {fmt_num(tq['p90'], 1)} | {fmt_num(tq['p95'], 1)} |",
                "",
            ]
        )

    lines.extend(
        [
            "**Надёжность оценки `p95` при `N = 24`:** позиция 95-го перцентиля при линейной интерполяции равна "
            "`0.95 × (24 − 1) = 21.85` (между 22-м и 23-м элементом из 24 отсортированных запусков). "
            "Таким образом, `p95` определяется фактически 1–2 самыми тяжёлыми кейсами (например, запуском с повторным вызовом JSON или длинным рассуждением) "
            "и имеет широкий доверительный интервал; для SLA пилота выборку следует расширить минимум до 100–200 запросов.",
            "",
            "## 2. Сводная таблица стоимости по API и месячного бюджета (замер + расчёт)",
            "",
            f"Фиксированные внешние сервисы (VPS приложения, лог метрик, мониторинг): **{fmt_num(fixed_ext, 0)} ₽/мес** (учтены для всех моделей API и для собственного сервера).",
            "",
            "| Модель | Запусков | Решено | Расходы на набор ($) | Расходы на набор (₽) | Перем. ₽ / решённую | Месячный бюджет при 3 000/мес (₽) | Полная стоимость 1 задачи при 3 000/мес (₽) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for m in models:
        lines.append(
            f"| `{m['model_id']}` | {m['runs_total']} | {m['solved_tasks']} | "
            f"${m['total_effective_cost_usd']:.5f} | {fmt_num(m['total_effective_cost_rub'], 2)} | "
            f"{fmt_num(m['var_cost_per_solved_rub'], 4)} | "
            f"{fmt_num(m['monthly_budget_at_expected_rub'], 2)} | "
            f"{fmt_num(m['full_cost_per_solved_at_expected_rub'], 4)} |"
        )

    lines.append(
        f"| **`{local['model_id']}` (свой сервер 1×RTX 4090)** | — | — | — | — | "
        f"{fmt_num(local['var_electricity_rub_per_solved'], 4)} | "
        f"{fmt_num(local['monthly_budget_at_expected_rub'], 2)} | "
        f"{fmt_num(local['full_cost_per_solved_at_expected_rub'], 4)} |"
    )

    # Пример ручного расчёта одного запуска по журналу
    prop_sample = samples["proprietary"]
    lines.extend(
        [
            "",
            f"## 3. Проверка расчёта одного запуска по журналу (`{prop_sample['case_id']}`, `{prop_sample['model_id']}`)",
            "",
            "| Шаг | Попытка | Время, с | Вход (всего) | Из них кэш | Выход | Тариф ($) | Итог (₽) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for st in prop_sample["steps"]:
        step_rub = float(st["tariff_cost_usd"]) * usd_to_rub
        lines.append(
            f"| `{st['step_name']}` | {st['attempt']} | {st['latency_sec']:.2f} | "
            f"{st['prompt_tokens']} | {st['cached_tokens']} | {st['completion_tokens']} | "
            f"${st['tariff_cost_usd']:.6f} | {step_rub:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Итого за запуск `{prop_sample['case_id']}`: `input={prop_sample['input_tokens']}` (включая кэш `{prop_sample['cached_tokens']}`, "
            f"некэшированный вход считается как `prompt_tokens − cached_tokens` без двойного счёта), "
            f"`output={prop_sample['output_tokens']}`, стоимость `${prop_sample['effective_cost_usd']:.6f}` "
            f"= **{prop_sample['effective_cost_usd'] * usd_to_rub:.4f} ₽**.",
            "",
            "## 4. Собственный сервер для open-source модели (`openai/gpt-oss-20b`)",
            "",
            f"- **Конфигурация:** {local['gpu_spec']}; {local['host_spec']}.",
            f"- **CAPEX / амортизация (36 мес):** {fmt_num(cfg['local_server']['capex_total_rub'], 0)} ₽ → **{fmt_num(local['amortization_rub_per_month'], 2)} ₽/мес**.",
            f"- **Колокейшн (4U, ЦОД Москвы):** **{fmt_num(local['colocation_rub_per_month'], 2)} ₽/мес**.",
            f"- **Обслуживание (DevOps/MLOps):** **{fmt_num(local['maintenance_rub_per_month'], 2)} ₽/мес**.",
            f"- **Базовое электричество простоя (с PUE 1.3):** **{fmt_num(local['idle_electricity_rub_per_month'], 2)} ₽/мес**.",
            f"- **Внешние сервисы (VPS приложения + мониторинг):** **{fmt_num(local['external_services_rub_per_month'], 2)} ₽/мес**.",
            f"- **Итого постоянные затраты:** **{fmt_num(local['total_fixed_rub_per_month'], 2)} ₽/мес**.",
            f"- **Переменные затраты (доп. электричество GPU под нагрузкой):** **{fmt_num(local['var_electricity_rub_per_solved'], 6)} ₽ / решённую задачу**.",
            f"- **Предел мощности 1 сервера** (22 раб. дня × 10 ч, утилизация 75%, пик 3×, среднее GPU-время на задачу `{local['gpu_sec_per_solved']} с` с учётом повторов): "
            f"**{fmt_num(float(local['max_solved_tasks_per_month']), 0)} решённых задач/мес**.",
            "",
            "## 5. Точки пересечения (свой сервер vs API)",
            "",
            "| Сравниваемая API-модель | Точка пересечения (задач/мес) | В пределах мощности 1 сервера? |",
            "|---|---:|---|",
        ]
    )

    for mid, info in local["intersections"].items():
        be = info.get("tasks_per_month")
        be_str = f"{int(be):,}".replace(",", " ") if be is not None else "нет пересечения"
        within = "Да" if info.get("within_single_server_capacity") else "Нет (выше предела мощности 1 сервера)"
        lines.append(f"| `{mid}` | {be_str} | {within} |")

    lines.extend(
        [
            "",
            "## 6. График",
            "",
            "![Сравнение полных расходов в месяц: API vs свой сервер](../docs/cp3-cost-comparison.svg)",
            "",
            "## 7. Воспроизведение пересчёта по журналу",
            "",
            "```bash",
            "uv run python -m eval.cp3_analyze",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    summary = analyze()
    SUMMARY_JSON_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    CHART_SVG_PATH.write_text(render_svg_chart(summary), encoding="utf-8")
    REPORT_MD_PATH.write_text(render_report_md(summary), encoding="utf-8")
    print(f"Saved {SUMMARY_JSON_PATH}, {CHART_SVG_PATH}, {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
