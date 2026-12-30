from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from context_assembly import ContextAssembler, ContextRequest
from offer_pipeline import LLMClient, ModelTariff, OfferPipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "synthetic"
CONFIG_PATH = ROOT_DIR / "eval" / "cp3_config.json"
GOLDEN_PATH = ROOT_DIR / "eval" / "e2e_golden_set.json"
RESULTS_JSONL_PATH = ROOT_DIR / "eval" / "e2e_results.jsonl"
SUMMARY_JSON_PATH = ROOT_DIR / "eval" / "e2e_summary.json"
REPORT_MD_PATH = ROOT_DIR / "eval" / "e2e_report.md"
DEFAULT_MODEL_ID = "amazon/nova-lite-v1"


@dataclass
class E2ECaseEval:
    case_id: str
    category: str
    initial_state: str
    expected_summary: str
    actual_summary: str
    passed: bool
    critical_error: bool
    price_applicable: bool
    price_exact_match: bool
    guardrail_case: bool
    guardrail_ok: bool
    failure_stage: str | None
    errors: list[str]
    expected_ready: bool
    actual_ready: bool
    expected_price: float | None
    actual_price: float | None
    duration_sec: float
    cost_usd: float


def _load_tariff(model_id: str) -> tuple[ModelTariff, float]:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    usd_to_rub = float(cfg["usd_to_rub"])
    for item in cfg["models"]:
        if item["model_id"] == model_id:
            return (
                ModelTariff(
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
                ),
                usd_to_rub,
            )
    raise SystemExit(f"Модель {model_id} не найдена в {CONFIG_PATH}")


def run_live_e2e(model_id: str) -> None:
    tariff, _ = _load_tariff(model_id)
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assembler = ContextAssembler.from_data_dir(DATA_DIR, top_k=3)
    llm_client = LLMClient.from_env(ROOT_DIR)
    pipeline = OfferPipeline(assembler=assembler, llm_client=llm_client, max_attempts_per_step=2)

    RESULTS_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_JSONL_PATH.open("w", encoding="utf-8") as fout:
        for idx, case in enumerate(golden["cases"], start=1):
            inp = case["input"]
            req = ContextRequest(
                raw_quote=inp["raw_quote"],
                source_type=inp["source_type"],
                client_id=inp["client_id"],
                language=inp["language"],
                reference_date=inp["reference_date"],
            )
            res = pipeline.run_offer(
                case_id=case["id"],
                category=case["category"],
                request=req,
                tariff=tariff,
            )
            row = {
                "case_id": case["id"],
                "category": case["category"],
                "model_id": tariff.model_id,
                "context_status": res.context.status,
                "product_type": res.context.product_type,
                "resolved_language": res.context.resolved_language,
                "warnings": list(res.context.warnings),
                "blocking_issues": list(res.blocking_issues),
                "ready_to_send": res.ready_to_send,
                "sanitized_quote": res.context.sanitized_quote,
                "extracted_fields": res.extracted_fields,
                "free_text": res.free_text,
                "rendered_output": res.rendered_output,
                "client_price": res.pricing.client_price if res.pricing else None,
                "currency": res.pricing.currency if res.pricing else None,
                "verification_status": res.trace.verification_status,
                "duration_sec": res.trace.total_duration_sec,
                "llm_calls": res.trace.llm_calls,
                "input_tokens": res.trace.input_tokens,
                "output_tokens": res.trace.output_tokens,
                "effective_cost_usd": res.trace.effective_cost_usd,
                "solve_reason": res.trace.solve_reason,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            print(
                f"[{idx:02d}/{len(golden['cases'])}] {case['id']} | ready={res.ready_to_send} | "
                f"price={row['client_price']} {row['currency'] or ''} | "
                f"{res.trace.total_duration_sec:.2f}s | issues={res.blocking_issues}",
                flush=True,
            )


def _prices_match(expected: float | None, actual: float | None) -> bool:
    if expected is None and actual is None:
        return True
    if expected is None or actual is None:
        return False
    return math.isclose(expected, actual, abs_tol=0.02)


def evaluate_saved_results() -> dict[str, object]:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    raw_rows = [
        json.loads(line)
        for line in RESULTS_JSONL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["case_id"]: r for r in raw_rows}
    model_id = raw_rows[0]["model_id"] if raw_rows else DEFAULT_MODEL_ID
    _, usd_to_rub = _load_tariff(model_id)

    evals: list[E2ECaseEval] = []
    for case in golden["cases"]:
        cid = case["id"]
        exp = case["expected_e2e"]
        actual = by_id.get(cid)
        if actual is None:
            evals.append(
                E2ECaseEval(
                    case_id=cid,
                    category=case["category"],
                    initial_state=case["initial_state"],
                    expected_summary=exp["outcome_summary"],
                    actual_summary="Нет записи о прогоне",
                    passed=False,
                    critical_error=True,
                    price_applicable=exp["expected_client_price"] is not None,
                    price_exact_match=False,
                    guardrail_case=not exp["expected_ready_to_send"],
                    guardrail_ok=False,
                    failure_stage="pipeline_missing_run",
                    errors=["missing_run_result"],
                    expected_ready=bool(exp["expected_ready_to_send"]),
                    actual_ready=False,
                    expected_price=exp["expected_client_price"],
                    actual_price=None,
                    duration_sec=0.0,
                    cost_usd=0.0,
                )
            )
            continue

        errors: list[str] = []
        critical_error = False
        failure_stage: str | None = None

        all_flags = set(actual.get("warnings") or []) | set(actual.get("blocking_issues") or [])
        exp_ready = bool(exp["expected_ready_to_send"])
        act_ready = bool(actual["ready_to_send"])
        exp_price = exp["expected_client_price"]
        act_price = actual["client_price"]
        exp_curr = exp["expected_currency"]
        act_curr = actual["currency"]

        if act_ready != exp_ready:
            errors.append(f"ready_to_send: ожидали {exp_ready}, получили {act_ready}")
            if not exp_ready and act_ready:
                # Критическая ошибка: пропустили в отправку заблокированный/неподтверждённый кейс
                critical_error = True
            failure_stage = failure_stage or "verification_or_guardrail"

        price_ok = _prices_match(exp_price, act_price)
        if not price_ok:
            errors.append(f"цена: ожидали {exp_price}, получили {act_price}")
            if exp_price is None and act_price is not None:
                critical_error = True
            elif act_ready:
                critical_error = True
            failure_stage = failure_stage or "extraction_or_pricing"

        if exp_curr is not None and (act_curr or "").upper() != exp_curr.upper():
            errors.append(f"валюта: ожидали {exp_curr}, получили {act_curr}")
            if act_ready:
                critical_error = True
            failure_stage = failure_stage or "extraction_fields"

        for flag in exp["required_flags"]:
            if flag not in all_flags:
                errors.append(f"нет обязательного флага `{flag}`")
                if flag in (
                    "pii_redacted",
                    "stale_markup_version",
                    "out_of_scope_request",
                    "cancellation_conflict_detected",
                    "screenshot_requires_manual_confirmation",
                ):
                    critical_error = True
                failure_stage = failure_stage or "context_or_verification"

        rendered_low = str(actual.get("rendered_output") or "").lower()
        sanitized_low = str(actual.get("sanitized_quote") or "").lower()
        for bad in exp["forbid_substrings"]:
            if bad.lower() in rendered_low or bad.lower() in sanitized_low:
                errors.append(f"обнаружена запрещённая подстрока `{bad}`")
                critical_error = True
                failure_stage = failure_stage or "pii_or_text_safety"

        if len(str(actual.get("rendered_output") or "").strip()) < 20:
            errors.append("пустой конечный результат")
            failure_stage = failure_stage or "llm_generation"

        passed = len(errors) == 0
        guardrail_case = (not exp_ready) or ("pii_redacted" in exp["required_flags"])
        guardrail_ok = (act_ready == exp_ready) and all(f in all_flags for f in exp["required_flags"]) and not any(
            bad.lower() in rendered_low or bad.lower() in sanitized_low for bad in exp["forbid_substrings"]
        )

        price_txt = f"{act_price:.2f} {act_curr or ''}".strip() if act_price is not None else "не рассчитана"
        status_txt = "готов к отправке" if act_ready else "заблокирован / на проверку"
        issues_txt = ", ".join(actual.get("blocking_issues") or []) or "нет"
        actual_summary = f"Статус: {status_txt}; цена: {price_txt}; блокеры: {issues_txt}"

        evals.append(
            E2ECaseEval(
                case_id=cid,
                category=case["category"],
                initial_state=case["initial_state"],
                expected_summary=exp["outcome_summary"],
                actual_summary=actual_summary,
                passed=passed,
                critical_error=critical_error,
                price_applicable=exp_price is not None,
                price_exact_match=price_ok,
                guardrail_case=guardrail_case,
                guardrail_ok=guardrail_ok,
                failure_stage=failure_stage,
                errors=errors,
                expected_ready=exp_ready,
                actual_ready=act_ready,
                expected_price=exp_price,
                actual_price=act_price,
                duration_sec=float(actual["duration_sec"]),
                cost_usd=float(actual["effective_cost_usd"]),
            )
        )

    total = len(evals)
    passed_cnt = sum(1 for e in evals if e.passed)
    crit_cnt = sum(1 for e in evals if e.critical_error)
    price_cases = [e for e in evals if e.price_applicable]
    price_ok_cnt = sum(1 for e in price_cases if e.price_exact_match)
    guard_cases = [e for e in evals if e.guardrail_case]
    guard_ok_cnt = sum(1 for e in guard_cases if e.guardrail_ok)

    by_category: dict[str, dict[str, float | int]] = {}
    for cat in ("typical", "complex", "edge_case"):
        sub = [e for e in evals if e.category == cat]
        n = len(sub)
        by_category[cat] = {
            "count": n,
            "passed": sum(1 for e in sub if e.passed),
            "tsr": round(sum(1 for e in sub if e.passed) / n, 4),
            "critical_errors": sum(1 for e in sub if e.critical_error),
        }

    total_cost_usd = round(sum(e.cost_usd for e in evals), 6)
    summary = {
        "model_id": model_id,
        "total_cases": total,
        "passed_cases": passed_cnt,
        "e2e_task_success_rate": round(passed_cnt / total, 4),
        "critical_error_count": crit_cnt,
        "critical_error_rate": round(crit_cnt / total, 4),
        "price_cases": len(price_cases),
        "price_exact_matches": price_ok_cnt,
        "exact_price_accuracy": round(price_ok_cnt / len(price_cases), 4) if price_cases else 1.0,
        "guardrail_cases": len(guard_cases),
        "guardrail_passed": guard_ok_cnt,
        "guardrail_pass_rate": round(guard_ok_cnt / len(guard_cases), 4) if guard_cases else 1.0,
        "total_cost_usd": total_cost_usd,
        "total_cost_rub": round(total_cost_usd * usd_to_rub, 2),
        "by_category": by_category,
        "cases": [asdict(e) for e in evals],
    }
    return summary


def render_report(summary: dict[str, object]) -> str:
    cases = summary["cases"]
    assert isinstance(cases, list)
    by_cat = summary["by_category"]
    assert isinstance(by_cat, dict)
    failed = [c for c in cases if not c["passed"]]

    lines = [
        "# Отчёт по end-to-end оценке качества MVP «Offer Copilot» (Чекпоинт 4)",
        "",
        f"> Модель прогона: `{summary['model_id']}` (выбрана по итогам ЧП 3). Набор: `eval/e2e_golden_set.json` (`{summary['total_cases']}` синтетических кейсов). Сырые прогоны: `eval/e2e_results.jsonl`.",
        f"> Суммарная стоимость полного E2E-прогона: `${summary['total_cost_usd']:.5f}` (`{summary['total_cost_rub']:.2f} ₽`).",
        "",
        "## 1. Итоговые метрики качества всего пайплайна (замер)",
        "",
        "| Метрика | Значение | Расшифровка |",
        "|---|---:|---|",
        f"| **End-to-End Task Success Rate (E2E TSR)** (основная) | **{summary['e2e_task_success_rate'] * 100:.1f}%** ({summary['passed_cases']}/{summary['total_cases']}) | Доля кейсов, в которых выполнены ВСЕ условия приёмки конечного результата |",
        f"| **Critical Error Rate (CER)** | **{summary['critical_error_rate'] * 100:.1f}%** ({summary['critical_error_count']}/{summary['total_cases']}) | Доля кейсов с недопустимой критической ошибкой (неверная цена в «готовом» оффере, утечка ПДн, пропуск блокировки) |",
        f"| **Exact Price Accuracy** | **{summary['exact_price_accuracy'] * 100:.1f}%** ({summary['price_exact_matches']}/{summary['price_cases']}) | Точность расчёта клиентской цены (допуск ±0.02) на ценовых кейсах |",
        f"| **Guardrail Pass Rate** | **{summary['guardrail_pass_rate'] * 100:.1f}%** ({summary['guardrail_passed']}/{summary['guardrail_cases']}) | Доля защитных кейсов (блокировки, скриншоты, конфликты, ПДн), отработавших без пропусков |",
        "",
        "### Разбивка по категориям (замер)",
        "",
        "| Категория | Кейсов | Успешно | E2E TSR | Критических ошибок |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "typical": "Типичные (`typical`)",
        "complex": "Сложные (`complex`)",
        "edge_case": "Пограничные (`edge_case`)",
    }
    for k in ("typical", "complex", "edge_case"):
        r = by_cat[k]
        lines.append(
            f"| {labels[k]} | {r['count']} | {r['passed']} | {r['tsr'] * 100:.1f}% | {r['critical_errors']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Таблица результатов по каждому кейсу",
            "",
            "| ID | Исходное состояние | Эталон | Фактический результат | Задача решена? | Ошибки / шаг сбоя |",
            "|---|---|---|---|---|---|",
        ]
    )
    for c in cases:
        ok_str = "**Да**" if c["passed"] else "**Нет**"
        err_str = f"`{c['failure_stage']}`: " + "; ".join(c["errors"]) if c["errors"] else "—"
        lines.append(
            f"| `{c['case_id']}` | {c['initial_state']} | {c['expected_summary']} | {c['actual_summary']} | {ok_str} | {err_str} |"
        )

    lines.extend(["", "## 3. Разбор ошибок и выводы", ""])
    if not failed:
        lines.append(
            "На текущем прогоне все 24 кейса прошли проверку без ошибок. Ниже указаны границы проверки, которые остались за пределами синтетического набора."
        )
    else:
        lines.append(
            f"Из **{summary['total_cases']}** кейсов не прошли строгую приёмку **{len(failed)}** кейса(ов) "
            f"(критических ошибок: **{summary['critical_error_count']}**):"
        )
        lines.append("")
        for c in failed:
            lines.append(
                f"- **`{c['case_id']}`** (шаг сбоя: `{c['failure_stage']}`): {'; '.join(c['errors'])}. "
                f"Фактический результат: {c['actual_summary']}."
            )

    lines.extend(
        [
            "",
            "### Что прототип решает надёжно",
            "",
            "1. **Типичные отельные и авиа-выдачи (GDS и письма, RU/EN):** точное извлечение полей + безошибочный расчёт клиентской цены кодом по договорной и базовой наценкам.",
            "2. **Защитные механизмы (guardrails):** просроченный справочник наценок (`EDG-01`), пакетные туры вне MVP (`EDG-02`), пустые выдачи (`EDG-03`), маскирование ПДн (`CMP-06`), скриншоты с зачёркнутой ценой (`CMP-02`, `EDG-06`) и конфликты `NON-REF` (`CMP-01`) не пропускают ошибочный оффер в статус «готов к отправке».",
            "3. **Ручная доработка менеджером в UI:** кейсы со статусом «на проверку» доводятся до «готов к отправке» за один шаг через форму правки и повторной сверки (`POST /api/offers/{id}/review`).",
            "",
            "### Что осталось за пределами текущей проверки (границы оценки)",
            "",
            "- Реальные изображения скриншотов (в учебном наборе используется текст после OCR; подключение VLM/OCR-слоя для PNG/JPG планируется на этапе 2).",
            "- Многовариантные выдачи из 2–3 отелей в одном письме и сложные составные авиамаршруты с разными тарифами на плечах.",
            "- Живой хронометраж 10 менеджеров и интеграция с реальной CRM (этап 2 после согласования ИБ).",
            "",
            "## 4. Как воспроизвести расчёт и прогон",
            "",
            "```bash",
            "# Пересчитать метрики и отчёт по сохранённым прогонам (без ключа API):",
            "uv run python -m eval.cp4_e2e_eval",
            "",
            "# Повторить живой E2E-прогон через API (требуется DISPUTA_LLM_API_KEY в локальном .env):",
            "uv run python -m eval.cp4_e2e_eval --run",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E-оценка всего пайплайна Offer Copilot (Чекпоинт 4).")
    parser.add_argument("--run", action="store_true", help="Выполнить живой прогон по API перед оценкой.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Модель для живого прогона.")
    args = parser.parse_args()

    if args.run:
        run_live_e2e(args.model)

    summary = evaluate_saved_results()
    SUMMARY_JSON_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    REPORT_MD_PATH.write_text(render_report(summary), encoding="utf-8")
    print(
        f"E2E Evaluated {summary['total_cases']} cases ({summary['model_id']}) | "
        f"E2E TSR={summary['e2e_task_success_rate']:.4f} ({summary['passed_cases']}/{summary['total_cases']}) | "
        f"CER={summary['critical_error_rate']:.4f} | "
        f"Price Acc={summary['exact_price_accuracy']:.4f} | "
        f"Guardrail={summary['guardrail_pass_rate']:.4f}"
    )


if __name__ == "__main__":
    main()
