from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from context_assembly import ContextAssembler, ContextRequest

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "synthetic"
GOLDEN_SET_PATH = ROOT_DIR / "eval" / "golden_set.json"
RESULTS_JSON_PATH = ROOT_DIR / "eval" / "results.json"
REPORT_MD_PATH = ROOT_DIR / "eval" / "report.md"


@dataclass
class CaseEvalResult:
    case_id: str
    category: str
    title: str
    recall_at_3: float
    hit_at_3: float
    structured_ok: bool
    warnings_ok: bool
    overall_pass: bool
    expected_chunks: list[str]
    retrieved_chunks: list[str]
    missed_chunks: list[str]
    structured_errors: list[str]
    expected_status: str
    actual_status: str
    expected_warnings: list[str]
    actual_warnings: list[str]


def _float_equal(a: float | None, b: float | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)


def evaluate_golden_set(top_k: int = 3) -> dict[str, object]:
    payload = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    assembler = ContextAssembler.from_data_dir(DATA_DIR, top_k=top_k)

    results: list[CaseEvalResult] = []
    for case in payload["cases"]:
        inp = case["input"]
        exp = case["expected"]
        req = ContextRequest(
            raw_quote=inp["raw_quote"],
            source_type=inp["source_type"],
            client_id=inp["client_id"],
            language=inp["language"],
            reference_date=inp["reference_date"],
        )
        ctx = assembler.assemble(req)

        retrieved_ids = [chunk.chunk_id for chunk in ctx.kb_chunks]
        required_chunks: list[str] = list(exp["required_kb_chunks"])
        matched_chunks = [cid for cid in required_chunks if cid in retrieved_ids]
        missed_chunks = [cid for cid in required_chunks if cid not in retrieved_ids]

        recall_at_k = len(matched_chunks) / len(required_chunks) if required_chunks else 1.0
        hit_at_k = 1.0 if matched_chunks or not required_chunks else 0.0

        structured_errors: list[str] = []
        if ctx.status != exp["status"]:
            structured_errors.append(f"status: expected {exp['status']}, got {ctx.status}")
        if ctx.product_type != exp["product_type"]:
            structured_errors.append(
                f"product_type: expected {exp['product_type']}, got {ctx.product_type}"
            )
        if ctx.markup.source != exp["markup_source"]:
            structured_errors.append(
                f"markup_source: expected {exp['markup_source']}, got {ctx.markup.source}"
            )
        if not _float_equal(ctx.markup.percent, exp["markup_percent"]):
            structured_errors.append(
                f"markup_percent: expected {exp['markup_percent']}, got {ctx.markup.percent}"
            )
        for tz in exp["required_timezones"]:
            if tz not in ctx.geo.timezones:
                structured_errors.append(f"missing timezone: {tz} (got {ctx.geo.timezones})")

        expected_warnings: list[str] = list(exp["required_warnings"])
        missing_warnings = [w for w in expected_warnings if w not in ctx.warnings]
        if missing_warnings:
            structured_errors.append(f"missing warnings: {missing_warnings}")

        structured_ok = len(structured_errors) == 0
        warnings_ok = len(missing_warnings) == 0
        overall_pass = structured_ok and math.isclose(recall_at_k, 1.0)

        results.append(
            CaseEvalResult(
                case_id=case["id"],
                category=case["category"],
                title=case["title"],
                recall_at_3=round(recall_at_k, 4),
                hit_at_3=hit_at_k,
                structured_ok=structured_ok,
                warnings_ok=warnings_ok,
                overall_pass=overall_pass,
                expected_chunks=required_chunks,
                retrieved_chunks=retrieved_ids,
                missed_chunks=missed_chunks,
                structured_errors=structured_errors,
                expected_status=exp["status"],
                actual_status=ctx.status,
                expected_warnings=expected_warnings,
                actual_warnings=list(ctx.warnings),
            )
        )

    total = len(results)
    mean_recall_at_3 = sum(r.recall_at_3 for r in results) / total
    hit_rate_at_3 = sum(r.hit_at_3 for r in results) / total
    structured_acc = sum(1 for r in results if r.structured_ok) / total
    overall_pass_rate = sum(1 for r in results if r.overall_pass) / total

    by_category: dict[str, dict[str, float | int]] = {}
    for category in ("typical", "complex", "edge_case"):
        subset = [r for r in results if r.category == category]
        n = len(subset)
        by_category[category] = {
            "count": n,
            "mean_recall_at_3": round(sum(r.recall_at_3 for r in subset) / n, 4),
            "hit_rate_at_3": round(sum(r.hit_at_3 for r in subset) / n, 4),
            "structured_accuracy": round(sum(1 for r in subset if r.structured_ok) / n, 4),
            "overall_pass_rate": round(sum(1 for r in subset if r.overall_pass) / n, 4),
        }

    summary = {
        "top_k": top_k,
        "total_cases": total,
        "mean_recall_at_3": round(mean_recall_at_3, 4),
        "hit_rate_at_3": round(hit_rate_at_3, 4),
        "structured_context_accuracy": round(structured_acc, 4),
        "edge_case_guardrail_accuracy": by_category["edge_case"]["structured_accuracy"],
        "overall_pass_rate": round(overall_pass_rate, 4),
        "by_category": by_category,
        "cases": [asdict(r) for r in results],
    }
    return summary


def render_markdown_report(summary: dict[str, object]) -> str:
    by_cat = summary["by_category"]
    assert isinstance(by_cat, dict)
    cases = summary["cases"]
    assert isinstance(cases, list)

    failed_cases = [c for c in cases if not c["overall_pass"]]

    lines = [
        "# Отчёт по замеру качества сборки контекста (Чекпоинт 2)",
        "",
        "> Все цифры ниже — **замер** на синтетическом тестовом наборе `eval/golden_set.json` (`24` кейса, `top_k = 3`).",
        "",
        "## Итоговые метрики (замер)",
        "",
        "| Метрика | Значение | Что показывает |",
        "|---|---:|---|",
        f"| **Mean Recall@3** (основная метрика RAG) | **{summary['mean_recall_at_3'] * 100:.1f}%** ({summary['mean_recall_at_3']:.4f}) | Какую долю всех обязательных чанков базы знаний компонент нашёл в top-3 |",
        f"| **Hit Rate@3** | **{summary['hit_rate_at_3'] * 100:.1f}%** ({summary['hit_rate_at_3']:.4f}) | Доля кейсов, где хотя бы один нужный чанк попал в top-3 |",
        f"| **Structured Context Accuracy** | **{summary['structured_context_accuracy'] * 100:.1f}%** ({summary['structured_context_accuracy']:.4f}) | Доля кейсов с полностью верными наценкой, типом продукта, таймзоной, статусом и предупреждениями |",
        f"| **Edge-Case Guardrail Accuracy** | **{summary['edge_case_guardrail_accuracy'] * 100:.1f}%** ({summary['edge_case_guardrail_accuracy']:.4f}) | Доля пограничных кейсов, где сработали все нужные блокировки и флаги |",
        f"| **Strict End-to-End Context Pass** | **{summary['overall_pass_rate'] * 100:.1f}%** ({sum(1 for c in cases if c['overall_pass'])}/{summary['total_cases']}) | Кейсы, где одновременно Recall@3 = 1.0 и Structured Context Accuracy = 1.0 |",
        "",
        "## Разбивка по категориям (замер)",
        "",
        "| Категория | Кейсов | Mean Recall@3 | Hit Rate@3 | Structured Acc | Strict Pass |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    cat_labels = {
        "typical": "Типичные (`typical`)",
        "complex": "Сложные (`complex`)",
        "edge_case": "Пограничные (`edge_case`)",
    }
    for cat_key in ("typical", "complex", "edge_case"):
        row = by_cat[cat_key]
        lines.append(
            f"| {cat_labels[cat_key]} | {row['count']} | "
            f"{row['mean_recall_at_3'] * 100:.1f}% | {row['hit_rate_at_3'] * 100:.1f}% | "
            f"{row['structured_accuracy'] * 100:.1f}% | {row['overall_pass_rate'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Фактические результаты по каждому кейсу",
            "",
            "| ID | Категория | Статус (ожид. / факт) | Recall@3 | Struct | Эталонные чанки | Найденные top-3 | Пропуски / ошибки |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )

    for c in cases:
        issues: list[str] = []
        if c["missed_chunks"]:
            issues.append("пропущены чанки: " + ", ".join(c["missed_chunks"]))
        if c["structured_errors"]:
            issues.extend(c["structured_errors"])
        issue_str = "; ".join(issues) if issues else "—"
        struct_mark = "OK" if c["structured_ok"] else "FAIL"
        lines.append(
            f"| `{c['case_id']}` | `{c['category']}` | `{c['expected_status']}` / `{c['actual_status']}` | "
            f"{c['recall_at_3']:.2f} | {struct_mark} | "
            f"`{', '.join(c['expected_chunks'])}` | `{', '.join(c['retrieved_chunks'])}` | {issue_str} |"
        )

    lines.extend(["", "## Разбор обнаруженных ошибок и выводы", ""])
    if not failed_cases:
        lines.append("На текущем прогоне ошибок не выявлено.")
    else:
        lines.append(
            f"Из {summary['total_cases']} кейсов строгое прохождение не достигнуто в **{len(failed_cases)}** кейсах:"
        )
        lines.append("")
        for c in failed_cases:
            lines.append(f"- **`{c['case_id']}` ({c['title']})**:")
            if c["missed_chunks"]:
                lines.append(
                    f"  - Пропущены чанки в top-3: `{', '.join(c['missed_chunks'])}` "
                    f"(найдены: `{', '.join(c['retrieved_chunks'])}`)."
                )
            if c["structured_errors"]:
                lines.append(f"  - Структурные расхождения: {'; '.join(c['structured_errors'])}.")

    lines.extend(
        [
            "",
            "### Ключевые выводы",
            "",
            "1. **Детерминированный слой (справочники + guardrails)** надёжно закрывает критические требования из `AGENTS.md`: просроченная версия справочника наценок, пакетные туры вне скоупа, пустые выдачи, ПДн и скриншоты обрабатываются стабильно и предсказуемо.",
            "2. **Полнотекстовый BM25 хорошо работает на выдачах с доменными терминами и GDS-кодами** (`BB`, `RO`, `CXL`, `NON-REF`, `0PC`, `City tax`), но теряет полноту на сильно перефразированных письмах без точных кодов или когда в одном запросе одновременно конкурируют 3+ темы (например, скриншот + локальный налог + отмена + EN-формат).",
            "3. **План улучшения на следующих этапах (ЧП 3+):** добавить гибридный поиск (BM25 + векторные эмбеддинги, например `text-embedding-3-small` через шлюз курса) и расширить словари синонимов/перефразировок в ретривере, чтобы закрыть семантический разрыв на неформальных письмах поставщиков.",
            "",
            "## Как воспроизвести замер",
            "",
            "```bash",
            "uv run pytest",
            "uv run python -m eval.run_eval",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    summary = evaluate_golden_set(top_k=3)
    RESULTS_JSON_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    REPORT_MD_PATH.write_text(render_markdown_report(summary), encoding="utf-8")
    print(
        f"Evaluated {summary['total_cases']} cases | "
        f"Mean Recall@3={summary['mean_recall_at_3']:.4f} | "
        f"Hit Rate@3={summary['hit_rate_at_3']:.4f} | "
        f"Structured Acc={summary['structured_context_accuracy']:.4f} | "
        f"Strict Pass={summary['overall_pass_rate']:.4f}"
    )


if __name__ == "__main__":
    main()
