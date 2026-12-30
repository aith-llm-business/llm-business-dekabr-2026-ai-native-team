from __future__ import annotations

import argparse
import json
from pathlib import Path

from context_assembly import ContextAssembler, ContextRequest
from offer_pipeline import LLMClient, ModelTariff, OfferPipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "synthetic"
GOLDEN_SET_PATH = ROOT_DIR / "eval" / "golden_set.json"
CONFIG_PATH = ROOT_DIR / "eval" / "cp3_config.json"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "eval" / "cp3_runs.jsonl"


def load_tariffs(config_path: Path) -> list[ModelTariff]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    tariffs: list[ModelTariff] = []
    for item in cfg["models"]:
        tariffs.append(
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
            )
        )
    return tariffs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Прогон пайплайна Offer Copilot на всех кейсах ЧП 2 по набору моделей API (ЧП 3)."
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Опциональный список model_id для запуска (по умолчанию все модели из eval/cp3_config.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Путь к JSONL-журналу запусков.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ограничить число кейсов для отладочного прогона.",
    )
    args = parser.parse_args()

    tariffs = load_tariffs(CONFIG_PATH)
    if args.models:
        wanted = set(args.models)
        tariffs = [t for t in tariffs if t.model_id in wanted]
        if not tariffs:
            raise SystemExit(f"Не найдены модели {args.models} в {CONFIG_PATH}")

    golden = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    cases = golden["cases"][: args.limit] if args.limit else golden["cases"]

    assembler = ContextAssembler.from_data_dir(DATA_DIR, top_k=3)
    llm_client = LLMClient.from_env(ROOT_DIR)
    pipeline = OfferPipeline(assembler=assembler, llm_client=llm_client, max_attempts_per_step=2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for tariff in tariffs:
            solved_count = 0
            total_cost = 0.0
            print(f"\n=== Model: {tariff.model_id} ({len(cases)} cases) ===", flush=True)
            for idx, case in enumerate(cases, start=1):
                inp = case["input"]
                req = ContextRequest(
                    raw_quote=inp["raw_quote"],
                    source_type=inp["source_type"],
                    client_id=inp["client_id"],
                    language=inp["language"],
                    reference_date=inp["reference_date"],
                )
                trace = pipeline.run_case(
                    case_id=case["id"],
                    category=case["category"],
                    request=req,
                    tariff=tariff,
                )
                fout.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
                fout.flush()
                if trace.solved:
                    solved_count += 1
                total_cost += trace.effective_cost_usd
                print(
                    f"  [{idx:02d}/{len(cases)}] {trace.case_id} | {trace.status:6s} | "
                    f"{trace.total_duration_sec:5.2f}s | calls={trace.llm_calls} | "
                    f"in={trace.input_tokens} out={trace.output_tokens} | "
                    f"${trace.effective_cost_usd:.6f} | {trace.solve_reason}",
                    flush=True,
                )
            print(
                f"--- Done {tariff.model_id}: solved {solved_count}/{len(cases)}, "
                f"total=${total_cost:.5f} ---",
                flush=True,
            )


if __name__ == "__main__":
    main()
