from __future__ import annotations

import argparse
import json
from pathlib import Path

from .assembler import ContextAssembler
from .models import ContextRequest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Демонстрация сборки контекста для LLM в Offer Copilot (Чекпоинт 2)."
    )
    parser.add_argument(
        "--quote",
        default=(
            "Hotel Lumière Paris | 12.12.2026-15.12.2026 (3 nights) | DLX DBL BB | "
            "Net 450 EUR/night | CXL FREE BEFORE 10DEC 18:00 LOCAL | Excl. City tax"
        ),
        help="Сырой текст выдачи поставщика (синтетика).",
    )
    parser.add_argument(
        "--source-type",
        choices=("gds", "email", "screenshot"),
        default="gds",
    )
    parser.add_argument("--client-id", default="CL-101")
    parser.add_argument("--language", choices=("ru", "en"), default=None)
    parser.add_argument("--reference-date", default="2026-12-17")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "synthetic",
    )
    args = parser.parse_args()

    assembler = ContextAssembler.from_data_dir(args.data_dir, top_k=args.top_k)
    request = ContextRequest(
        raw_quote=args.quote,
        source_type=args.source_type,
        client_id=args.client_id,
        language=args.language,
        reference_date=args.reference_date,
    )
    result = assembler.assemble(request)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
