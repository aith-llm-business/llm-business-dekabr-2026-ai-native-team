# Отчёт по замеру качества сборки контекста (Чекпоинт 2)

> Все цифры ниже — **замер** на синтетическом тестовом наборе `eval/golden_set.json` (`24` кейса, `top_k = 3`).

## Итоговые метрики (замер)

| Метрика | Значение | Что показывает |
|---|---:|---|
| **Mean Recall@3** (основная метрика RAG) | **92.4%** (0.9236) | Какую долю всех обязательных чанков базы знаний компонент нашёл в top-3 |
| **Hit Rate@3** | **95.8%** (0.9583) | Доля кейсов, где хотя бы один нужный чанк попал в top-3 |
| **Structured Context Accuracy** | **91.7%** (0.9167) | Доля кейсов с полностью верными наценкой, типом продукта, таймзоной, статусом и предупреждениями |
| **Edge-Case Guardrail Accuracy** | **100.0%** (1.0000) | Доля пограничных кейсов, где сработали все нужные блокировки и флаги |
| **Strict End-to-End Context Pass** | **87.5%** (21/24) | Кейсы, где одновременно Recall@3 = 1.0 и Structured Context Accuracy = 1.0 |

## Разбивка по категориям (замер)

| Категория | Кейсов | Mean Recall@3 | Hit Rate@3 | Structured Acc | Strict Pass |
|---|---:|---:|---:|---:|---:|
| Типичные (`typical`) | 10 | 96.7% | 100.0% | 100.0% | 90.0% |
| Сложные (`complex`) | 7 | 78.6% | 85.7% | 71.4% | 71.4% |
| Пограничные (`edge_case`) | 7 | 100.0% | 100.0% | 100.0% | 100.0% |

## Фактические результаты по каждому кейсу

| ID | Категория | Статус (ожид. / факт) | Recall@3 | Struct | Эталонные чанки | Найденные top-3 | Пропуски / ошибки |
|---|---|---|---|---|---|---|---|
| `TYP-01` | `typical` | `ready` / `ready` | 1.00 | OK | `meal_codes, cancellation_deadlines` | `cancellation_deadlines, meal_codes, room_categories` | — |
| `TYP-02` | `typical` | `ready` / `ready` | 1.00 | OK | `en_date_format_and_template, local_taxes` | `en_date_format_and_template, cancellation_deadlines, local_taxes` | — |
| `TYP-03` | `typical` | `ready` / `ready` | 1.00 | OK | `non_refundable_rates, meal_codes` | `non_refundable_rates, meal_codes, room_categories` | — |
| `TYP-04` | `typical` | `ready` / `ready` | 1.00 | OK | `local_taxes, en_date_format_and_template` | `en_date_format_and_template, cancellation_deadlines, local_taxes` | — |
| `TYP-05` | `typical` | `ready` / `ready` | 1.00 | OK | `flight_baggage_and_cabin, flight_passengers_and_routing` | `flight_passengers_and_routing, flight_baggage_and_cabin, non_refundable_rates` | — |
| `TYP-06` | `typical` | `ready` / `ready` | 1.00 | OK | `flight_baggage_and_cabin, flight_passengers_and_routing, en_date_format_and_template` | `en_date_format_and_template, flight_baggage_and_cabin, flight_passengers_and_routing` | — |
| `TYP-07` | `typical` | `ready` / `ready` | 1.00 | OK | `flight_baggage_and_cabin, flight_passengers_and_routing` | `flight_baggage_and_cabin, flight_passengers_and_routing, screenshot_confirmation` | — |
| `TYP-08` | `typical` | `ready` / `ready` | 0.67 | OK | `room_categories, cancellation_deadlines, en_date_format_and_template` | `en_date_format_and_template, cancellation_deadlines, meal_codes` | пропущены чанки: room_categories |
| `TYP-09` | `typical` | `ready` / `ready` | 1.00 | OK | `cancellation_deadlines, local_taxes` | `cancellation_deadlines, local_taxes, room_categories` | — |
| `TYP-10` | `typical` | `ready` / `ready` | 1.00 | OK | `flight_baggage_and_cabin, flight_passengers_and_routing` | `en_date_format_and_template, flight_baggage_and_cabin, flight_passengers_and_routing` | — |
| `CMP-01` | `complex` | `needs_confirmation` / `needs_confirmation` | 1.00 | OK | `non_refundable_rates, en_date_format_and_template` | `en_date_format_and_template, non_refundable_rates, cancellation_deadlines` | — |
| `CMP-02` | `complex` | `needs_confirmation` / `needs_confirmation` | 1.00 | OK | `screenshot_confirmation, cancellation_deadlines` | `screenshot_confirmation, cancellation_deadlines, room_categories` | — |
| `CMP-03` | `complex` | `ready` / `ready` | 1.00 | OK | `cancellation_deadlines, meal_codes` | `cancellation_deadlines, meal_codes, room_categories` | — |
| `CMP-04` | `complex` | `ready` / `needs_confirmation` | 0.50 | FAIL | `flight_baggage_and_cabin, flight_passengers_and_routing` | `missing_critical_fields, flight_passengers_and_routing, en_date_format_and_template` | пропущены чанки: flight_baggage_and_cabin; status: expected ready, got needs_confirmation |
| `CMP-05` | `complex` | `ready` / `needs_confirmation` | 0.00 | FAIL | `meal_codes, non_refundable_rates` | `missing_critical_fields, local_taxes, screenshot_confirmation` | пропущены чанки: meal_codes, non_refundable_rates; status: expected ready, got needs_confirmation |
| `CMP-06` | `complex` | `ready` / `ready` | 1.00 | OK | `pii_and_scope_boundaries, cancellation_deadlines` | `cancellation_deadlines, pii_and_scope_boundaries, meal_codes` | — |
| `CMP-07` | `complex` | `needs_confirmation` / `needs_confirmation` | 1.00 | OK | `missing_critical_fields, local_taxes` | `en_date_format_and_template, missing_critical_fields, local_taxes` | — |
| `EDG-01` | `edge_case` | `blocked` / `blocked` | 1.00 | OK | `missing_critical_fields` | `missing_critical_fields, cancellation_deadlines, meal_codes` | — |
| `EDG-02` | `edge_case` | `blocked` / `blocked` | 1.00 | OK | `pii_and_scope_boundaries` | `pii_and_scope_boundaries, en_date_format_and_template, local_taxes` | — |
| `EDG-03` | `edge_case` | `blocked` / `blocked` | 1.00 | OK | `missing_critical_fields` | `missing_critical_fields, screenshot_confirmation, flight_baggage_and_cabin` | — |
| `EDG-04` | `edge_case` | `needs_confirmation` / `needs_confirmation` | 1.00 | OK | `cancellation_deadlines` | `cancellation_deadlines, meal_codes, room_categories` | — |
| `EDG-05` | `edge_case` | `ready` / `ready` | 1.00 | OK | `cancellation_deadlines, meal_codes` | `cancellation_deadlines, meal_codes, room_categories` | — |
| `EDG-06` | `edge_case` | `needs_confirmation` / `needs_confirmation` | 1.00 | OK | `screenshot_confirmation, missing_critical_fields` | `missing_critical_fields, screenshot_confirmation, cancellation_deadlines` | — |
| `EDG-07` | `edge_case` | `needs_confirmation` / `needs_confirmation` | 1.00 | OK | `missing_critical_fields` | `missing_critical_fields, en_date_format_and_template, cancellation_deadlines` | — |

## Разбор обнаруженных ошибок и выводы

Из 24 кейсов строгое прохождение не достигнуто в **3** кейсах:

- **`TYP-08` (Отель GDS (EN), Лондон, автоопределение языка по профилю клиента CL-104)**:
  - Пропущены чанки в top-3: `room_categories` (найдены: `en_date_format_and_template, cancellation_deadlines, meal_codes`).
- **`CMP-04` (Перефразированная выдача авиа без GDS-кодов (лексический разрыв для BM25))**:
  - Пропущены чанки в top-3: `flight_baggage_and_cabin` (найдены: `missing_critical_fields, flight_passengers_and_routing, en_date_format_and_template`).
  - Структурные расхождения: status: expected ready, got needs_confirmation.
- **`CMP-05` (Перефразированная отельная выдача без кодов RO/NRF (лексический разрыв для BM25))**:
  - Пропущены чанки в top-3: `meal_codes, non_refundable_rates` (найдены: `missing_critical_fields, local_taxes, screenshot_confirmation`).
  - Структурные расхождения: status: expected ready, got needs_confirmation.

### Ключевые выводы

1. **Детерминированный слой (справочники + guardrails)** надёжно закрывает критические требования из `AGENTS.md`: просроченная версия справочника наценок, пакетные туры вне скоупа, пустые выдачи, ПДн и скриншоты обрабатываются стабильно и предсказуемо.
2. **Полнотекстовый BM25 хорошо работает на выдачах с доменными терминами и GDS-кодами** (`BB`, `RO`, `CXL`, `NON-REF`, `0PC`, `City tax`), но теряет полноту на сильно перефразированных письмах без точных кодов или когда в одном запросе одновременно конкурируют 3+ темы (например, скриншот + локальный налог + отмена + EN-формат).
3. **План улучшения на следующих этапах (ЧП 3+):** добавить гибридный поиск (BM25 + векторные эмбеддинги, например `text-embedding-3-small` через шлюз курса) и расширить словари синонимов/перефразировок в ретривере, чтобы закрыть семантический разрыв на неформальных письмах поставщиков.

## Как воспроизвести замер

```bash
uv run pytest
uv run python -m eval.run_eval
```
