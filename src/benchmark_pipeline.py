"""Измерение полного pipeline: извлечение + ONNX-поиск + Qwen + ответ."""

import sys
import time
import statistics
from pathlib import Path

# Корень проекта добавляется в путь импорта.
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import torch

from common import load_catalog, read_jsonl, save_text
from extract import extract_fields, extract_requirements
from answer import (
    LocalLLM,
    SYSTEM_PROMPT,
    build_user_prompt,
    parse_reasons,
    make_template_answer,
    find_problems,
)
from src.encoder_onnx import Searcher


TEST_PATH = PROJECT / "data" / "hard_test.jsonl"
REQUESTS_COUNT = 30
WARMUP_COUNT = 1


def sync_gpu(llm):
    """Синхронизация CUDA для корректного измерения времени генерации."""
    if llm is not None and str(llm.model.device).startswith("cuda"):
        torch.cuda.synchronize()


def percentile(values, percent):
    values = sorted(values)
    index = round((len(values) - 1) * percent / 100)
    return values[index]


def show_stats(name, values):
    print(
        f"{name:<25}"
        f"mean={statistics.mean(values):8.3f} ms  "
        f"p50={percentile(values, 50):8.3f} ms  "
        f"p95={percentile(values, 95):8.3f} ms  "
        f"p99={percentile(values, 99):8.3f} ms"
    )


def prepare_products(searcher, ranked_ids):
    """Преобразование найденных ID в формат, используемый answer.py."""
    products_by_id = {
        product["id"]: product
        for product in searcher.products
    }

    products = []
    for product_id in ranked_ids[:3]:
        product = products_by_id[product_id]

        # Формат текста соответствует заголовку фрагментов ONNX Searcher.
        text = (
            product["name"] + ". "
            + product["category"] + ". Назначения: "
            + ", ".join(product["purposes"]) + ". "
            + product["application"]
        )

        products.append({
            "id": product["id"],
            "name": product["name"],
            "score": None,
            "text": text,
        })

    return products


def process_benchmark_letter(letter, searcher, llm, catalog):
    """Один полный проход с измерением каждого этапа."""
    timings = {}
    total_start = time.perf_counter()

    # 1. Извлечение параметров заявки.
    start = time.perf_counter()
    fields = extract_fields(letter)
    requirements = extract_requirements(letter)
    timings["extraction"] = (time.perf_counter() - start) * 1000

    # 2. ONNX-поиск и подготовка трёх найденных товаров.
    start = time.perf_counter()
    ranked_ids = searcher.rank([letter])[0]
    products = prepare_products(searcher, ranked_ids)
    timings["search"] = (time.perf_counter() - start) * 1000

    # 3. Подготовка промпта.
    start = time.perf_counter()
    user_prompt = build_user_prompt(letter, products)
    timings["prompt"] = (time.perf_counter() - start) * 1000

    # 4. Генерация обоснований Qwen.
    sync_gpu(llm)
    start = time.perf_counter()
    llm_text = llm.generate(SYSTEM_PROMPT, user_prompt)
    sync_gpu(llm)
    timings["generation"] = (time.perf_counter() - start) * 1000

    # 5. Разбор генерации, сборка ответа и проверка.
    start = time.perf_counter()
    reasons = parse_reasons(llm_text, len(products))
    answer = make_template_answer(fields, products, reasons)
    problems = find_problems(answer, letter, products, catalog)
    timings["assembly"] = (time.perf_counter() - start) * 1000

    timings["full"] = (time.perf_counter() - total_start) * 1000

    return {
        "fields": fields,
        "requirements": requirements,
        "products": products,
        "answer": answer,
        "problems": problems,
        "timings": timings,
    }


def main():
    print("=" * 70)
    print("БЕНЧМАРК ПОЛНОГО PIPELINE")
    print("=" * 70)

    # Загрузка ONNX Searcher и построение индекса.
    print("\nЗагрузка ONNX-модели и построение индекса...")
    start = time.perf_counter()
    searcher = Searcher()
    onnx_startup = time.perf_counter() - start

    print(f"ONNX providers: {searcher.session.get_providers()}")
    print(f"Товаров: {len(searcher.products)}")
    print(f"Фрагментов каталога: {len(searcher.chunk_texts)}")
    print(f"Загрузка ONNX и построение индекса: {onnx_startup:.3f} сек.")

    # Загрузка языковой модели.
    print("\nЗагрузка Qwen2.5-1.5B-Instruct...")
    start = time.perf_counter()
    llm = LocalLLM()
    llm_startup = time.perf_counter() - start

    print("Устройство Qwen:", llm.model.device)
    print(f"Загрузка Qwen: {llm_startup:.3f} сек.")

    catalog = load_catalog()

    # Выбираем равномерно распределённые письма трудного теста.
    test_items = read_jsonl(TEST_PATH)
    step = max(1, len(test_items) // REQUESTS_COUNT)
    selected = test_items[::step][:REQUESTS_COUNT]
    letters = [item["query"] for item in selected]

    print(f"\nКоличество писем для измерения: {len(letters)}")

    # Прогрев ONNX.
    print("Прогрев ONNX...")
    searcher.rank([letters[0]])

    # Прогрев Qwen.
    print("Прогрев Qwen (одна генерация)...")
    warmup_products = prepare_products(
        searcher, searcher.rank([letters[0]])[0]
    )
    warmup_prompt = build_user_prompt(letters[0], warmup_products)
    llm.generate(SYSTEM_PROMPT, warmup_prompt)
    sync_gpu(llm)

    print("\nИзмерение полного pipeline...")
    all_timings = {
        "extraction": [],
        "search": [],
        "prompt": [],
        "generation": [],
        "assembly": [],
        "full": [],
    }

    clean_answers = 0

    for number, letter in enumerate(letters, start=1):
        result = process_benchmark_letter(
            letter, searcher, llm, catalog
        )

        for stage, value in result["timings"].items():
            all_timings[stage].append(value)

        if not result["problems"]:
            clean_answers += 1

        print(
            f"Письмо {number:02d}/{len(letters)}: "
            f"{result['timings']['full']:.1f} ms"
        )

    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТЫ ИЗМЕРЕНИЙ")
    print("=" * 70)

    for stage, title in [
        ("extraction", "Извлечение параметров"),
        ("search", "ONNX-поиск Top-3"),
        ("prompt", "Подготовка промпта"),
        ("generation", "Генерация Qwen"),
        ("assembly", "Сборка и проверка ответа"),
        ("full", "ПОЛНЫЙ PIPELINE"),
    ]:
        show_stats(title, all_timings[stage])

    print("\nДополнительные результаты:")
    print(f"Ответов без замечаний проверки: {clean_answers}/{len(letters)}")
    print(f"Загрузка ONNX и индекса: {onnx_startup:.3f} сек.")
    print(f"Загрузка Qwen: {llm_startup:.3f} сек.")
    print(f"Устройство Qwen: {llm.model.device}")

    full_p95 = percentile(all_timings["full"], 95)
    print(f"\np95 полного pipeline: {full_p95 / 1000:.4f} сек.")
    print(
        "Требование p95 <= 2 сек.:",
        "ВЫПОЛНЕНО" if full_p95 <= 2000 else "НЕ ВЫПОЛНЕНО",
    )

    # Сохранение результатов.
    lines = [
        "БЕНЧМАРК ПОЛНОГО PIPELINE",
        f"Количество писем: {len(letters)}",
        f"ONNX startup: {onnx_startup:.3f} сек.",
        f"Qwen startup: {llm_startup:.3f} сек.",
        f"Qwen device: {llm.model.device}",
        f"Ответов без замечаний: {clean_answers}/{len(letters)}",
        "",
    ]

    for stage, values in all_timings.items():
        lines.append(
            f"{stage}: mean={statistics.mean(values):.3f} ms, "
            f"p50={percentile(values, 50):.3f} ms, "
            f"p95={percentile(values, 95):.3f} ms, "
            f"p99={percentile(values, 99):.3f} ms"
        )

    save_text("full_pipeline_latency", "\n".join(lines))
    print("\nРезультаты сохранены: results/full_pipeline_latency.txt")


if __name__ == "__main__":
    main()
