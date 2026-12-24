"""Измерение времени полного ONNX-поиска."""

import sys
import time
import random
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

from encoder_onnx import Searcher
from common import get_test_sets

ONNX_PATH = PROJECT_ROOT / "models" / "rubert_tiny2.onnx"

WARMUP = 30
RUNS = 200

def extract_queries():
    """Получение запросов из тестовых наборов."""
    queries = []

    for _, items, texts in get_test_sets():
        for item in texts:
            if isinstance(item, str):
                query = item
            elif isinstance(item, dict):
                query = (
                    item.get("query")
                    or item.get("letter")
                    or item.get("text")
                )
            else:
                query = None

            if query:
                queries.append(query)

    # Убираем повторы
    return list(dict.fromkeys(queries))

def main():
    print("=" * 65)
    print("БЕНЧМАРК ПОЛНОГО ONNX-ПОИСКА")
    print("=" * 65)

    # Измерение времени инициализации
    start = time.perf_counter()

    searcher = Searcher(
        onnx_path=str(ONNX_PATH),
        providers=["CPUExecutionProvider"]
    )

    init_time = time.perf_counter() - start

    print(f"\nИнициализация и построение индекса: {init_time:.3f} сек.")

    queries = extract_queries()

    if not queries:
        raise RuntimeError("Не удалось получить запросы из тестовых наборов.")

    print(f"Количество тестовых запросов: {len(queries)}")

    # Подготовка запросов для измерения
    rng = random.Random(42)
    test_queries = [
        rng.choice(queries) for _ in range(RUNS)
    ]

    # Прогрев модели
    print(f"\nПрогрев: {WARMUP} запросов...")

    for i in range(WARMUP):
        searcher.rank([queries[i % len(queries)]])

    # Измерение
    print(f"Измерение: {RUNS} запросов...")

    times = []

    for query in test_queries:
        start = time.perf_counter()

        result = searcher.rank([query])

        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)

    times = np.array(times)

    p50 = np.percentile(times, 50)
    p95 = np.percentile(times, 95)
    p99 = np.percentile(times, 99)
    mean = np.mean(times)
    minimum = np.min(times)
    maximum = np.max(times)

    report = f"""
=========================================================
РЕЗУЛЬТАТЫ БЕНЧМАРКА ПОЛНОГО ONNX-ПОИСКА
=========================================================

Модель: RuBERT-tiny2 ONNX
Провайдер: CPUExecutionProvider
Количество товаров: {len(searcher.products)}
Количество фрагментов: {len(searcher.chunk_texts)}

Инициализация и построение индекса: {init_time:.3f} сек.

Прогрев: {WARMUP}
Количество измерений: {RUNS}

Время обработки одного запроса:
Среднее: {mean:.3f} мс
Минимум: {minimum:.3f} мс
Максимум: {maximum:.3f} мс

p50: {p50:.3f} мс
p95: {p95:.3f} мс
p99: {p99:.3f} мс

p95 в секундах: {p95 / 1000:.6f} сек.

Требование p95 <= 2 сек:
{"ВЫПОЛНЕНО" if p95 <= 2000 else "НЕ ВЫПОЛНЕНО"}

=========================================================
"""

    print(report)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    output_path = results_dir / "full_search_latency.txt"
    output_path.write_text(report, encoding="utf-8")

    print(f"Результаты сохранены: {output_path}")


if __name__ == "__main__":
    main()
