"""Сравнение качества поиска PyTorch и ONNX на тестовых наборах."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

from encoder import Searcher as TorchSearcher
from encoder_onnx import Searcher as ONNXSearcher

from common import (
    get_test_sets,
    evaluate,
    format_results,
    METRIC_NAMES,
    save_text,
)

CHECKPOINT = PROJECT_ROOT / "runs" / "exp3_new_ep10" / "best.pt"
ONNX_PATH = PROJECT_ROOT / "models" / "rubert_tiny2.onnx"

def compare_rankings(torch_rankings, onnx_rankings):
    """Сравнивает результаты ранжирования двух моделей."""

    total = len(torch_rankings)
    exact_matches = 0
    top3_matches = 0
    top10_overlap = 0
    different = []

    for i in range(total):
        torch_top10 = torch_rankings[i][:10]
        onnx_top10 = onnx_rankings[i][:10]

        if torch_top10 == onnx_top10:
            exact_matches += 1

        top3_matches += len(
            set(torch_top10[:3]) & set(onnx_top10[:3])
        )

        top10_overlap += len(
            set(torch_top10) & set(onnx_top10)
        )

        if torch_top10 != onnx_top10:
            different.append(i + 1)

    return {
        "total": total,
        "exact": exact_matches,
        "top3": top3_matches,
        "top10_overlap": top10_overlap,
        "different": different,
    }

def calculate_average(results):
    """Рассчитывает среднее значение каждой метрики."""

    averages = {}

    for name in METRIC_NAMES:
        averages[name] = sum(
            result[name] for result in results
        ) / len(results)

    return averages

def main():
    print("Загрузка тестовых наборов...")
    test_sets = get_test_sets()

    print("\nЗагрузка PyTorch-модели...")
    torch_searcher = TorchSearcher(
        checkpoint=str(CHECKPOINT)
    )

    print("\nЗагрузка ONNX-модели...")
    onnx_searcher = ONNXSearcher(
        onnx_path=str(ONNX_PATH)
    )

    output = []

    for set_name, items, letters in test_sets:
        print("\n" + "=" * 75)
        print(set_name)
        print("Количество заявок:", len(letters))
        print("=" * 75)

        print("\nПоиск PyTorch...")
        torch_rankings = torch_searcher.rank(letters)

        print("Поиск ONNX...")
        onnx_rankings = onnx_searcher.rank(letters)

        # Рассчитываем метрики
        torch_results = evaluate(items, torch_rankings)
        onnx_results = evaluate(items, onnx_rankings)

        # Сравниваем метрики
        print("\nРЕЗУЛЬТАТЫ PYTORCH")
        torch_text = format_results(
            "PyTorch", items, torch_rankings
        )
        print(torch_text)

        print("\nРЕЗУЛЬТАТЫ ONNX")
        onnx_text = format_results(
            "ONNX", items, onnx_rankings
        )
        print(onnx_text)

        # Сравнение ранжирования
        comparison = compare_rankings(
            torch_rankings,
            onnx_rankings
        )

        print("\nСРАВНЕНИЕ РАНЖИРОВАНИЯ")
        print(
            "Полное совпадение Top-10:",
            comparison["exact"],
            "из",
            comparison["total"]
        )
        print(
            "Совпадение Top-3:",
            comparison["top3"],
            "из",
            comparison["total"] * 3
        )
        print(
            "Среднее пересечение Top-10:",
            round(
                comparison["top10_overlap"] /
                comparison["total"],
                2
            ),
                "из 10"
        )

        if comparison["different"]:
            print(
                "Заявки с различиями Top-10:",
                comparison["different"]
            )
        else:
            print("Различий Top-10 не обнаружено.")

        # Проверяем расхождение метрик
        torch_avg = calculate_average(torch_results)
        onnx_avg = calculate_average(onnx_results)

        print("\nРАЗНИЦА МЕТРИК (ONNX - PyTorch)")
        for name in METRIC_NAMES:
            difference = onnx_avg[name] - torch_avg[name]
            print(f"{name}: {difference:+.6f}")

        output.append(
            "\n" + "=" * 75 + "\n"
            + set_name + "\n"
            + torch_text + "\n"
            + onnx_text + "\n"
            + "Совпадение Top-10: "
            + str(comparison["exact"])
            + " из " + str(comparison["total"]) + "\n"
            + "Совпадение Top-3: "
            + str(comparison["top3"])
            + " из " + str(comparison["total"] * 3)
            + "\n"
            + "Различия Top-10: "
            + str(comparison["different"])
            + "\n"
        )

    save_text(
        "onnx_equivalence",
        "\n".join(output)
    )

    print("\n" + "=" * 75)
    print("Проверка завершена.")
    print("Результаты сохранены:")
    print("results/onnx_equivalence.txt")


if __name__ == "__main__":
    main()
