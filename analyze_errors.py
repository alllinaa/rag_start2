"""
Подробный анализ ошибок энкодера.

Запуск из папки проекта:
python analyze_errors.py --checkpoint runs/exp3_new_ep10/best.pt

Результат: results/exp3_new_ep10_error_analysis.txt
"""

import argparse

from common import get_test_sets, get_metrics, save_text
from encoder import Searcher, product_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/exp3_new_ep10/best.pt")
    parser.add_argument("--name", default="exp3_new_ep10")
    args = parser.parse_args()

    print("Загружаю модель...")
    searcher = Searcher(args.checkpoint)

    # Берём основной тест: 144 письма.
    _, items, texts = get_test_sets()[0]

    print("Считаю сходство запросов с товарами...")
    query_vectors = searcher.embed_texts(texts)
    scores = product_scores(
        query_vectors,
        searcher.chunk_vectors,
        searcher.columns
    )

    # Названия товаров по их ID.
    names = {}
    for product in searcher.products:
        names[product["id"]] = product["name"]

    lines = []
    errors_count = 0

    for i, item in enumerate(items):
        relevant_ids = set(item["relevant_ids"])

        # Сортируем товары по убыванию сходства.
        order = scores[i].argsort(descending=True).tolist()

        ranked_ids = []
        for number in order:
            ranked_ids.append(searcher.products[number]["id"])

        metrics = get_metrics(relevant_ids, ranked_ids)

        # Сохраняем только заявки, где в топ-3 нет правильного товара.
        if metrics["Hit@3"] == 1.0:
            continue

        errors_count += 1
        lines.append("=" * 80)
        lines.append(
            str(errors_count) + ". Запрос (" + item.get("type", "не указан") + ")"
        )
        lines.append("Краткий текст: " + item.get("query_text", ""))
        lines.append("Полное письмо: " + item["query"])
        lines.append("")

        expected = []
        for product_id in item["relevant_ids"]:
            expected.append(names.get(product_id, product_id))

        lines.append("Должно быть: " + ", ".join(expected))
        lines.append("")
        lines.append("Топ-10 найденных товаров:")

        for place, number in enumerate(order[:10], start=1):
            product = searcher.products[number]
            score = scores[i, number].item()
            lines.append(
                "  " + str(place) + ". " + product["name"]
                + " (ID: " + str(product["id"]) + ")"
                + " | сходство: " + format(score, ".4f")
            )

        lines.append("")
        lines.append(
            "Метрики: Hit@3 = " + format(metrics["Hit@3"], ".2f")
            + "; P@3 = " + format(metrics["P@3"], ".2f")
            + "; MRR@10 = " + format(metrics["MRR@10"], ".2f")
            + "; nDCG@3 = " + format(metrics["nDCG@3"], ".2f")
        )
        lines.append("Причина ошибки: ")
        lines.append("")

    header = [
        "Подробный анализ ошибок: " + args.name,
        "Основной тест: " + str(len(items)) + " писем",
        "Ошибок Hit@3: " + str(errors_count) + " из " + str(len(items)),
        "",
    ]

    text = "\n".join(header + lines)
    save_text(args.name + "_error_analysis", text)

    print()
    print("Ошибок найдено:", errors_count, "из", len(items))
    print("Результат сохранён в results/" + args.name + "_error_analysis.txt")


if __name__ == "__main__":
    main()
