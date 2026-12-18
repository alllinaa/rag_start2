"""Оценка энкодера на тестах.

  python evaluate_encoder.py --name exp2_zero_shot                          (без дообучения, эксперимент 2)
  python evaluate_encoder.py --name exp3 --checkpoint runs/exp3_finetune/best.pt   (после дообучения)
Результат: results/<name>.txt
"""
import argparse # для передачи аргументов через командную строку

from common import format_results, get_test_sets, hit_at_3, save_text
from encoder import Searcher


def write_errors(name, products, items, rankings):
    """Список запросов, для которых среди трёх найденных позиций нет ни одной правильной.
    Из него берём примеры для раздела «Анализ ошибок»."""
    names = {}
    for product in products:
        names[product["id"]] = product["name"]
    lines = []
    errors_count = 0
    for item, ranked in zip(items, rankings):
        if hit_at_3(set(item["relevant_ids"]), ranked) == 0.0:
            errors_count = errors_count + 1
            expected = []
            for product_id in item["relevant_ids"]:
                expected.append(names[product_id])
            found = []
            for product_id in ranked[:3]:
                found.append(names[product_id])
            lines.append(str(errors_count) + ". Запрос (" + item["type"] + "): " + item["query_text"])
            lines.append("   Должно быть: " + ", ".join(expected))
            lines.append("   Найдено: " + ", ".join(found))
            lines.append("   Причина: ")
            lines.append("")
    header = "Ошибки на основном тесте: " + str(errors_count) + " из " + str(len(items)) + "\n"
    save_text(name + "_errors", header + "\n".join(lines))


def evaluate_all(searcher, name, use_database=False):
    lines = ["Оценка: " + name, ""]
    if use_database:
        from vector_db import fill_database, make_client
        client = make_client(in_memory=True)  # временная база: записываем в неё каталог и ищем только в ней
        fill_database(client, searcher)
        lines.append("Поиск выполняется через векторную базу Qdrant")
        lines.append("")
    for set_name, items, texts in get_test_sets():
        if use_database:
            from vector_db import rank_with_database
            rankings = rank_with_database(client, searcher, texts)
        else:
            rankings = searcher.rank(texts)
        lines.append(format_results(set_name, items, rankings))
        if set_name == "Трудный тест, письма (основной)":
            write_errors(name, searcher.products, items, rankings)
        lines.append("")
    text = "\n".join(lines)
    print(text)
    save_text(name, text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="exp2_zero_shot")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--vector-db", action="store_true", help="искать через векторную базу Qdrant")
    args = parser.parse_args()
    evaluate_all(Searcher(args.checkpoint), args.name, args.vector_db)