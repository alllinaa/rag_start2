"""Анализ влияния отдельных слов на поиск товаров (word masking)."""

import re
import torch

from common import get_test_sets, hit_at_3, save_text
from encoder import Searcher, product_scores


CHECKPOINT = "runs/exp3_new_ep10/best.pt"
MAX_WORDS = 12


# Слова, которые не несут особого смысла для поиска.
STOP_WORDS = {
    "для", "это", "как", "при", "или", "что", "чтобы",
    "нужно", "нужен", "нужна", "требуется", "можно",
    "есть", "быть", "будет", "также", "который",
    "которая", "которые", "после", "перед", "между",
    "самих", "самой", "самого", "всего", "очень",
    "прошу", "здравствуйте", "уважаемые", "коллеги"
}

def get_word_list(text):
    """Выбираем значимые слова из заявки."""
    words = re.findall(r"[А-Яа-яЁёA-Za-z0-9-]+", text.lower())

    result = []
    for word in words:
        if len(word) >= 4 and word not in STOP_WORDS:
            if word not in result:
                result.append(word)

    return result[:MAX_WORDS]

def get_order(scores):
    """Номера товаров по убыванию оценки."""
    return torch.argsort(scores[0], descending=True).tolist()


def get_rank(order, product_number):
    """Позиция товара в выдаче."""
    return order.index(product_number) + 1


def main():
    # Загружаем обученную модель.
    searcher = Searcher(CHECKPOINT)

    # Берём основной тестовый набор.
    _, items, letters = get_test_sets()[0]

    # Получаем исходные оценки всех товаров.
    query_vectors = searcher.embed_texts(letters)

    all_scores = product_scores(
        query_vectors,
        searcher.chunk_vectors,
        searcher.columns
    )

    successful = []
    failed = []

    # Разделяем заявки на успешные и ошибочные.
    for i, item in enumerate(items):
        order = get_order(all_scores[i:i + 1])

        ranked_ids = [
            searcher.products[n]["id"]
            for n in order[:10]
        ]

        if hit_at_3(set(item["relevant_ids"]), ranked_ids) == 1:
            successful.append(i)
        else:
            failed.append(i)

    # Берём по пять заявок каждого типа.
    selected = successful[:5] + failed[:5]

    lines = [
        "АНАЛИЗ ВЛИЯНИЯ СЛОВ НА РАНЖИРОВАНИЕ",
        "Метод: Word Masking",
        f"Checkpoint: {CHECKPOINT}",
        f"Количество заявок: {len(selected)}",
        ""
    ]

    # Анализируем каждую выбранную заявку.
    for number, item_index in enumerate(selected, start=1):

        item = items[item_index]
        query = letters[item_index]

        relevant_ids = set(item["relevant_ids"])

        base_scores = all_scores[item_index:item_index + 1]
        base_order = get_order(base_scores)

        # Находим номера релевантных товаров.
        base_relevant = []

        for n, product in enumerate(searcher.products):
            if product["id"] in relevant_ids:
                base_relevant.append(n)

        if not base_relevant:
            continue

        # Выбираем релевантный товар с максимальной оценкой.
        target_number = max(
            base_relevant,
            key=lambda n: base_scores[0, n].item()
        )

        target = searcher.products[target_number]

        target_id = target["id"]
        target_name = target["name"]

        base_score = base_scores[0, target_number].item()
        base_rank = get_rank(base_order, target_number)

        lines.append("=" * 70)
        lines.append(f"Заявка {number}")
        lines.append(f"Номер в тесте: {item_index + 1}")
        lines.append(f"Тип: {item.get('type', 'не указан')}")
        lines.append(f"Текст: {query}")

        lines.append(
            f"Релевантный товар: {target_id} — {target_name}"
        )

        lines.append(
            f"Исходная оценка: {base_score:.4f}"
        )

        lines.append(
            f"Исходная позиция: {base_rank}"
        )

        lines.append("Результаты удаления слов:")

        words = get_word_list(query)
        changes = []

        # По очереди удаляем каждое слово.
        for word in words:

            masked_query = re.sub(
                rf"(?i)(?<!\w){re.escape(word)}(?!\w)",
                " ",
                query
            )

            masked_query = re.sub(
                r"\s+", " ", masked_query
            ).strip()

            if not masked_query:
                continue

            # Повторно кодируем изменённый текст.
            masked_vector = searcher.embed_texts([masked_query])

            # Пересчитываем оценки товаров.
            masked_scores = product_scores(
                masked_vector,
                searcher.chunk_vectors,
                searcher.columns
            )

            masked_order = get_order(masked_scores)

            new_score = masked_scores[0, target_number].item()
            new_rank = get_rank(masked_order, target_number)

            difference = new_score - base_score

            changes.append(
                (abs(difference), word, new_score, new_rank, difference)
            )

        # Сначала выводим слова с наибольшим влиянием.
        changes.sort(reverse=True)

        for _, word, new_score, new_rank, difference in changes:

            lines.append(
                f"Удалено слово «{word}»: "
                f"оценка {new_score:.4f}, "
                f"изменение {difference:+.4f}, "
                f"позиция {new_rank}"
            )

        lines.append("")

    # Сохраняем результаты в TXT.
    output = "\n".join(lines)

    save_text("word_masking_analysis", output)

    print(output)

    print(
        "\nРезультат сохранён: "
        "results/word_masking_analysis.txt"
    )


if __name__ == "__main__":
    main()
