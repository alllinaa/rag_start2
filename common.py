"""Общие функции: чтение файлов, метрики качества, вывод результатов."""
import json
import math
import random
import re
from pathlib import Path

PROJECT = Path(__file__).parent
DATA = PROJECT / "data"
RESULTS = PROJECT / "results"


# Работа с файлами
def read_jsonl(path):
    """Читает файл, где в каждой строке записан один объект (формат JSON Lines)."""
    rows = []
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            if line.strip() != "":
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_catalog():
    return read_jsonl(DATA / "catalog.jsonl")


def product_text(product):
    """Весь текст позиции каталога одной строкой."""
    return (product["name"] + ". " + product["category"] + ". "
            + ", ".join(product["purposes"]) + ". " + product["application"])


def normalize(text):
    """Маленькие буквы, «ё» заменяем на «е»."""
    return text.lower().replace("ё", "е")


def find_relevant(catalog, facts):
    """Позиция подходит, если в её тексте есть все признаки (регулярные выражения) из списка facts."""
    found = []
    for product in catalog:
        text = normalize(product_text(product))
        all_facts_found = True
        for fact in facts:
            if re.search(fact, text) is None:
                all_facts_found = False
        if all_facts_found:
            found.append(product["id"])
    return found


# Метрики качества поиска 
# relevant_ids – множество правильных позиций, ranked_ids – найденные позиции по убыванию близости.
def hit_at_3(relevant_ids, ranked_ids):
    """1, если среди трёх первых есть хотя бы одна правильная позиция, иначе 0."""
    for product_id in ranked_ids[:3]:
        if product_id in relevant_ids:
            return 1.0
    return 0.0


def precision_at_3(relevant_ids, ranked_ids):
    """Сколько из трёх первых правильные (делим на 3 или на число правильных, если их меньше трёх)."""
    found = 0
    for product_id in ranked_ids[:3]:
        if product_id in relevant_ids:
            found = found + 1
    return found / min(3, len(relevant_ids))


def mrr_at_10(relevant_ids, ranked_ids):
    """1 / место первой правильной позиции (смотрим первые 10 мест)."""
    place = 1
    for product_id in ranked_ids[:10]:
        if product_id in relevant_ids:
            return 1 / place
        place = place + 1
    return 0.0


def ndcg_at_3(relevant_ids, ranked_ids):
    """Как precision, но правильные позиции на первых местах дают больше."""
    dcg = 0.0
    place = 1
    for product_id in ranked_ids[:3]:
        if product_id in relevant_ids:
            dcg = dcg + 1 / math.log2(place + 1)
        place = place + 1
    ideal = 0.0
    for place in range(1, min(3, len(relevant_ids)) + 1):
        ideal = ideal + 1 / math.log2(place + 1)
    return dcg / ideal


METRIC_NAMES = ["Hit@3", "P@3", "MRR@10", "nDCG@3"]


def get_metrics(relevant_ids, ranked_ids):
    return {
        "Hit@3": hit_at_3(relevant_ids, ranked_ids),
        "P@3": precision_at_3(relevant_ids, ranked_ids),
        "MRR@10": mrr_at_10(relevant_ids, ranked_ids),
        "nDCG@3": ndcg_at_3(relevant_ids, ranked_ids),
    }


def evaluate(items, rankings):
    """Метрики для каждого запроса. items – тестовые записи, rankings – найденные списки позиций."""
    results = []
    for item, ranked_ids in zip(items, rankings):
        metrics = get_metrics(set(item["relevant_ids"]), ranked_ids)
        metrics["type"] = item.get("type", "все")
        results.append(metrics)
    return results


# Вывод результатов
def mean(values):
    return sum(values) / len(values)


def confidence_interval(values, rounds=1000):
    """95% доверительный интервал среднего (метод bootstrap):
    много раз случайно выбираем запросы с возвращением и смотрим, как «плавает» среднее."""
    generator = random.Random(42)
    means = []
    for _ in range(rounds):
        sample = []
        for _ in range(len(values)):
            sample.append(generator.choice(values))
        means.append(mean(sample))
    means.sort()
    return means[int(rounds * 0.025)], means[int(rounds * 0.975)]


def result_line(title, results):
    line = f"{title:<22}{len(results):>4}  "
    for name in METRIC_NAMES:
        values = []
        for result in results:
            values.append(result[name])
        low, high = confidence_interval(values)
        line = line + f"{name} {mean(values):.2f} [{low:.2f}; {high:.2f}]   "
    return line


def format_results(set_name, items, rankings):
    """Текст с результатами: все запросы вместе и по типам (original, direct, paraphrase)."""
    results = evaluate(items, rankings)
    lines = [set_name + ":", result_line("  все запросы", results)]
    types = []
    for result in results:
        if result["type"] not in types:
            types.append(result["type"])
    if len(types) > 1:
        for one_type in types:
            part = []
            for result in results:
                if result["type"] == one_type:
                    part.append(result)
            lines.append(result_line("  " + one_type, part))
    return "\n".join(lines)


def get_test_sets():
    """Два тестовых набора (оба из писем): (название, записи, тексты писем)."""
    hard_test = read_jsonl(DATA / "hard_test.jsonl")
    synthetic_test = read_jsonl(DATA / "test.jsonl")
    hard_letters = []
    for item in hard_test:
        hard_letters.append(item["query"])
    synthetic_letters = []
    for item in synthetic_test:
        synthetic_letters.append(item["letter"])
    return [
        ("Трудный тест, письма (основной)", hard_test, hard_letters),
        ("Синтетический тест, письма", synthetic_test, synthetic_letters),
    ]


def save_text(name, text):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / (name + ".txt")).write_text(text, encoding="utf-8")
