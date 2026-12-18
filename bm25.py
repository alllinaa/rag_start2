"""Baseline: поиск по словам (BM25) с приведением слов к основе (стемминг). Нейросети здесь нет.

  python bm25.py          – оценка качества на тестах (результат в results/bm25.txt)
  python bm25.py search   – ввод своих запросов

Библиотека для стемминга: pip install nltk
"""
import math
import re
import sys

from nltk.stem.snowball import SnowballStemmer

from common import format_results, get_test_sets, load_catalog, product_text, save_text

stemmer = SnowballStemmer("russian")


def tokenize(text):
    """Режем текст на слова и приводим каждое слово к основе: «салонах» -> «салон»."""
    words = re.findall(r"[а-яёa-z0-9]+", text.lower())
    stems = []
    for word in words:
        stems.append(stemmer.stem(word))
    return stems


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        # documents – список документов, каждый документ – список слов
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.count = len(documents)
        total_words = 0
        for document in documents:
            total_words = total_words + len(document)
        self.average_length = total_words / self.count

        # В скольких документах встречается каждое слово
        in_documents = {}
        for document in documents:
            for word in set(document):
                in_documents[word] = in_documents.get(word, 0) + 1

        # idf – «редкость» слова: чем реже слово, тем оно важнее
        self.idf = {}
        for word in in_documents:
            n = in_documents[word]
            self.idf[word] = math.log(self.count - n + 0.5) - math.log(n + 0.5)
        # У слов, которые есть почти везде, idf отрицательный. Заменяем на небольшое положительное число.
        idf_sum = 0.0
        for word in self.idf:
            idf_sum = idf_sum + self.idf[word]
        replacement = 0.25 * idf_sum / len(self.idf)
        for word in self.idf:
            if self.idf[word] < 0:
                self.idf[word] = replacement

    def scores(self, query_words):
        """Оценка каждого документа для запроса."""
        result = []
        for document in self.documents:
            score = 0.0
            for word in query_words:
                tf = document.count(word)  # сколько раз слово встречается в документе
                length_part = 1 - self.b + self.b * len(document) / self.average_length
                score = score + self.idf.get(word, 0) * tf * (self.k1 + 1) / (tf + self.k1 * length_part)
            result.append(score)
        return result


class Searcher:
    def __init__(self, catalog):
        self.catalog = catalog
        documents = []
        for product in catalog:
            documents.append(tokenize(product_text(product)))
        self.model = BM25(documents)

    def rank(self, text):
        """Номера позиций от самой подходящей к самой неподходящей."""
        scores = self.model.scores(tokenize(text))
        # Сортируем пары (минус оценка, номер): лучшая позиция получается первой
        pairs = []
        for number in range(len(scores)):
            pairs.append((-scores[number], number))
        pairs.sort()
        numbers = []
        for pair in pairs:
            numbers.append(pair[1])
        return numbers

    def rank_ids(self, texts):
        """Для каждого текста: идентификаторы 10 лучших позиций."""
        rankings = []
        for text in texts:
            top_ids = []
            for number in self.rank(text)[:10]:
                top_ids.append(self.catalog[number]["id"])
            rankings.append(top_ids)
        return rankings


def evaluate_bm25():
    catalog = load_catalog()
    searcher = Searcher(catalog)
    lines = ["Baseline: BM25 со стеммингом", ""]
    for set_name, items, texts in get_test_sets():
        lines.append(format_results(set_name, items, searcher.rank_ids(texts)))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    save_text("bm25", text)


def search_by_hand():
    catalog = load_catalog()
    searcher = Searcher(catalog)
    while True:
        query = input("\nВведите запрос (exit - выход): ")
        if query == "exit":
            break
        for place, number in enumerate(searcher.rank(query)[:3], start=1):
            print(place, catalog[number]["name"], "-", catalog[number]["category"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "search":
        search_by_hand()
    else:
        evaluate_bm25()