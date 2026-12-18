"""Энкодер rubert-tiny2: превращает текст в вектор из 312 чисел и ищет по каталогу.

Идея: близкие по смыслу тексты дают близкие векторы. Письмо и описания позиций каталога
превращаются в векторы, и выбираются позиции, чьи векторы ближе всего к вектору письма.
"""
import re #библиотека для регулярных выражений

import torch
from transformers import AutoModel, AutoTokenizer

from common import load_catalog

MODEL_NAME = "cointegrated/rubert-tiny2"
MAX_LEN = 256  # максимальная длина текста в токенах (кусочках слов)
SCALE = 10     # множитель для близости (то же, что температура 0,05 в функции потерь)


def embed(model, tokenizer, texts, device):
    """Тексты в векторы длины 312 (у каждого вектора длина равна 1)."""
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state   # [тексты, токены, 312]
    mask = mask.unsqueeze(-1).float()                                       # 1 для настоящих токенов, 0 для пустых
    mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)                     # среднее по токенам
    return torch.nn.functional.normalize(mean, dim=1)                      # делаем длину вектора равной 1 для косинуса угла


def split_sentences(text):
    """Режем описание на предложения (и на строки списка)."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip()) # ищет пробелы
    sentences = []
    for part in parts:
        part = part.strip(" •-\t")
        if part != "":
            sentences.append(part)
    return sentences


def make_chunks(products, tokenizer):
    """Если описание длиннее MAX_LEN токенов, режем его на куски по предложениям.
    К каждому куску добавляем название, категорию и назначения.
    Возвращает тексты кусков и номер позиции, которой принадлежит каждый кусок."""
    chunk_texts = [] # список всех текстовых кусков
    chunk_owner = [] # список, который говорит какому товару принадлежит кусок
    for number in range(len(products)):
        product = products[number]
        header = product["name"] + ". " + product["category"] + ". Назначения: " + ", ".join(product["purposes"]) + "."
        current = ""
        for sentence in split_sentences(product["application"]):
            candidate = header + " " + current + " " + sentence
            too_long = len(tokenizer(candidate)["input_ids"]) > MAX_LEN
            if too_long and current != "":
                chunk_texts.append(header + " " + current)
                chunk_owner.append(number)
                current = sentence
            else:
                current = (current + " " + sentence).strip()
        chunk_texts.append(header + " " + current)
        chunk_owner.append(number)
    return chunk_texts, chunk_owner


def product_scores(query_vectors, chunk_vectors, columns):
    """Близость каждого запроса к каждой позиции = близость к самому похожему куску позиции.
    columns[i] – номера кусков, которые принадлежат позиции i."""
    similarity = query_vectors @ chunk_vectors.T          # [запросы, куски]; скалярное произведение = косинус
    best_per_product = []
    for chunk_numbers in columns:
        best_per_product.append(similarity[:, chunk_numbers].max(dim=1).values)
    return torch.stack(best_per_product, dim=1)           # [запросы, позиции]


class Searcher:
    """Поиск по каталогу: модель + векторы кусков каталога."""
    def __init__(self, checkpoint=None):
        if torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME, add_pooling_layer=False).to(self.device)
        if checkpoint is not None:  # веса после дообучения
            self.model.load_state_dict(torch.load(checkpoint, map_location=self.device))
        self.products = load_catalog()
        self.chunk_texts, self.chunk_owner = make_chunks(self.products, self.tokenizer)
        self.columns = []
        for number in range(len(self.products)):
            numbers = []
            for chunk_number in range(len(self.chunk_owner)):
                if self.chunk_owner[chunk_number] == number:
                    numbers.append(chunk_number)
            self.columns.append(numbers)
        self.build_index()

    def embed_texts(self, texts):
        """Векторы для списка текстов (без обучения, по 32 текста за раз)."""
        self.model.eval()
        parts = []
        with torch.no_grad():
            for start in range(0, len(texts), 32):
                parts.append(embed(self.model, self.tokenizer, texts[start:start + 32], self.device))
        return torch.cat(parts, dim=0)

    def build_index(self):
        """Пересчитываем векторы каталога (нужно после каждого изменения модели)."""
        self.chunk_vectors = self.embed_texts(self.chunk_texts)

    def rank(self, texts):
        """Для каждого текста: идентификаторы 10 лучших позиций."""
        query_vectors = self.embed_texts(texts)
        scores = product_scores(query_vectors, self.chunk_vectors, self.columns)
        rankings = []
        for row in scores:
            order = torch.argsort(row, descending=True)
            top_ids = []
            for number in order[:10].tolist():
                top_ids.append(self.products[number]["id"])
            rankings.append(top_ids)
        return rankings
