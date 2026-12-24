"""Поиск товаров с помощью RuBERT-tiny2 в формате ONNX."""
import re
import warnings

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from common import load_catalog

MODEL_NAME = "cointegrated/rubert-tiny2"
ONNX_PATH = "models/rubert_tiny2.onnx"
MAX_LEN = 256
BATCH_SIZE = 32

def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    sentences = []

    for part in parts:
        part = part.strip(" •-\t")
        if part != "":
            sentences.append(part)

    return sentences

def make_chunks(products, tokenizer):
    chunk_texts = []
    chunk_owner = []

    for number in range(len(products)):
        product = products[number]

        header = (
            product["name"] + ". "
            + product["category"] + ". Назначения: "
            + ", ".join(product["purposes"]) + "."
        )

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
    similarity = query_vectors @ chunk_vectors.T
    best_per_product = []

    for chunk_numbers in columns:
        best_per_product.append(
            similarity[:, chunk_numbers].max(axis=1)
        )

    return np.stack(best_per_product, axis=1)

class Searcher:
    def __init__(
        self,
        checkpoint=None,
        onnx_path=ONNX_PATH,
        providers=None
    ):
        # checkpoint оставлен для совместимости со старым кодом.
        # В ONNX Runtime веса PyTorch checkpoint не загружаются.
        if checkpoint is not None:
            warnings.warn(
                "Параметр checkpoint больше не используется. "
                "Используется ONNX-модель: " + onnx_path
            )

        if providers is None:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            onnx_path,
            providers=providers
        )

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.products = load_catalog()

        self.chunk_texts, self.chunk_owner = make_chunks(
            self.products,
            self.tokenizer
        )

        self.columns = []

        for number in range(len(self.products)):
            numbers = []

            for chunk_number in range(len(self.chunk_owner)):
                if self.chunk_owner[chunk_number] == number:
                    numbers.append(chunk_number)

            self.columns.append(numbers)

        self.build_index()

        print("ONNX providers:", self.session.get_providers())
        print("Количество товаров:", len(self.products))
        print("Количество фрагментов:", len(self.chunk_texts))

    def embed_texts(self, texts):
        if len(texts) == 0:
            return np.empty((0, 312), dtype=np.float32)

        parts = []

        for start in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[start:start + BATCH_SIZE]

            batch = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="np"
            )

            input_ids = batch["input_ids"].astype(np.int64)
            attention_mask = batch["attention_mask"].astype(np.int64)

            embeddings = self.session.run(
                ["embeddings"],
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask
                }
            )[0]

            parts.append(embeddings)

        return np.concatenate(parts, axis=0)

    def build_index(self):
        self.chunk_vectors = self.embed_texts(self.chunk_texts)

    def rank(self, texts):
        query_vectors = self.embed_texts(texts)

        scores = product_scores(
            query_vectors,
            self.chunk_vectors,
            self.columns
        )

        rankings = []

        for row in scores:
            order = np.argsort(row)[::-1]
            top_ids = []

            for number in order[:10]:
                top_ids.append(self.products[number]["id"])

            rankings.append(top_ids)

        return rankings