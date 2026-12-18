"""Векторная база данных Qdrant: здесь хранится база знаний системы (каталог продукции в виде векторов).

Как это работает в системе:
  1. Один раз (этот скрипт): описания каталога режутся на куски, энкодер превращает каждый кусок
     в вектор, векторы и данные о позициях записываются в базу (папка qdrant_data).
  2. При каждом запросе (приложение): письмо - энкодер - вектор - поиск ближайших векторов
     в базе - позиции каталога. Каталог из файла приложение при поиске не читает.
Исходный каталог data/catalog.jsonl остаётся файлом, из которого строится база (как исходные документы).
Базу нужно строить заново, если изменился каталог или модель.

  python vector_db.py                                          – построить базу (энкодер без дообучения)
  python vector_db.py --checkpoint runs/exp3_lr5e5/best.pt     – построить базу с дообученным энкодером
Библиотека: pip install qdrant-client
"""
import argparse

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from common import DATA, PROJECT, read_jsonl
from encoder import Searcher

COLLECTION = "catalog"


def make_client(in_memory=False):
    """Подключение к базе. in_memory=True – временная база в памяти (для оценки), иначе папка qdrant_data."""
    if in_memory:
        return QdrantClient(":memory:")
    return QdrantClient(path=str(PROJECT / "qdrant_data"))


def fill_database(client, searcher):
    """Создаём коллекцию и записываем в неё векторы кусков каталога вместе с данными о позициях."""
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    size = searcher.chunk_vectors.shape[1]  # 312
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=size, distance=Distance.COSINE))
    points = []
    for i in range(len(searcher.chunk_texts)):
        product = searcher.products[searcher.chunk_owner[i]]
        points.append(PointStruct(
            id=i,
            vector=searcher.chunk_vectors[i].tolist(),
            payload={"product_id": product["id"], "name": product["name"], "category": product["category"],
                     "purposes": product["purposes"], "text": searcher.chunk_texts[i]},
        ))
    client.upsert(COLLECTION, points=points)


def search_database(client, query_vector, top=3, how_many_chunks=10):
    """Находим в базе ближайшие куски и оставляем для каждой позиции лучший из её кусков."""
    answer = client.query_points(COLLECTION, query=query_vector, limit=how_many_chunks, with_payload=True)
    best_score = {}
    name_of = {}
    text_of = {}
    for point in answer.points:
        product_id = point.payload["product_id"]
        if product_id not in best_score or point.score > best_score[product_id]:
            best_score[product_id] = point.score
            name_of[product_id] = point.payload["name"]
            text_of[product_id] = point.payload["text"]
    pairs = []
    for product_id in best_score:
        pairs.append((best_score[product_id], product_id))
    pairs.sort(reverse=True)
    result = []
    for score, product_id in pairs[:top]:
        result.append({"id": product_id, "name": name_of[product_id], "score": score, "text": text_of[product_id]})
    return result


def rank_with_database(client, searcher, texts):
    """Для каждого письма: идентификаторы 10 лучших позиций. Поиск выполняет база, а не расчёт в памяти."""
    vectors = searcher.embed_texts(texts)
    rankings = []
    for vector in vectors:
        found = search_database(client, vector.tolist(), top=10, how_many_chunks=len(searcher.chunk_texts))
        top_ids = []
        for item in found:
            top_ids.append(item["id"])
        rankings.append(top_ids)
    return rankings


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    searcher = Searcher(args.checkpoint)
    client = make_client()
    fill_database(client, searcher)
    # Запоминаем, каким энкодером построена база: письма нужно кодировать тем же энкодером
    (PROJECT / "qdrant_data" / "checkpoint.txt").write_text(args.checkpoint or "none", encoding="utf-8")
    print("База построена. Векторов в базе:", len(searcher.chunk_texts), "(позиций каталога:", len(searcher.products), ")")

    # Пример: поиск по письму через базу
    letter = read_jsonl(DATA / "hard_test.jsonl")[0]["query"]
    vector = searcher.embed_texts([letter])[0].tolist()
    print("\nПисьмо:", letter)
    for place, item in enumerate(search_database(client, vector), start=1):
        print(place, item["name"], "- близость", round(item["score"], 3))
    client.close()