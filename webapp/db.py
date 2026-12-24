import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

COLLECTION = "catalog"


def make_client():
    url = os.getenv("QDRANT_URL")
    if url:
        return QdrantClient(url=url)
    return QdrantClient(path="qdrant_data")


def ensure_database(client, searcher):
    if client.collection_exists(COLLECTION):
        return 0

    size = searcher.chunk_vectors.shape[1]
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=size, distance=Distance.COSINE),
    )

    points = []
    for i in range(len(searcher.chunk_texts)):
        product = searcher.products[searcher.chunk_owner[i]]
        points.append(
            PointStruct(
                id=i,
                vector=searcher.chunk_vectors[i].tolist(),
                payload={
                    "product_id": product["id"],
                    "name": product["name"],
                    "category": product["category"],
                    "purposes": product["purposes"],
                    "text": searcher.chunk_texts[i],
                },
            )
        )
    client.upsert(COLLECTION, points=points)
    return len(points)


def search_database(client, vector, top=3):
    answer = client.query_points(
        COLLECTION,
        query=vector,
        limit=10,
        with_payload=True,
    )

    best = {}
    for point in answer.points:
        pid = point.payload["product_id"]
        if pid not in best or point.score > best[pid]["score"]:
            best[pid] = {
                "id": pid,
                "name": point.payload["name"],
                "score": point.score,
                "text": point.payload["text"],
            }

    return sorted(best.values(), key=lambda x: x["score"], reverse=True)[:top]