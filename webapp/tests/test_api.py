from fastapi.testclient import TestClient
from webapp.main import app


def make_client():
    return TestClient(app)


def test_health():
    with make_client() as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["qdrant"] is True


def test_predict_onnx():
    with make_client() as client:
        r = client.post("/predict", json={
            "letter": "Нужен клей для склеивания резины с металлом, 200 кг, бочки, до 20.02.2027.",
            "model": "onnx",
        })
        assert r.status_code == 200
        body = r.json()
        assert len(body["products"]) == 3
        assert "inference_ms" in body
        assert body["model_version"].startswith("rubert")


def test_predict_bm25():
    with make_client() as client:
        r = client.post("/predict", json={
            "letter": "Нужен клей для склеивания резины с металлом, 200 кг.",
            "model": "bm25",
        })
        assert r.status_code == 200
        assert r.json()["model_version"].startswith("bm25")


def test_empty():
    with make_client() as client:
        r = client.post("/predict", json={"letter": "", "model": "onnx"})
        assert r.status_code == 422


def test_short():
    with make_client() as client:
        r = client.post("/predict", json={"letter": "ок", "model": "onnx"})
        assert r.status_code == 422