"""Замер времени инференса PyTorch и ONNX Runtime."""

import time
import numpy as np
import torch
import onnxruntime as ort

from pathlib import Path
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "cointegrated/rubert-tiny2"
CHECKPOINT = "runs/exp3_new_ep10/best.pt"
ONNX_PATH = "models/rubert_tiny2.onnx"

MAX_LEN = 256
WARMUP = 30
RUNS = 200

BATCH_SIZES = [1, 4, 8, 16]

def get_percentiles(times):
    return {
        "p50": np.percentile(times, 50),
        "p95": np.percentile(times, 95),
        "p99": np.percentile(times, 99)
    }

def print_result(name, batch_size, times):

    values = get_percentiles(times)

    print(
        f"{name:15} | "
        f"Batch {batch_size:2} | "
        f"p50: {values['p50']:.3f} ms | "
        f"p95: {values['p95']:.3f} ms | "
        f"p99: {values['p99']:.3f} ms"
    )


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def benchmark_torch(model, ids, mask, device):

    ids = ids.to(device)
    mask = mask.to(device)

    # Прогрев.
    with torch.no_grad():
        for _ in range(WARMUP):
            model(
                input_ids=ids,
                attention_mask=mask
            )

    synchronize(device)

    times = []

    # Измерения.
    with torch.no_grad():
        for _ in range(RUNS):

            synchronize(device)
            start = time.perf_counter()

            model(
                input_ids=ids,
                attention_mask=mask
            )

            synchronize(device)

            end = time.perf_counter()

            times.append((end - start) * 1000)

    return times


def benchmark_onnx(session, ids, mask):

    inputs = {
        "input_ids": ids.numpy(),
        "attention_mask": mask.numpy()
    }

    # Прогрев.
    for _ in range(WARMUP):
        session.run(["embeddings"], inputs)

    times = []

    # Измерения.
    for _ in range(RUNS):

        start = time.perf_counter()

        session.run(["embeddings"], inputs)

        end = time.perf_counter()

        times.append((end - start) * 1000)

    return times


def main():

    print("Загрузка модели и токенизатора...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        add_pooling_layer=False
    )

    state_dict = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    # ONNX Runtime: доступные провайдеры.
    available = ort.get_available_providers()

    print("\nДоступные ONNX Runtime providers:")
    print(available)

    # Создаём сессии.
    sessions = {}

    if "CPUExecutionProvider" in available:
        sessions["ONNX CPU"] = ort.InferenceSession(
            ONNX_PATH,
            providers=["CPUExecutionProvider"]
        )

    if "CUDAExecutionProvider" in available:
        sessions["ONNX GPU"] = ort.InferenceSession(
            ONNX_PATH,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )

    # Тестовые тексты.
    texts = [
        "Клей для склеивания резины с металлом.",
        "Клеевая плёнка для изготовления сотовых конструкций.",
        "Требуется клей для герметизации СВЧ-модулей.",
        "Материал для изготовления композитных изделий.",
        "Клей для ремонта обуви.",
        "Связующее для пропитки стеклоткани.",
        "Клей для соединения металлических деталей.",
        "Мастика для защиты днища автомобиля.",
        "Клей для склеивания дерева и картона.",
        "Материал для производства стеклопластика.",
        "Клей для авиационных конструкций.",
        "Связующее для углеродных волокон.",
        "Клей для резиновых деталей.",
        "Плёнка для электроизоляции.",
        "Клей для металлических поверхностей.",
        "Материал для изготовления препрегов."
    ]

    print("\nНачало замеров latency")
    print(f"Прогрев: {WARMUP}")
    print(f"Измерительных прогонов: {RUNS}")

    # Тестируем разные размеры batch.
    for batch_size in BATCH_SIZES:

        batch_texts = texts[:batch_size]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        ids = inputs["input_ids"]
        mask = inputs["attention_mask"]

        print("\n" + "=" * 75)
        print(f"BATCH SIZE: {batch_size}")
        print("=" * 75)

        # PyTorch CPU.
        cpu_model = model.to("cpu")

        times = benchmark_torch(
            cpu_model,
            ids,
            mask,
            "cpu"
        )

        print_result("PyTorch CPU", batch_size, times)

        # PyTorch GPU.
        if torch.cuda.is_available():

            gpu_model = model.to("cuda")

            times = benchmark_torch(
                gpu_model,
                ids,
                mask,
                "cuda"
            )

            print_result("PyTorch GPU", batch_size, times)

            model.to("cpu")

        # ONNX Runtime CPU / GPU.
        for name, session in sessions.items():

            times = benchmark_onnx(
                session,
                ids,
                mask
            )

            print_result(name, batch_size, times)

    print("\nЗамеры завершены.")

    print("Фактические providers:", session.get_providers())


if __name__ == "__main__":
    main()
