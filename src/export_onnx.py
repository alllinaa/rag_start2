"""Экспорт обученного RuBERT-tiny2 в ONNX и проверка эквивалентности."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort

from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "cointegrated/rubert-tiny2"
CHECKPOINT = "runs/exp3_new_ep10/best.pt"

ONNX_PATH = "models/rubert_tiny2.onnx"
METADATA_PATH = "models/rubert_tiny2_metadata.json"

MAX_LEN = 256
OPSET = 17
TOLERANCE = 1e-3


class EncoderONNX(nn.Module):
    """Энкодер с mean pooling и нормализацией."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):

        hidden = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).last_hidden_state

        mask = attention_mask.unsqueeze(-1).float()

        mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)

        return torch.nn.functional.normalize(mean, dim=1)


def main():

    print("Загрузка модели...")

    device = "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        add_pooling_layer=False
    )

    state_dict = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    encoder = EncoderONNX(model)
    encoder.eval()

    # Подготовка примера для экспорта.
    texts = [
        "Клей для склеивания резины с металлом.",
        "Клеевая плёнка для изготовления сотовых конструкций."
    ]

    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]

    # Создание папки для модели.
    Path(ONNX_PATH).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Экспорт модели в ONNX...")

    torch.onnx.export(
        encoder,
        (input_ids, attention_mask),
        ONNX_PATH,
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_ids": {
                0: "batch_size",
                1: "sequence_length"
            },
            "attention_mask": {
                0: "batch_size",
                1: "sequence_length"
            },
            "embeddings": {
                0: "batch_size"
            }
        },
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False
    )

    print("Модель сохранена:", ONNX_PATH)

    # Проверка структуры ONNX.
    onnx_model = onnx.load(ONNX_PATH)
    onnx.checker.check_model(onnx_model)

    print("Проверка структуры ONNX пройдена.")

    # Создание сессии ONNX Runtime.
    session = ort.InferenceSession(
        ONNX_PATH,
        providers=["CPUExecutionProvider"]
    )

    # Проверка эквивалентности на разных батчах.
    test_texts = [
        "Клей для склеивания резины с металлом.",
        "Требуется клеевая плёнка для соединения металлических деталей в авиастроении.",
        "Материал для изготовления сотовых конструкций и композитных изделий.",
        "Клей для герметизации СВЧ-модулей и приклеивания датчиков."
    ]

    max_difference = 0.0

    print("\nПроверка эквивалентности:")

    for batch_size in [1, 2, 4]:

        current_texts = test_texts[:batch_size]

        inputs = tokenizer(
            current_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        ids = inputs["input_ids"]
        mask = inputs["attention_mask"]

        # PyTorch.
        with torch.no_grad():
            pytorch_output = encoder(ids, mask).numpy()

        # ONNX Runtime.
        onnx_output = session.run(
            ["embeddings"],
            {
                "input_ids": ids.numpy(),
                "attention_mask": mask.numpy()
            }
        )[0]

        difference = np.max(
            np.abs(pytorch_output - onnx_output)
        )

        max_difference = max(
            max_difference,
            float(difference)
        )

        print(
            f"Batch {batch_size}: "
            f"max_abs_diff = {difference:.8f}"
        )

    print("\nМаксимальное расхождение:", max_difference)

    if max_difference <= TOLERANCE:
        print("Проверка эквивалентности пройдена.")
    else:
        print("ОШИБКА: расхождение превышает допустимое значение.")

    # Сохранение метаданных.
    metadata = {
        "model": MODEL_NAME,
        "checkpoint": CHECKPOINT,
        "onnx_file": ONNX_PATH,
        "opset": OPSET,
        "inputs": {
            "input_ids": "int64 [batch_size, sequence_length]",
            "attention_mask": "int64 [batch_size, sequence_length]"
        },
        "output": {
            "embeddings": "float32 [batch_size, 312]"
        },
        "dynamic_axes": [
            "batch_size",
            "sequence_length"
        ],
        "preprocessing": {
            "tokenizer": MODEL_NAME,
            "padding": True,
            "truncation": True,
            "max_length": MAX_LEN
        },
        "postprocessing": {
            "pooling": "masked mean pooling",
            "normalization": "L2 normalization",
            "search": "cosine similarity",
            "product_score": "maximum similarity across product chunks"
        },
        "opset": OPSET,
        "tolerance": TOLERANCE,
        "max_absolute_difference": max_difference
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("Метаданные сохранены:", METADATA_PATH)

    # Размер файлов.
    checkpoint_size = Path(CHECKPOINT).stat().st_size / (1024 ** 2)
    onnx_size = Path(ONNX_PATH).stat().st_size / (1024 ** 2)

    print("\nРазмер моделей:")
    print(f"PyTorch checkpoint: {checkpoint_size:.2f} MB")
    print(f"ONNX: {onnx_size:.2f} MB")


if __name__ == "__main__":
    main()
