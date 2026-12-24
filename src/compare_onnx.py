"""Сравнение ранжирования PyTorch и ONNX."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

from encoder import Searcher as TorchSearcher
from encoder_onnx import Searcher as ONNXSearcher

CHECKPOINT = "runs/exp3_new_ep10/best.pt"
ONNX_PATH = "models/rubert_tiny2.onnx"

# Тестовые запросы. 
queries = [
    "Требуется клеевая плёнка для соединения металлических деталей в авиастроении",
    "Нужен клей для герметизации СВЧ-модулей",
    "Необходимо склеить резиновые детали между собой",
]

print("Загрузка PyTorch-модели...")
torch_searcher = TorchSearcher(checkpoint=CHECKPOINT)

print("\nЗагрузка ONNX-модели...")
onnx_searcher = ONNXSearcher(onnx_path=ONNX_PATH)

print("\nСРАВНЕНИЕ РЕЗУЛЬТАТОВ")
print("=" * 70)

total_same = 0
total_overlap = 0

for i, query in enumerate(queries):
    torch_result = torch_searcher.rank([query])[0]
    onnx_result = onnx_searcher.rank([query])[0]

    same = torch_result == onnx_result
    overlap = len(set(torch_result[:3]) & set(onnx_result[:3]))

    total_same += int(same)
    total_overlap += overlap

    print(f"\nЗаявка {i + 1}")
    print("Текст:", query)

    print("\nPyTorch Top-10:")
    print(torch_result)

    print("\nONNX Top-10:")
    print(onnx_result)

    print("\nСовпадение Top-10:", same)
    print("Совпадение Top-3:", overlap, "из 3")

print("\n" + "=" * 70)
print("ИТОГИ")
print("Полностью совпавших Top-10:", total_same, "из", len(queries))
print(
    "Среднее совпадение Top-3:",
    round(total_overlap / len(queries), 2),
    "из 3"
)
