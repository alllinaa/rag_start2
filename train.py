"""Дообучение энкодера (эксперимент 3).

  python train.py --smoke                    – проверка на малом числе писем (1–2 минуты)
  python train.py --name exp3_finetune       – полное обучение
  python train.py --name exp3_lr2e5 --lr 2e-5
  python train.py --name exp3_frozen --freeze-embeddings

Как учим: для каждого письма считаем близость ко всем позициям каталога и хотим, чтобы правильная
позиция получила самую большую вероятность (функция потерь – кросс-энтропия). Если письму подходят
несколько позиций, одну берём как правильную, а остальные подходящие не наказываем.
Качество на val смотрим после каждой эпохи, лучшую модель сохраняем (ранняя остановка).
Трудный тест используется один раз в конце и в выборе модели не участвует.
"""
import argparse
import csv
import json
import platform
import random

import matplotlib
matplotlib.use("Agg")  # рисуем сразу в файл, окно с графиком не открываем
import matplotlib.pyplot as plt
import torch
import transformers
from transformers import get_linear_schedule_with_warmup

from common import DATA, PROJECT, get_metrics, read_jsonl
from encoder import SCALE, Searcher, embed, product_scores
from evaluate_encoder import evaluate_all


def compute_loss(searcher, batch, product_number, random_target):
    """Функция потерь для пачки писем. random_target=True: правильная позиция выбирается случайно из подходящих."""
    letters = []
    for row in batch:
        letters.append(row["letter"])
    query_vectors = embed(searcher.model, searcher.tokenizer, letters, searcher.device)
    chunk_vectors = embed(searcher.model, searcher.tokenizer, searcher.chunk_texts, searcher.device)
    logits = SCALE * product_scores(query_vectors, chunk_vectors, searcher.columns) #близость писем к товарам (от -1 до 1)

    # Правильная позиция для каждого письма; другие подходящие позиции закрываем маской
    targets = []
    skip = torch.zeros(len(batch), len(searcher.products), dtype=torch.bool)
    for i in range(len(batch)):
        relevant_ids = batch[i]["relevant_ids"]
        if random_target:
            target = product_number[random.choice(relevant_ids)]
        else:
            target = product_number[relevant_ids[0]]
        targets.append(target)
        for product_id in relevant_ids:
            skip[i, product_number[product_id]] = True
        skip[i, target] = False
    logits = logits.masked_fill(skip.to(searcher.device), -10000.0)
    return torch.nn.functional.cross_entropy(logits, torch.tensor(targets, device=searcher.device))


def validation_loss(searcher, val, product_number):
    """Потери на проверочных письмах (без обучения). Сравнение с потерями на train помогает заметить переобучение."""
    searcher.model.eval() # отключает Dropout (модель должна быть стабильной)
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(val), 32):
            batch = val[start:start + 32]
            total = total + compute_loss(searcher, batch, product_number, False).item() * len(batch)
    return total / len(val)


def draw_curves(train_losses, val_losses, val_ndcgs, path):
    """Рисуем два графика: потери по эпохам и качество на val по эпохам."""
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(11, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, marker="o", label="train")
    plt.plot(epochs, val_losses, marker="o", label="val")
    plt.xticks(epochs)  # на оси только целые номера эпох
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.title("Потери по эпохам")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_ndcgs, marker="o", color="green")
    plt.xticks(epochs)
    plt.xlabel("Эпоха")
    plt.ylabel("nDCG@3")
    plt.title("Качество на val по эпохам")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="exp3_finetune")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.name = "smoke"
        args.epochs = 1
        args.batch_size = 8

    # Фиксируем случайность, чтобы повторный запуск давал тот же результат
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    searcher = Searcher()  # загружает модель и каталог
    model = searcher.model
    device = searcher.device
    products = searcher.products
    print("Устройство:", device)

    product_number = {}  # идентификатор позиции - её номер
    for number in range(len(products)):
        product_number[products[number]["id"]] = number

    train = read_jsonl(DATA / "train.jsonl")
    val = read_jsonl(DATA / "val.jsonl")
    if args.smoke:
        train = train[:64]
        val = val[:32]

    if args.freeze_embeddings:  # эмбеддинги слов не обучаем (это около 90% параметров)
        for parameter in model.embeddings.word_embeddings.parameters():
            parameter.requires_grad = False
    trainable = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable.append(parameter)
    trainable_count = sum(p.numel() for p in trainable)
    print("Обучаемых параметров:", trainable_count)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.05) # AdamW - оптимизатор. weight_decay=0.05 - это L2-регуляризация (борьба с переобучением)
    steps_per_epoch = (len(train) + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)  # 10% шагов разгон

    out_dir = PROJECT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    log_file = open(out_dir / "log.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    log.writerow(["epoch", "train_loss", "val_loss", "val_Hit@3", "val_P@3", "val_nDCG@3"])

    history_train_loss = []  # значения по эпохам для графиков
    history_val_loss = []
    history_val_ndcg = []
    best_ndcg = -1.0
    best_epoch = 0
    bad_epochs = 0
    epochs_done = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        losses = []
        for start in range(0, len(train), args.batch_size):
            batch = train[start:start + args.batch_size]
            loss = compute_loss(searcher, batch, product_number, True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # ограничиваем слишком большие шаги
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        epochs_done = epoch

        # Проверка на val после эпохи
        val_loss = validation_loss(searcher, val, product_number)
        searcher.build_index() # пересчитываем векторы каталога с новыми весами модели
        val_letters = []
        for row in val:
            val_letters.append(row["letter"])
        rankings = searcher.rank(val_letters)
        sums = {"Hit@3": 0.0, "P@3": 0.0, "nDCG@3": 0.0}
        for row, ranked in zip(val, rankings):
            metrics = get_metrics(set(row["relevant_ids"]), ranked)
            for name in sums:
                sums[name] = sums[name] + metrics[name]
        for name in sums:
            sums[name] = sums[name] / len(val)
        train_loss = sum(losses) / len(losses)
        print(f"Эпоха {epoch}/{args.epochs}: потери train {train_loss:.4f}, val {val_loss:.4f}; "
              f"val nDCG@3 {sums['nDCG@3']:.3f}, Hit@3 {sums['Hit@3']:.3f}, P@3 {sums['P@3']:.3f}")
        log.writerow([epoch, round(train_loss, 4), round(val_loss, 4), round(sums["Hit@3"], 4),
                      round(sums["P@3"], 4), round(sums["nDCG@3"], 4)])
        log_file.flush()
        history_train_loss.append(train_loss)
        history_val_loss.append(val_loss)
        history_val_ndcg.append(sums["nDCG@3"])

        if sums["nDCG@3"] > best_ndcg:
            best_ndcg = sums["nDCG@3"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs = bad_epochs + 1
            if bad_epochs >= args.patience:
                print("Ранняя остановка: качество на val перестало расти")
                break
    log_file.close()
    draw_curves(history_train_loss, history_val_loss, history_val_ndcg, out_dir / "curves.png")

    # Сохраняем настройки запуска и версии программ (чтобы эксперимент можно было повторить)
    settings = vars(args)
    settings["epochs_done"] = epochs_done
    settings["best_epoch"] = best_epoch
    settings["best_val_nDCG@3"] = best_ndcg
    settings["trainable_parameters"] = trainable_count
    settings["python"] = platform.python_version()
    settings["torch"] = torch.__version__
    settings["transformers"] = transformers.__version__
    settings["cuda"] = str(torch.version.cuda)
    if device == "cuda":
        settings["gpu"] = torch.cuda.get_device_name(0)
    (out_dir / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nИтоговая оценка лучшей модели (трудный тест используется впервые):")
    model.load_state_dict(torch.load(best_path, map_location=device))
    searcher.build_index()
    evaluate_all(searcher, args.name)


if __name__ == "__main__":
    main()
