"""answer.py"""
"""Ответ на письмо клиента: параметры заявки + поиск по каталогу + текст ответа.

  python answer.py                           – 3 примера (письма трудного теста), ответ по шаблону
  python answer.py --llm                     – ответ пишет локальная языковая модель Qwen2.5-1.5B-Instruct
  python answer.py --letter "Добрый день! Нужен клей для ремонта обуви. Объём – 50 кг."
  python answer.py --evaluate 30 [--llm]     – 30 ответов: проверка на «выдуманные» данные и время (results/answers_*.txt)

Перед запуском нужна векторная база: python vector_db.py --checkpoint runs/exp3_lr5e5/best.pt
Письма кодируются тем же энкодером, которым построена база (его название записано в qdrant_data/checkpoint.txt).
Что происходит с письмом:
  1. extract.py: из письма вытаскиваются параметры заказа (правила);
  2. энкодер превращает письмо в вектор, в векторной базе находятся 3 ближайшие позиции каталога;
  3. ответ собирается по шаблону. Если включена языковая модель (LLM), она пишет только короткое
     обоснование к каждой позиции (одно предложение), всё остальное (названия, описания, параметры заявки,
     чего не хватает) подставляет программа, поэтому LLM не может исказить параметры заказа.
find_problems проверяет, что в ответе нет позиций и чисел, которых не было в исходных данных.
Важно: эта проверка не оценивает, подходят ли найденные позиции к запросу.
"""
import argparse
import re
import time

from common import DATA, PROJECT, load_catalog, read_jsonl, save_text
from extract import FIELDS, extract_fields, extract_requirements

LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = (
    "Ты помощник менеджера по продажам завода промышленных клеев. Отвечай по-русски, кратко, строго по заданному "
    "формату. Используй ТОЛЬКО сведения из описаний позиций. Не придумывай характеристики, цены, сроки и "
    "названия. Если описание не подтверждает, что позиция подходит к запросу, так и напиши."
)

FIELD_NAMES = {"quantity": "количество", "packaging": "фасовка", "deadline": "срок поставки",
               "city": "город доставки", "organization": "организация", "contact": "контактное лицо",
               "phone": "телефон"}


def description_part(chunk_text):
    """В тексте куска в начале стоят название, категория и назначения. Оставляем только описание."""
    start = chunk_text.find("Назначения:")
    if start == -1:
        return chunk_text
    end = chunk_text.find(". ", start)
    if end == -1:
        return chunk_text
    return chunk_text[end + 2:]


def short_text(text, limit):
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def missing_parameters(fields):
    """Каких сведений для заявки не хватает."""
    missing = []
    for field in ["quantity", "packaging", "deadline", "city"]:
        if fields[field] == "":
            missing.append(FIELD_NAMES[field])
    if fields["phone"] == "" and fields["email"] == "":
        missing.append("контакты для связи")
    return missing


def make_template_answer(fields, products, reasons=None):
    """Ответ по шаблону: найденные позиции и их описания. reasons – обоснования от языковой модели (если есть)."""
    lines = ["Здравствуйте!", "", "По вашему запросу мы подобрали следующие позиции:"]
    number = 1
    for product in products:
        lines.append(str(number) + ". " + product["name"] + " (" + product["id"] + ")")
        if reasons is not None and reasons[number - 1] != "":
            lines.append("   Обоснование: " + reasons[number - 1])
        lines.append("   Из описания: " + short_text(description_part(product["text"]), 250))
        number = number + 1
    lines.append("")
    missing = missing_parameters(fields)
    if len(missing) == 0:
        lines.append("Основные параметры заявки указаны.")
    else:
        lines.append("Для оформления заявки просим уточнить: " + ", ".join(missing) + ".")
    lines.append("Заявку подтвердит менеджер.")
    return "\n".join(lines)


def build_user_prompt(letter, products):
    lines = ["Запрос клиента:", letter, "", "Подобранные позиции каталога:"]
    number = 1
    for product in products:
        lines.append(str(number) + ". " + product["name"] + ": " + short_text(description_part(product["text"]), 500))
        number = number + 1
    lines.append("")
    lines.append("Для каждой позиции напиши ровно одну строку в формате «1. ...», «2. ...», «3. ...»."
                "Выбери ОДНУ ключевую фразу из описания этой позиции. СТРОГО ЗАПРЕЩЕНО повторять слова из запроса клиента."
                "Используй только слова из описания. Если в описании нет подходящей фразы, напиши: «Нет подтверждения в описании».")
    return "\n".join(lines)


def parse_reasons(llm_text, count):
    """Из ответа модели берём строки «1. ...», «2. ...» (убираем значки разметки **)."""
    found = {}
    for line in llm_text.split("\n"):
        match = re.match(r"\s*(\d)[.)]\s*(.+)", line.replace("**", ""))
        if match is not None:
            found[int(match.group(1))] = match.group(2).strip()
    reasons = []
    for number in range(1, count + 1):
        reasons.append(found.get(number, ""))
    return reasons


class LocalLLM:
    """Локальная языковая модель (работает на компьютере, интернет нужен только для скачивания)."""

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype="auto")
        if torch.cuda.is_available():
            self.model = self.model.to("cuda")

    def generate(self, system_prompt, user_prompt):
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        output = self.model.generate(**inputs, max_new_tokens=150, do_sample=False)  # без случайности
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def find_problems(answer, letter, products, catalog):
    """Проверка ответа: нет ли в нём того, чего не было в исходных данных."""
    problems = []
    found_ids = []
    for product in products:
        found_ids.append(product["id"])
    # 1. Названия позиций, которых нет среди найденных
    for product in catalog:
        if product["id"] not in found_ids:
            if re.search(re.escape(product["name"]) + r"(?![\w\-])", answer):
                problems.append("упомянута позиция, которой нет среди найденных: " + product["name"])
    # 2. Идентификаторы позиций
    for product_id in re.findall(r"P\d{3}", answer):
        if product_id not in found_ids:
            problems.append("указан идентификатор, которого нет среди найденных: " + product_id)
    # 3. Числа, которых нет ни в письме, ни в описаниях
    source_text = letter
    for product in products:
        source_text = source_text + " " + product["text"]
    cleaned = re.sub(r"P\d{3}", " ", answer)
    cleaned = re.sub(r"(?m)^\s*\d+[.)]", " ", cleaned)  # номера пунктов списка
    for number in re.findall(r"\d+", cleaned):
        if number not in source_text:
            problems.append("число не из письма и не из описаний: " + number)
    return problems


def process_letter(letter, searcher, client, catalog, llm):
    started = time.time()
    fields = extract_fields(letter)
    requirements = extract_requirements(letter)
    vector = searcher.embed_texts([letter])[0].tolist()
    products = search_database(client, vector, top=3)
    if llm is None:
        answer = make_template_answer(fields, products)
    else:
        llm_text = llm.generate(SYSTEM_PROMPT, build_user_prompt(letter, products))
        answer = make_template_answer(fields, products, parse_reasons(llm_text, len(products)))
    problems = find_problems(answer, letter, products, catalog)
    return {"letter": letter, "fields": fields, "requirements": requirements, "products": products,
            "answer": answer, "problems": problems, "seconds": time.time() - started}


def show_result(result):
    print("=" * 70)
    print("ПИСЬМО:", result["letter"])
    print("\nПАРАМЕТРЫ ЗАЯВКИ:")
    for field in FIELDS:
        print("  ", FIELD_NAMES[field] + ":", result["fields"][field] or "не указано")
    print("ТРЕБОВАНИЯ К ПРОДУКТУ:", result["requirements"])
    print("\nОТВЕТ:\n" + result["answer"])
    print("\nПроверка ответа:", result["problems"] or "замечаний нет", "| время:", round(result["seconds"], 2), "с")


def evaluate_answers(how_many, searcher, client, catalog, llm, mode):
    hard_test = read_jsonl(DATA / "hard_test.jsonl")
    step = max(1, len(hard_test) // how_many)
    letters = []
    for item in hard_test[::step][:how_many]:
        letters.append(item["query"])
    lines = []
    clean = 0
    total_seconds = 0.0
    for number, letter in enumerate(letters, start=1):
        result = process_letter(letter, searcher, client, catalog, llm)
        if len(result["problems"]) == 0:
            clean = clean + 1
        total_seconds = total_seconds + result["seconds"]
        lines.append("Письмо " + str(number) + ": " + letter)
        lines.append("Ответ:\n" + result["answer"])
        lines.append("Замечания проверки: " + str(result["problems"] or "нет"))
        lines.append("")
    summary = ("Режим: " + mode + ". Ответов: " + str(len(letters)) + ". Без замечаний проверки: " + str(clean)
               + ". Среднее время ответа: " + str(round(total_seconds / len(letters), 2)) + " с.")
    print(summary)
    save_text("answers_" + mode, summary + "\n\n" + "\n".join(lines))


if __name__ == "__main__":
    from vector_db import COLLECTION, make_client, search_database
    from encoder import Searcher
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--letter", default=None)
    parser.add_argument("--evaluate", type=int, default=0)
    args = parser.parse_args()

    client = make_client()
    if not client.collection_exists(COLLECTION):
        print("Векторная база не построена. Сначала: python vector_db.py --checkpoint runs/exp3_lr5e5/best.pt")
        raise SystemExit
    checkpoint = args.checkpoint
    info_file = PROJECT / "qdrant_data" / "checkpoint.txt"
    if checkpoint is None and info_file.exists():
        checkpoint = info_file.read_text(encoding="utf-8").strip()
        if checkpoint == "none":
            checkpoint = None
    print("Энкодер:", checkpoint or "rubert-tiny2 без дообучения")
    searcher = Searcher(checkpoint)
    catalog = load_catalog()
    llm = None
    mode = "template"
    if args.llm:
        llm = LocalLLM()
        mode = "llm"

    if args.evaluate > 0:
        evaluate_answers(args.evaluate, searcher, client, catalog, llm, mode)
    elif args.letter is not None:
        show_result(process_letter(args.letter, searcher, client, catalog, llm))
    else:
        for item in read_jsonl(DATA / "hard_test.jsonl")[100:103]:
            show_result(process_letter(item["query"], searcher, client, catalog, llm))
    client.close()
