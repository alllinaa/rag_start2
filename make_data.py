"""Синтетические письма клиентов для обучения (train), проверки (val) и теста (test).

Письмо = приветствие + предложение с потребностью + сведения о заказе (количество, фасовка, срок,
город) + заключение + подпись. Организации, люди и телефоны вымышлены.

Как избегаем утечки (попадания тестовых примеров в обучение):
  * у каждой потребности 4 формулировки: 2 идут в train, 1 в val, 1 в test;
  * шаблоны предложений тоже делятся: 8 для train, 2 для val, 2 для test;
  * города, организации и фамилии для val и test берутся из других списков;
  * формулировки train, очень похожие на запросы трудного теста, выбрасываются.

Сначала запустите make_hard_test.py, затем этот файл:  python make_data.py
Результат: data/train.jsonl, data/val.jsonl, data/test.jsonl
(тексты шаблонов и формулировок подготовлены с помощью ИИ)
"""
import random
import re

from common import DATA, find_relevant, load_catalog, read_jsonl, write_jsonl
from needs_bank import NEEDS

SEED = 42
LETTERS_COUNT = {"train": 2400, "val": 500, "test": 500}

# Шаблоны предложения с потребностью. {nom} и {acc} – существительное («клей», «мастику»), {phrase} – формулировка
TEMPLATES = {
    "T0": "Просим подобрать {acc} для {phrase}.",
    "T1": "Нас интересует {nom} для {phrase}.",
    "T2": "Требуется {nom} для {phrase}.",
    "T3": "Необходимо подобрать {acc} для {phrase}.",
    "T4": "Планируем закупку: {nom} для {phrase}.",
    "T5": "Прошу направить коммерческое предложение на {acc} для {phrase}.",
    "T6": "Рассматриваем поставщиков, у которых можно приобрести {acc} для {phrase}.",
    "T7": "Подскажите, что из вашей продукции подойдёт для {phrase}.",
    "T8": "Обращаемся к вам с вопросом: какую продукцию использовать для {phrase}?",
    "T9": "Нам нужно решение для {phrase}. Что вы можете предложить?",
    "T10": "Какую из ваших марок лучше применять для {phrase}?",
    "T11": "Прошу консультацию по продукции для {phrase}.",
}
TEMPLATES_OF_SPLIT = {
    "train": ["T0", "T1", "T2", "T3", "T4", "T5", "T7", "T9"],
    "val": ["T6", "T10"],
    "test": ["T8", "T11"],
}

GREETINGS = ["Добрый день!", "Здравствуйте!", "Добрый день, уважаемые коллеги!", "Уважаемые коллеги, здравствуйте!"]
CLOSINGS = ["Заранее благодарим за ответ.", "Будем признательны за оперативный ответ.",
            "Просим направить информацию по электронной почте.", "Спасибо."]

# Для train и для остальных выборок списки разные
CITIES = {"train": ["Казань", "Набережные Челны", "Самара", "Нижний Новгород", "Ульяновск", "Уфа", "Пермь",
                    "Тольятти", "Ижевск", "Саратов", "Екатеринбург", "Москва"],
          "other": ["Чебоксары", "Оренбург", "Киров", "Воронеж", "Ярославль", "Новосибирск", "Омск", "Тула"]}
ORGANIZATIONS = {"train": ["ООО «АльфаТех»", "АО «ВолгаМаш»", "ООО «ТатСтройСервис»", "АО «КамаПром»",
                           "ООО «Север-Моторс»", "ООО «ПромКомплект»", "АО «Заречье»", "ООО «Техногарант»"],
                 "other": ["ООО «БетаПласт»", "АО «УралКомпозит»", "ООО «ГородСнаб»", "АО «Меридиан»",
                           "ООО «ЛинияПроф»"]}
SURNAMES = {"train": ["Иванов", "Петров", "Сидоров", "Каримов", "Фёдоров", "Смирнова", "Ахметов", "Новикова"],
            "other": ["Кузнецов", "Волкова", "Гаврилов", "Шарипов", "Орлова"]}
INITIALS = ["А.Н.", "И.П.", "С.В.", "Е.Д.", "М.Р.", "О.К."]
PACKS = ["бочки по 50 кг", "металлические вёдра по 20 кг", "канистры по 10 л", "банки по 1 кг", "мешки по 25 кг",
         "бочки по 200 кг", "вёдра по 5 кг"]
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря"]


def make_slots(generator, group):
    """Случайные сведения о заказе. group – 'train' или 'other' (какие списки использовать)."""
    unit = generator.choice(["кг", "т", "л"])
    if unit == "кг":
        quantity = str(generator.randint(4, 400) * 5) + " кг"
    elif unit == "т":
        quantity = str(generator.randint(1, 12)) + " т"
    else:
        quantity = str(generator.randint(2, 100) * 5) + " л"

    kind = generator.choice(["до", "к", "в течение", "не позднее"])
    if kind == "в течение":
        deadline = "в течение " + generator.choice(["двух недель", "месяца", "десяти дней", "трёх недель"])
    else:
        deadline = kind + " " + str(generator.randint(1, 28)) + " " + generator.choice(MONTHS)

    return {
        "quantity": quantity,
        "packaging": generator.choice(PACKS),
        "deadline": deadline,
        "city": generator.choice(CITIES[group]),
        "organization": generator.choice(ORGANIZATIONS[group]),
        "contact": generator.choice(SURNAMES[group]) + " " + generator.choice(INITIALS),
        "phone": "+7 900 000-" + str(generator.randint(10, 99)) + "-" + str(generator.randint(10, 99)),
    }


def make_details(generator, slots):
    """Предложения про объём, фасовку, срок и город (каждое появляется не всегда)."""
    details = []
    if generator.random() < 0.85:
        details.append(generator.choice(["Объём – " + slots["quantity"] + ".",
                                         "Потребность: около " + slots["quantity"] + "."]))
    if generator.random() < 0.6:
        details.append(generator.choice(["Фасовка: " + slots["packaging"] + ".",
                                         "Желательна тара: " + slots["packaging"] + "."]))
    if generator.random() < 0.7:
        details.append(generator.choice(["Срок поставки – " + slots["deadline"] + ".",
                                         "Поставка необходима " + slots["deadline"] + "."]))
    if generator.random() < 0.7:
        details.append(generator.choice(["Доставка в г. " + slots["city"] + ".",
                                         "Адрес поставки: " + slots["city"] + "."]))
    generator.shuffle(details)
    return details


def make_letter(generator, main_sentence, slots):
    """Собираем письмо из частей."""
    parts = [generator.choice(GREETINGS), main_sentence]
    parts = parts + make_details(generator, slots)
    parts.append(generator.choice(CLOSINGS))
    signature = slots["contact"] + ", " + slots["organization"] + ", тел. " + slots["phone"]
    return " ".join(parts) + " " + signature


def add_typo(generator, text):
    """Удаляем одну букву в одном длинном слове (имитация опечатки)."""
    words = text.split(" ")
    long_words = []
    for number in range(len(words)):
        if len(words[number]) > 6 and re.fullmatch(r"[а-яё]+", words[number].lower()):
            long_words.append(number)
    if len(long_words) == 0:
        return text
    number = generator.choice(long_words)
    position = generator.randint(1, len(words[number]) - 2)
    words[number] = words[number][:position] + words[number][position + 1:]
    return " ".join(words)


def word_set(text):
    return set(re.findall(r"[а-яё]+", text.lower()))


def similarity(text_a, text_b):
    """Насколько похожи тексты по набору слов (от 0 до 1)."""
    words_a = word_set(text_a)
    words_b = word_set(text_b)
    if len(words_a | words_b) == 0:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def main():
    generator = random.Random(SEED)
    catalog = load_catalog()
    hard_test = read_jsonl(DATA / "hard_test.jsonl")

    # 1. Делим формулировки: из 4 формулировок 2 в train, 1 в val, 1 в test
    pools = {"train": [], "val": [], "test": []}
    dropped = 0
    for need_id, noun, facts, phrases in NEEDS:
        relevant_ids = find_relevant(catalog, facts)
        phrases = list(phrases)
        generator.shuffle(phrases)
        split_of_phrase = ["train", "train", "val", "test"]
        for phrase, split in zip(phrases, split_of_phrase):
            # В train не берём формулировки, слишком похожие на запросы трудного теста
            too_similar = False
            if split == "train":
                for hard_item in hard_test:
                    if similarity(phrase, hard_item["query_text"]) >= 0.6:
                        too_similar = True
            if too_similar:
                dropped = dropped + 1
            else:
                pools[split].append({"need_id": need_id, "noun": noun, "phrase": phrase, "relevant_ids": relevant_ids})

    # 2. Создаём письма
    all_rows = {}
    for split in ["train", "val", "test"]:
        group = "train" if split == "train" else "other"
        pool = pools[split]
        rows = []
        for number in range(LETTERS_COUNT[split]):
            need = pool[number % len(pool)]  # потребности идут по кругу, поэтому их примерно поровну
            template_id = generator.choice(TEMPLATES_OF_SPLIT[split])
            nominative, accusative = need["noun"]
            main_sentence = TEMPLATES[template_id].format(nom=nominative, acc=accusative, phrase=need["phrase"])
            slots = make_slots(generator, group)
            letter = make_letter(generator, main_sentence, slots)
            if split == "train" and generator.random() < 0.1:
                letter = add_typo(generator, letter)
            rows.append({"id": split[:2].upper() + str(number + 1).zfill(5), "split": split,
                         "need_id": need["need_id"], "template": template_id, "phrase": need["phrase"],
                         "need_sentence": main_sentence, "letter": letter,
                         "relevant_ids": need["relevant_ids"], "slots": slots})
        write_jsonl(DATA / (split + ".jsonl"), rows)
        all_rows[split] = rows

    # 3. Проверки
    train_phrases = set()
    other_phrases = set()
    for row in all_rows["train"]:
        train_phrases.add(row["phrase"])
    for split in ["val", "test"]:
        for row in all_rows[split]:
            other_phrases.add(row["phrase"])
    train_letters = set()
    other_letters = set()
    for row in all_rows["train"]:
        train_letters.add(row["letter"])
    for split in ["val", "test"]:
        for row in all_rows[split]:
            other_letters.add(row["letter"])
    print("Писем:", {split: len(all_rows[split]) for split in all_rows})
    print("Формулировок исключено из train как похожие на трудный тест:", dropped)
    print("Общих формулировок у train и val/test (должно быть 0):", len(train_phrases & other_phrases))
    print("Одинаковых писем у train и val/test (должно быть 0):", len(train_letters & other_letters))
    print("Пример письма:", all_rows["train"][0]["letter"])


if __name__ == "__main__":
    main()
