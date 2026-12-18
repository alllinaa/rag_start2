"""Извлечение параметров заявки из письма. Нейросети здесь нет: регулярные выражения и словари.

  python extract.py     – проверка качества (precision, recall, F1 по полям) на тестовых письмах
                          результат: results/extraction.txt

Что извлекаем:
  extract_fields(письмо)        – сведения о заказе: количество, фасовка, срок, город, организация, контакт, телефон, e-mail
  extract_requirements(письмо)  – требования к продукту: материалы, форма (клей, плёнка...), область применения, условия
"""
import re

from common import DATA, read_jsonl, save_text

MONTHS = "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"

# Шаблоны поиска (регулярные выражения). Часть письма, которую нужно вытащить, стоит в круглых скобках.
PACKAGING = r"((?:металлическ\w+ )?(?:бочк|вёдр|ведр|канистр|банк|мешк)\w* по \d+ (?:кг|л))"
QUANTITY = r"(\d+(?:[.,]\d+)?\s*(?:кг|т|л))(?!\w)"
DEADLINE = r"((?:до|к|не позднее) \d{1,2} (?:" + MONTHS + r")|в течение (?:месяца|\w+ (?:недель|дней)))"
CITY = r"(?:Доставка в г\.|Адрес поставки:)\s*([А-ЯЁ][а-яё\-]+(?: [А-ЯЁ][а-яё\-]+)?)"
ORGANIZATION = r"((?:ООО|АО|ПАО|ЗАО|ИП) «[^»]+»)"
CONTACT = r"([А-ЯЁ][а-яё]+ [А-ЯЁ]\.[А-ЯЁ]\.)"
PHONE = r"(\+?[78][\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2})"
EMAIL = r"([\w.\-]+@[\w\-]+\.[\w.\-]+)"

FIELDS = ["quantity", "packaging", "deadline", "city", "organization", "contact", "phone"]


def find_first(pattern, text):
    """Первое найденное по шаблону или пустая строка."""
    match = re.search(pattern, text)
    if match is None:
        return ""
    return match.group(1).strip()


def extract_fields(letter):
    fields = {}
    fields["packaging"] = find_first(PACKAGING, letter)
    # Фасовку («бочки по 50 кг») убираем из текста, иначе «50 кг» будет принято за количество заказа
    text = letter
    if fields["packaging"] != "":
        text = letter.replace(fields["packaging"], " ")
    fields["quantity"] = find_first(QUANTITY, text)
    fields["deadline"] = find_first(DEADLINE, letter)
    fields["city"] = find_first(CITY, letter)
    fields["organization"] = find_first(ORGANIZATION, letter)
    fields["contact"] = find_first(CONTACT, letter)
    fields["phone"] = find_first(PHONE, letter)
    fields["email"] = find_first(EMAIL, letter)
    return fields


def quantity_to_number(quantity):
    """«1,5 т» -> (1.5, 'т'). Если количества нет, вернёт (None, '')."""
    match = re.match(r"(\d+(?:[.,]\d+)?)\s*(кг|т|л)", quantity)
    if match is None:
        return None, ""
    return float(match.group(1).replace(",", ".")), match.group(2)


# Требования к продукту (словари) 
MATERIALS = {
    "резина": r"резин",
    "металл": r"металл|сталь|стали|алюмин|титан|дюраль|дуралюмин",
    "дерево": r"дерев|древесин|фанер|дсп",
    "кожа": r"кож",
    "ткань": r"ткан|текстил",
    "пластик": r"пластик|пластмасс|оргстекл|пвх",
    "бетон": r"бетон",
    "керамика": r"керамик|плитк",
    "бумага": r"бумаг|картон",
    "пенопласт": r"пенопласт",
    "композиты": r"композит|стеклопласт|углепласт|стеклотекстолит",
}
PRODUCT_FORMS = {
    "клей": r"клей|клеев",
    "плёнка": r"пл[её]нк|пл[её]ночн",
    "мастика": r"мастик",
    "связующее": r"связующ",
}
INDUSTRIES = {
    "авиация": r"авиац|самол[её]т|вертол[её]т|авиастро",
    "космос": r"космическ|ракет",
    "автомобильная": r"автомоб|кузов|тормоз",
    "судостроение": r"судо|лодк|катер|морск",
    "обувь": r"обув|подошв|каблук|ботин",
    "строительство": r"строит|кровл|плитк|линолеум|фундамент|бетон|оконн",
    "электроника": r"электрон|свч|электроизол|обмотк|катушк",
    "мебель": r"мебел|поролон",
}
CONDITIONS = {
    "высокая температура": r"теплостойк|нагрев|жар|\d+\s*(?:°|градус)",
    "морская вода": r"морск|солён|солен",
    "вибрации": r"вибрац",
    "влага": r"влаг|гидроизол",
}


def find_names(dictionary, text):
    """Названия из словаря, ключевые слова которых встретились в тексте."""
    found = []
    for name in dictionary:
        if re.search(dictionary[name], text):
            found.append(name)
    return found


def extract_requirements(letter):
    text = letter.lower()
    return {
        "materials": find_names(MATERIALS, text),
        "product_form": find_names(PRODUCT_FORMS, text),
        "industry": find_names(INDUSTRIES, text),
        "conditions": find_names(CONDITIONS, text),
        "temperature": re.findall(r"(\d+)\s*(?:°|градус)", text),
    }


# Проверка качества
def evaluate_extraction(rows):
    """Сравниваем извлечённое с тем, что записано в письме при создании (rows[i]['slots']).
    Поле считается «есть в письме», если его значение встречается в тексте письма."""
    counts = {}
    for field in FIELDS:
        counts[field] = {"tp": 0, "fp": 0, "fn": 0}
    for row in rows:
        letter = row.get("letter", row.get("query"))
        found = extract_fields(letter)
        for field in FIELDS:
            gold = row["slots"][field]
            if gold not in letter:
                gold = ""  # в этом письме поле не упоминалось
            if gold != "" and found[field] == gold:
                counts[field]["tp"] += 1
            else:
                if found[field] != "":
                    counts[field]["fp"] += 1
                if gold != "":
                    counts[field]["fn"] += 1
    lines = [f"{'поле':<14}{'precision':>10}{'recall':>8}{'F1':>7}{'писем с полем':>15}"]
    total = {"tp": 0, "fp": 0, "fn": 0}
    for field in FIELDS:
        tp, fp, fn = counts[field]["tp"], counts[field]["fp"], counts[field]["fn"]
        lines.append(format_line(field, tp, fp, fn))
        total["tp"] += tp
        total["fp"] += fp
        total["fn"] += fn
    lines.append(format_line("все поля", total["tp"], total["fp"], total["fn"]))
    return "\n".join(lines)


def format_line(name, tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return f"{name:<14}{precision:>10.3f}{recall:>8.3f}{f1:>7.3f}{tp + fn:>15}"


if __name__ == "__main__":
    lines = []
    for title, file_name in [("Синтетический тест (500 писем)", "test.jsonl"), ("Трудный тест (144 письма)", "hard_test.jsonl")]:
        lines.append(title)
        lines.append(evaluate_extraction(read_jsonl(DATA / file_name)))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    save_text("extraction", text)
