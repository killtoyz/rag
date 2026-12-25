"""Замена названий DC на вымышленные по словарю knowledge_base/terms_map.json.

Словарь содержит только начальные формы ("Супермен", "Криптон"), а в текстах встречаются
падежные ("Супермена", "на Криптоне"). Поэтому для каждой пары строятся параллельные формы
во всех падежах и числах:
  * обычные русские слова склоняет pymorphy3 ("Лига" -> "Коалиция": "Лиги" -> "Коалиции");
  * выдуманные слова склоняются по типу окончания ("Аэрвальд" как "Тенебрук", "Хельга" как "Марта");
  * в составных названиях склоняются ведущие прилагательные и главное существительное,
    а зависимые слова остаются как есть ("Кризиса на Бесконечных Землях" ->
    "Раскола Тысячи Граней"); в именах "Имя Фамилия" склоняются оба слова, кроме
    несклоняемых женских фамилий ("Марты Кент" -> "Хельги Вейл").
Если у одной формы оригинала несколько возможных падежей с разными заменами
("Лоис" -> "Тесса/Тессы/Тессе/Тессу..."), падеж выбирается по предлогу перед словом.

Запуск:
  python replace_terms.py                      # заменить на месте в knowledge_base/
  python replace_terms.py --dst kb_replaced    # записать в другую папку
  python replace_terms.py --dry-run            # только отчёт

Отчёт replace_report.md: все выполненные замены и места, где падеж выбран неоднозначно.
README.md, terms_map.json и файлы без расширения .md не меняются.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import pymorphy3

MORPH = pymorphy3.MorphAnalyzer()
CASES = ["nomn", "gent", "datv", "accs", "ablt", "loct", "loc2"]
VOWELS = "аеёиоуыэюя"
VELAR_SIB = "гкхжшщч"
SIB_C = "жшщчц"
ADJ_ENDINGS = ("ый", "ий", "ой", "ая", "яя", "ое", "ее", "ые", "ие")
TITLES = {"мистер", "мисс", "доктор", "капитан", "профессор", "король", "королева", "граф", "мадам", "леди", "лорд",
          "кид", "брат", "сестра", "отец", "мать", "бабушка", "дядюшка", "тётушка", "папа", "мама", "генерал"}
GREEK_TAILS = {"альфа", "бета", "гамма", "дельта", "омега", "каппа", "сигма", "прайм"}
SERVICE = {"на", "в", "во", "при", "и", "де", "ван", "фон", "аль", "ибн", "из", "с", "о", "за", "без", "для", "у", "от", "до", "к", "по"}

# Предлоги -> допустимые падежи
PREP_CASES = {
    **{p: {"gent"} for p in "без для до из от у около после против среди вокруг кроме возле вместо "
                             "из-за из-под ради напротив мимо внутри вне посреди вдоль позади "
                             "внутрь вглубь сверх между".split()},
    **{p: {"datv"} for p in "к ко по благодаря вопреки навстречу согласно".split()},
    **{p: {"accs"} for p in "про через сквозь".split()},
    **{p: {"loct"} for p in "о об обо при".split()},
    **{p: {"loct", "loc2", "accs"} for p in "в во на".split()},
    **{p: {"ablt", "accs"} for p in "за под".split()},
    **{p: {"ablt", "gent"} for p in "с со".split()},
    **{p: {"ablt"} for p in "над перед передо".split()},
}
# Порядок предпочтения, если контекст не помог
PREFERENCE = ["nomn", "gent", "accs", "datv", "ablt", "loct", "loc2"]


# ------------------------------------------------------------------ слова

def is_cyr(w: str) -> bool:
    return bool(re.search("[а-яё]", w, re.I))


def known_parses(word: str):
    """Разборы из словаря (без угадывания по окончанию)."""
    return [p for p in MORPH.parse(word.lower()) if p.is_known]


def restore_case(template: str, word: str) -> str:
    """Переносит регистр шаблона ("Тенебрук", "ТЕНЕБРУК") на словоформу."""
    if template.isupper() and len(template) > 1:
        return word.upper()
    parts_t, parts_w = template.split("-"), word.split("-")
    if len(parts_t) == len(parts_w):
        return "-".join(w[:1].upper() + w[1:] if t[:1].isupper() else w
                        for t, w in zip(parts_t, parts_w))
    return word[:1].upper() + word[1:] if template[:1].isupper() else word


def fix_spelling(stem: str, ending: str) -> str:
    """Правила правописания: после г/к/х/ж/ш/щ/ч не пишется "ы", после ж/ш/щ/ч/ц безударное "о" -> "е"."""
    last = stem[-1:].lower()
    if last in VELAR_SIB and ending.startswith("ы"):
        ending = "и" + ending[1:]
    if last in SIB_C and ending in ("ом", "ой", "ого", "ому") and last != "ц":
        ending = "е" + ending[1:]
    if last == "ц" and ending == "ов":
        ending = "ев"
    return stem + ending


def word_kind(word: str, hint: str | None = None) -> str:
    """'adj' или 'noun'."""
    w = word.lower()
    ks = known_parses(w)
    if ks and w.endswith(ADJ_ENDINGS) and any(p.tag.POS in ("ADJF", "PRTF") and "nomn" in p.tag for p in ks):
        return "adj"
    if ks:
        best = ks[0]
        if best.tag.POS in ("ADJF", "PRTF") and "nomn" in best.tag:
            return "adj"
        if any(p.tag.POS in ("ADJF", "PRTF") and "nomn" in p.tag for p in ks) and \
                not any(p.tag.POS == "NOUN" and "nomn" in p.tag for p in ks):
            return "adj"
        return "noun"
    if w.endswith(("ый", "ая", "яя", "ое", "ее", "ые")) or w.endswith(("ский", "цкий", "ной", "ный", "ейший", "айший")):
        return "adj"
    if w.endswith(("ий", "ой")):
        if hint:
            return hint
        best = MORPH.parse(w)[0]
        return "adj" if best.tag.POS in ("ADJF", "PRTF") and best.score > 0.3 else "noun"
    return "noun"


def gender_of(word: str, default: str = "masc") -> str:
    ks = known_parses(word)
    for p in ks:
        if p.tag.POS == "NOUN" and p.tag.gender:
            return p.tag.gender
    w = word.lower()
    if w.endswith(("а", "я")):
        return "femn"
    return default


def number_of(word: str) -> str:
    ks = known_parses(word)
    if ks:
        noun = [p for p in ks if p.tag.POS in ("NOUN", "ADJF", "PRTF") and "nomn" in p.tag]
        if noun and all("plur" in p.tag for p in noun):
            return "plur"
        return "sing"
    w = word.lower()
    if w.endswith(("ые", "ие")):
        return "plur"
    if w.endswith(("цы", "ны", "ты", "ры", "лы", "ки", "ги", "ии")) and len(w) > 4:
        return "plur"
    return "sing"


# --- склонение выдуманных существительных по типу окончания

NOUN_TABLES = {
    # sing: nomn gent datv accs(inan) accs(anim) ablt loct | plur: ...
    "hard": (["", "а", "у", "", "а", "ом", "е"], ["ы", "ов", "ам", "ы", "ов", "ами", "ах"]),
    "j":    (["й", "я", "ю", "й", "я", "ем", "е"], ["и", "ев", "ям", "и", "ев", "ями", "ях"]),
    "ij":   (["й", "я", "ю", "й", "я", "ем", "и"], ["и", "ев", "ям", "и", "ев", "ями", "ях"]),
    "a":    (["а", "ы", "е", "у", "у", "ой", "е"], ["ы", "", "ам", "ы", "", "ами", "ах"]),
    "ya":   (["я", "и", "е", "ю", "ю", "ей", "е"], ["и", "ь", "ям", "и", "ь", "ями", "ях"]),
    "ia":   (["я", "и", "и", "ю", "ю", "ей", "и"], ["и", "й", "ям", "и", "й", "ями", "ях"]),
    "soft_m": (["ь", "я", "ю", "ь", "я", "ем", "е"], ["и", "ей", "ям", "и", "ей", "ями", "ях"]),
    "soft_f": (["ь", "и", "и", "ь", "ь", "ью", "и"], ["и", "ей", "ям", "и", "ей", "ями", "ях"]),
    "o":    (["о", "а", "у", "о", "о", "ом", "е"], ["а", "", "ам", "а", "", "ами", "ах"]),
}
PLURAL_TABLES = {  # для выдуманных слов, данных во множественном числе
    "pl_y": ["ы", "ов", "ам", "ы", "ов", "ами", "ах"],
    "pl_i": ["и", "ов", "ам", "и", "ов", "ами", "ах"],
}


def noun_class(w: str, gender: str) -> tuple[str, str]:
    """(класс, основа) для выдуманного существительного."""
    lw = w.lower()
    if lw.endswith("ия"):
        return "ia", w[:-1]
    if lw.endswith("ий"):
        return "ij", w[:-1]
    if lw.endswith("й"):
        return "j", w[:-1]
    if lw.endswith("а"):
        return "a", w[:-1]
    if lw.endswith("я"):
        return "ya", w[:-1]
    if lw.endswith("ь"):
        return ("soft_f" if gender == "femn" else "soft_m"), w[:-1]
    if lw[-1:] in "еиоуыэю" or lw[-1:] in "aeiou":
        return "indecl", w
    if lw.endswith("ец") and len(lw) > 4 and lw[-3] in VOWELS:
        return "hard", w[:-2] + "йц"  # "-иец" -> "-ийца"
    if lw.endswith("ец") and len(lw) > 4:
        return "hard", w[:-2] + "ц"
    return "hard", w


def predicted_form(w: str, case: str, number: str, anim: bool, gender: str, key_number: str) -> str | None:
    """Форма по предсказанию pymorphy - только если он уверенно видит существительное
    нужного числа и рода (для "Аэрвальд" он ошибается, поэтому без проверки не используем)."""
    for p in MORPH.parse(w.lower())[:3]:
        t = p.tag
        if t.POS != "NOUN" or "nomn" not in t or key_number not in t:
            continue
        if key_number == "sing" and t.gender != gender:
            continue
        gr = {case, number if key_number == "sing" else "plur"}
        if case == "accs":
            gr.add("anim" if anim else "inan")
        f = p.inflect(gr) or (case == "accs" and p.inflect({case, number}))
        if f:
            return f.word
    return None


def invented_noun_form(w: str, case: str, number: str, anim: bool, gender: str, key_number: str) -> str:
    lw = w.lower()
    if key_number == "plur" or (lw[-1:] in SIB_C and not lw.endswith("ец")):
        f = predicted_form(w, case, number, anim, gender, key_number)
        if f:
            return f
    if key_number == "plur":
        if lw[-1:] not in "ыи" or case == "nomn" or (case == "accs" and not anim):
            return w
        stem = w[:-1]
        soft = lw.endswith("и") and lw[-2:-1] not in VELAR_SIB
        ending = {"gent": "ей" if soft else "ов", "accs": "ей" if soft else "ов",
                  "datv": "ям" if soft else "ам", "ablt": "ями" if soft else "ами",
                  "loct": "ях" if soft else "ах"}[case]
        return fix_spelling(stem, ending)
    cls, stem = noun_class(w, gender)
    if cls == "indecl":
        return w
    sing, plur = NOUN_TABLES[cls]
    tab = sing if number == "sing" else plur
    col = {"nomn": 0, "gent": 1, "datv": 2, "accs": 4 if anim else 3, "ablt": 5, "loct": 6}[case]
    if number == "sing" and case == "nomn":
        return w
    if cls == "hard" and stem != w and number == "sing" and case == "nomn":
        return w
    return fix_spelling(stem, tab[col])


def adj_form(w: str, case: str, number: str, gender: str | None = None, anim: bool = False) -> str:
    """Прилагательное: сначала pymorphy (он хорошо угадывает прилагательные), потом таблица."""
    parses = MORPH.parse(w.lower())
    adj = [p for p in parses if p.tag.POS in ("ADJF", "PRTF") and "nomn" in p.tag]
    other = [p for p in parses if p.tag.POS not in ("ADJF", "PRTF") and "nomn" in p.tag]
    for p in adj + other:
        base = {case, number}
        if number == "sing" and p.tag.gender:
            base.add(p.tag.gender)
        tries = [base | {"anim" if anim else "inan"}, base] if case == "accs" else [base]
        for gr in tries:
            f = p.inflect(gr)
            if f:
                return restore_case(w, f.word)
    return w


def head_declines(head: str, tail: str) -> bool:
    """В слове через дефис склоняется первая часть, если вторая - номер/латиница
    ("Земля-0", "Грань-2") или если первая - обычное склоняемое существительное, а вторая -
    имя-приложение ("Земля-Альфа", "Грань-Каппа")."""
    if not is_cyr(head):
        return False
    return not is_cyr(tail) or tail.lower() in GREEK_TAILS


def word_form(w: str, kind: str, case: str, number: str, anim: bool, gender: str, key_number: str) -> str:
    """Форма одного слова. Для словарных слов - pymorphy, для выдуманных - таблицы."""
    form = _word_form(w, kind, case, number, anim, gender, key_number)
    if form.lower().endswith("йк") and w.lower().endswith(("йка", "йки")):
        form = form[:-2] + "ек"  # беглый гласный: "эвмерийка" -> "эвмериек"
    return form


def _word_form(w: str, kind: str, case: str, number: str, anim: bool, gender: str, key_number: str) -> str:
    if case == "loc2":
        # Второй предложный ("в аду") есть только у некоторых словарных слов, у остальных - обычный.
        nouns = [p for p in known_parses(w) if p.tag.POS == "NOUN" and "nomn" in p.tag] if is_cyr(w) and "-" not in w else []
        f = nouns[0].inflect({"loc2", number}) if nouns and kind == "noun" else None
        if f and f.word != (nouns[0].inflect({"loct", number}) or f).word:
            return restore_case(w, f.word)
        case = "loct"
    if not is_cyr(w):
        return w
    if "-" in w:
        head, tail = w.split("-", 1)
        if head_declines(head, tail):  # "Земля-0" -> "Земли-0", "Земля-Альфа" -> "Земле-Альфа"
            return word_form(head, kind, case, number, anim, gender, key_number) + "-" + tail
        head, tail = w.rsplit("-", 1)
        if is_cyr(tail):  # "Кал-Эл" -> "Кал-Эла", "Чудо-Женщина" -> "Чудо-Женщины"
            return head + "-" + word_form(tail, kind, case, number, anim, gender, key_number)
        return w
    if kind == "adj":
        return adj_form(w, case, number, anim=anim)
    ks = [p for p in known_parses(w) if p.tag.POS == "NOUN" and "nomn" in p.tag
          and ("Fixd" not in p.tag)]
    if ks:
        # Предпочтение - разбор нужного числа и не "фамилия" для обычных слов.
        ks.sort(key=lambda p: (key_number not in p.tag, "Surn" in p.tag, -p.score))
        p = ks[0]
        gr = {case, number if "Pltm" not in p.tag and "Sgtm" not in p.tag else p.tag.number}
        f = p.inflect({g for g in gr if g})
        if f:
            return restore_case(w, f.word)
    if any("Fixd" in p.tag for p in known_parses(w)):
        return w
    return restore_case(w, invented_noun_form(w, case, number, anim, gender, key_number))


# ------------------------------------------------------------------ фразы

def can_be_nominative_noun(w: str) -> bool:
    """Может ли слово быть существительным в именительном падеже (выдуманное - может)."""
    ks = known_parses(w.split("-")[-1])
    if not ks:
        return True
    return any(p.tag.POS == "NOUN" and "nomn" in p.tag
               and not ({"Name", "Surn", "Patr"} & set(str(p.tag).replace(" ", ",").split(","))) for p in ks)


def phrase_plan(words: list[str], name_like: bool) -> list[tuple[str, bool]]:
    """Для каждого слова фразы: (вид слова, склоняется ли).
    Склоняются согласованные прилагательные и главное существительное; всё после главного
    слова (родительный падеж, предлоги) остаётся как есть. Прилагательное, за которым не идёт
    согласуемое существительное, само считается главным словом ("Ловчий Веков")."""
    plan = []
    head_found = False
    for i, w in enumerate(words):
        if not is_cyr(w) or w.lower() in SERVICE:
            plan.append(("noun", False))
            if w.lower() in SERVICE:
                head_found = True
            continue
        kind = word_kind(w)
        if name_like:
            plan.append((kind, True))
            continue
        if head_found:
            plan.append((kind, False))
            continue
        plan.append((kind, True))
        if kind == "adj":
            nxt = next((x for x in words[i + 1:] if is_cyr(x)), None)
            if nxt is None or nxt.lower() in SERVICE or not (word_kind(nxt) == "adj" or can_be_nominative_noun(nxt)):
                head_found = True
        else:
            head_found = True
    return plan


def is_name_like(words: list[str]) -> bool:
    """Фраза вида "Имя Фамилия": все слова с заглавной, это не прилагательные, и каждое слово
    либо не знакомо словарю (выдуманное), либо помечено в нём как имя/фамилия."""
    cores = [strip_punct(w)[1] for w in words]
    if len(cores) < 2 or not all(c[:1].isupper() for c in cores):
        return False
    if cores[0].lower() in TITLES and len(cores) == 2 and word_kind(cores[1]) != "adj":
        return True  # "Мистер Чудо", "Доктор Фэйт", "Бабушка Добро"
    name_parts = 0
    for c in cores:
        if word_kind(c) == "adj" or c.lower() in SERVICE:
            return False
        ks = known_parses(c.split("-")[-1])
        if not ks or any(("Name" in p.tag or "Surn" in p.tag or "Patr" in p.tag) for p in ks):
            name_parts += 1
    return name_parts > 0


def strip_punct(w: str) -> tuple[str, str, str]:
    m = re.match(r"^([«\"'(]*)(.*?)([»\"'),.:;!?]*)$", w)
    return m.group(1), m.group(2), m.group(3)


def female_surname_fixed(core: str, gender: str, i: int) -> bool:
    """Женская фамилия на согласный не склоняется: "Марты Кент"."""
    return i > 0 and gender == "femn" and core.lower()[-1:] not in "ая"


def decline_words(words: list[str], positions: set[int], plan, case, number, anim, gender, key_number) -> str:
    out = []
    for i, w in enumerate(words):
        pre, core, post = strip_punct(w)
        if i in positions and core:
            core = word_form(core, plan[i][0], case, number, anim, gender, key_number)
        out.append(pre + core + post)
    return " ".join(out)


def natural_positions(words: list[str], name_like: bool, gender: str) -> tuple[list, set[int]]:
    """План слов и позиции, которые склоняются в обычной речи."""
    cores = [strip_punct(w)[1] for w in words]
    plan = phrase_plan(cores, name_like)
    pos = {i for i, (kind, declines) in enumerate(plan) if declines}
    if name_like:
        pos = {i for i in pos if not female_surname_fixed(cores[i], gender, i)}
    return plan, pos


def phrase_gender(phrase: str) -> str:
    words = [strip_punct(w)[1] for w in phrase.split()]
    plan = phrase_plan(words, False)
    for w, (kind, declines) in zip(words, plan):
        if declines and kind == "noun":
            return gender_of(w.split("-")[-1])
    return "masc"


def phrase_number(phrase: str) -> str:
    words = [strip_punct(w)[1] for w in phrase.split()]
    plan = phrase_plan(words, False)
    for w, (kind, declines) in zip(words, plan):
        if declines and kind == "noun":
            return number_of(w.split("-")[-1])
    return number_of(words[0])


def paradigm(orig: str, fake: str) -> dict[str, list[tuple[str, str]]]:
    """Форма оригинала -> список (падеж, форма замены)."""
    ow, fw = orig.split(), fake.split()
    o_name = is_name_like(ow)
    f_name = o_name and len(ow) == len(fw) and all(strip_punct(w)[1][:1].isupper() for w in fw)
    first = strip_punct(ow[0])[1]
    o_gender = gender_of(first) if o_name else phrase_gender(orig)
    f_gender = o_gender if f_name else phrase_gender(fake)
    key_number = phrase_number(orig)
    f_number = phrase_number(fake)
    if key_number == "plur" and strip_punct(fw[-1])[1].lower()[-1:] in "ыи" and not known_parses(strip_punct(fw[0])[1]):
        f_number = "plur"  # выдуманное слово во множественном числе: "Охотники" -> "Взыскатели"
    o_plan, o_pos = natural_positions(ow, o_name, o_gender)
    f_plan, f_pos = natural_positions(fw, f_name, f_gender)

    # В именах части иногда не склоняют ("Абин Сура", "Марты Кент") - перебираем такие варианты.
    if o_name and f_name and len(ow) <= 3:
        masks = [set(c) for r in range(len(o_pos) + 1) for c in combinations(sorted(o_pos), r)]
    else:
        masks = [o_pos]
    numbers = ["plur"] if key_number == "plur" else ["sing", "plur"]
    head_cores = [strip_punct(ow[i])[1].split("-")[-1] for i in sorted(o_pos) if o_plan[i][0] == "noun"]
    if key_number == "sing" and head_cores:
        nom = [p for p in known_parses(head_cores[0]) if p.tag.POS == "NOUN" and "nomn" in p.tag]
        if nom and "Sgtm" in nom[0].tag:
            numbers = ["sing"]  # "ад", "синева": множественного числа нет
    # Одушевлённость берём у главного слова оригинала, если оно есть в словаре
    # ("Криптон" неодушевлённый: "на Криптон" -> "на Велтар", а не "на Велтара").
    anims = (True, False)
    for i in sorted(o_pos):
        core = strip_punct(ow[i])[1].split("-")[-1]
        nouns = [p for p in known_parses(core) if p.tag.POS == "NOUN" and p.tag.animacy]
        if nouns and o_plan[i][0] == "noun":
            anims = ("anim" in nouns[0].tag,)
            break
    result: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for mask in sorted(masks, key=len, reverse=True):
        for number, case, anim in product(numbers, CASES, anims):
            if case != "accs" and anim != anims[0]:
                continue
            o = decline_words(ow, mask, o_plan, case, number, anim, o_gender, key_number)
            if f_name:
                # Слово замены склоняется, если склоняется соответствующее слово оригинала,
                # а напротив несклоняемого слова оригинала - по обычным правилам.
                o_declinable = {i for i in o_pos
                                if strip_punct(ow[i])[1].lower()[-1:] not in "оеиуюэ"
                                and word_form(strip_punct(ow[i])[1], o_plan[i][0], "gent",
                                              "sing", True, o_gender, key_number)
                                != strip_punct(ow[i])[1]}
                positions = (mask & f_pos) | (f_pos - o_declinable)
            else:
                positions = f_pos
            f_num = number if f_number != "plur" else "plur"
            f = decline_words(fw, positions, f_plan, case, f_num, anim, f_gender, f_number)
            tag = f"{case}/{number}" + ("/anim" if case == "accs" and anim else "/inan" if case == "accs" else "")
            if (tag, f) not in result[o]:
                result[o].append((tag, f))
    # Начальная форма всегда соответствует начальной форме замены.
    pinned = ("nomn/" + key_number, fake)
    result[orig] = [pinned] + [x for x in result[orig] if x != pinned]
    return result


# ------------------------------------------------------------------ замена

def yo_pattern(s: str) -> str:
    out = []
    for ch in s:
        if ch in "её":
            out.append("[её]")
        elif ch in "ЕЁ":
            out.append("[ЕЁ]")
        elif ch == " ":
            out.append(r"\s+")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def first_letter_free(pat: str, form: str) -> str:
    """Для слов со строчной буквы допускаем заглавную в начале предложения."""
    c = form[0]
    if c.isalpha() and c.islower():
        first = "[её]" if c in "её" else re.escape(c)
        alt = "[ЕЁ]" if c in "её" else re.escape(c.upper())
        rest = pat[len(first):] if pat.startswith(first) else pat[len(re.escape(c)):]
        return f"(?:{first}|{alt})" + rest
    return pat


def build_table(terms: dict[str, str]):
    table: dict[str, list[tuple[str, str, str]]] = {}  # нормализованная форма -> [(падеж, замена, ключ)]
    for orig, fake in terms.items():
        if is_cyr(orig):
            forms = paradigm(orig, fake)
        else:
            forms = {orig: [("lat", fake)]}
        for form, options in forms.items():
            norm = form.replace("ё", "е").replace("Ё", "Е")
            if norm in table and len(table[norm][0][2]) >= len(orig):
                continue  # форма уже принадлежит более длинному ключу
            table[norm] = [(c, f, orig) for c, f in options]
    forms = sorted(table, key=len, reverse=True)
    pattern = "|".join(first_letter_free(yo_pattern(f), f) for f in forms)
    regex = re.compile(rf"(?<![\w-])(?:{pattern})(?![\w])")
    return regex, table


def choose(options, prev_word: str):
    if len({f for _, f, _ in options}) == 1:
        return options[0], False
    allowed = PREP_CASES.get(prev_word.lower())
    cands = options
    if allowed:
        narrowed = [o for o in options if o[0].split("/")[0] in allowed]
        if narrowed:
            cands = narrowed
    else:
        no_loc = [o for o in options if not o[0].startswith("loct")]
        cands = no_loc or options
    if len({f for _, f, _ in cands}) == 1:
        return cands[0], False
    # Названия чаще стоят в единственном числе, поэтому оно важнее порядка падежей.
    cands = sorted(cands, key=lambda o: (o[0].split("/")[1] != "sing",
                                         PREFERENCE.index(o[0].split("/")[0])))
    return cands[0], True


def replace_text(text: str, regex, table, log: list, ambiguous: list, source: str) -> str:
    def repl(m: re.Match) -> str:
        found = m.group(0)
        norm = re.sub(r"\s+", " ", found).replace("ё", "е").replace("Ё", "Е")
        options = table.get(norm) or table.get(norm[:1].lower() + norm[1:])
        if not options:
            return found
        prev = re.findall(r"[\w-]+", text[max(0, m.start() - 30):m.start()])
        prev_word = prev[-1] if prev else ""
        (case, fake, key), is_amb = choose(options, prev_word)
        if found[:1].isupper() and fake[:1].islower():
            fake = fake[:1].upper() + fake[1:]
        log.append((found, fake, key, case))
        if is_amb:
            line = text.count("\n", 0, m.start()) + 1
            ctx = " ".join(text[max(0, m.start() - 60):m.end() + 40].split())
            ambiguous.append((source, line, found, fake, [o[1] for o in options], ctx))
        return fake
    return regex.sub(repl, text)


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Замена названий по terms_map.json с учётом падежей")
    ap.add_argument("--src", type=Path, default=here / "knowledge_base")
    ap.add_argument("--dst", type=Path, default=None, help="куда писать (по умолчанию на месте)")
    ap.add_argument("--map", type=Path, default=None, help="словарь (по умолчанию src/terms_map.json)")
    ap.add_argument("--report", type=Path, default=here / "replace_report.md")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    terms = json.loads((args.map or args.src / "terms_map.json").read_text(encoding="utf-8"))
    dst = args.dst or args.src
    regex, table = build_table(terms)

    files = [p for p in sorted(args.src.rglob("*.md")) if p.name.lower() != "readme.md"]
    log, ambiguous = [], []
    fake_hits_before = 0
    for path in files:
        raw = path.read_bytes().decode("utf-8")
        fake_hits_before += sum(raw.count(v) for v in terms.values() if len(v) > 4)
        new = replace_text(raw, regex, table, log, ambiguous, path.relative_to(args.src).as_posix())
        if not args.dry_run:
            out = dst / path.relative_to(args.src)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(new.encode("utf-8"))

    # Остатки: слова, начинающиеся как оригинальные названия, которые не заменились.
    residual = Counter()
    stems = {}
    for orig in terms:
        for w in orig.split():
            if is_cyr(w) and w[:1].isupper() and len(w) >= 4 and w.lower() not in SERVICE:
                stems[w[:max(4, len(w) - 2)]] = orig
    fake_stems = {w[:max(4, len(w) - 2)] for v in terms.values() for w in v.split() if len(w) >= 4}
    for path in files:
        text = (dst / path.relative_to(args.src)).read_text(encoding="utf-8") if not args.dry_run \
            else path.read_text(encoding="utf-8")
        for tok in re.findall(r"[\w-]+", text):
            if any(tok.startswith(fs) for fs in fake_stems):
                continue
            for st in stems:
                if tok.startswith(st):
                    residual[tok] += 1
                    break

    pairs = Counter((f, t) for f, t, _, _ in log)
    lines = ["# Отчёт о замене названий", "",
             f"Файлов: {len(files)}. Замен: {len(log)}. Разных пар форм: {len(pairs)}. "
             f"Неоднозначный выбор падежа: {len(ambiguous)}.", ""]
    lines += ["## Неоднозначные места (проверьте)", ""]
    for src, line, found, fake, opts, ctx in ambiguous:
        lines.append(f"- `{src}:{line}` **{found} → {fake}** (варианты: {', '.join(dict.fromkeys(opts))})  \n  …{ctx}…")
    lines += ["", "## Похожие на оригинальные названия слова, оставшиеся в тексте", ""]
    lines += [f"- {tok} — {n}" for tok, n in residual.most_common()] or ["- нет"]
    lines += ["", "## Все замены", "", "| Было | Стало | Раз |", "|---|---|---|"]
    lines += [f"| {f} | {t} | {n} |" for (f, t), n in sorted(pairs.items(), key=lambda x: (-x[1], x[0]))]
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Файлов: {len(files)}, замен: {len(log)}, неоднозначных: {len(ambiguous)}")
    print(f"Отчёт: {args.report}")
    if fake_hits_before > len(files) * 3:
        print("Внимание: в исходных файлах уже много вымышленных названий - похоже, замена уже выполнялась.")


if __name__ == "__main__":
    main()
