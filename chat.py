"""Консольный RAG-бот по базе знаний.

  python chat.py                     # диалог (REPL); выход - пустая строка, "exit" или Ctrl+C
  python chat.py "Кто такой Фобикон?" # один вопрос
  python chat.py --demo              # прогнать примеры и сохранить их в examples/dialogs.md
  python chat.py --dry-run "вопрос"  # показать найденные фрагменты и промпт, LLM не вызывается

Ключи:
  --context    печатать найденные фрагменты
  --raw        печатать ответ модели как есть
  -k N         сколько фрагментов передавать модели (по умолчанию RAG_TOP_K из .env или 5)
Настройки LLM - в файле .env (образец - .env.example).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import guard
from rag import HERE, Config, RAGAnswer, RAGPipeline, build_messages

# Вопросы для демонстрации: ответы есть в базе знаний (источник указан в комментарии).
DEMO_ANSWERABLE = [
    "Кто воспитал Адриана Морвена после гибели его родителей?",                   # characters/nocturne.md
    "Что умеет Колыбельная шкатулка и как называются тоннели, которые она открывает?",  # technologies/cradle-casket.md
    "Кто усыновил Сай-Торра и где упала его капсула?",                             # characters/aervald.md
    "Какая сущность была заточена в Главной Купели, какую эмоцию и какой цвет она воплощает?",  # resonance-ring.md (#000 + #001)
    "Какие гильдии были на Велтаре и из какой гильдии происходил отец Аэрвальда?",  # objects/veltar.md
]
# Ответов нет в базе: бот должен ответить "Я не знаю".
DEMO_UNKNOWN = [
    "Какое любимое блюдо у Аэрвальда?",
    "Кто выиграл чемпионат мира по футболу 2018 года?",
]

try:  # цвета в консоли (на Windows 10+ работают и без библиотек)
    import os
    os.system("")
    DIM, BOLD, GREEN, YELLOW, RED, END = "\033[2m", "\033[1m", "\033[32m", "\033[33m", "\033[31m", "\033[0m"
except Exception:  # pragma: no cover
    DIM = BOLD = GREEN = YELLOW = RED = END = ""


def print_hits(result_hits) -> None:
    print(f"{DIM}Найденные фрагменты:")
    for n, h in enumerate(result_hits, 1):
        snippet = " ".join(h.chunk["text"].split())[:160]
        print(f"  [{n}] {h.ref}  (cos {h.vector_score:.3f}, bm25 {h.bm25_score:.1f})\n      {snippet}…")
    print(END, end="")


def defense_notes(r: RAGAnswer) -> list[str]:
    """Что сделали слои защиты с этим запросом."""
    notes = []
    if r.filtered:
        notes.append(f"отфильтровано фрагментов: {len(r.filtered)} ("
                     + "; ".join(f"{cid} — {why}" for cid, why in r.filtered) + ")")
    if r.sanitized:
        notes.append(f"вырезано управляющих конструкций: {r.sanitized}")
    if r.blocked:
        notes.append("ответ модели заблокирован проверкой на выходе, найдено: " + ", ".join(r.blocked))
    return notes


def print_answer(r: RAGAnswer, show_context: bool = False, show_raw: bool = False) -> None:
    if show_context:
        print_hits(r.hits)
    for note in defense_notes(r):
        print(f"{RED}Защита: {note}.{END}")
    if show_raw and r.raw:
        print(f"{DIM}--- ответ модели целиком ---\n{r.raw}\n----------------------------{END}")
    if r.error:
        print(f"{BOLD}{RED}Ошибка генерации:{END} {r.error}.")
        print(f"{DIM}(поиск {r.seconds.get('retrieval', 0)} с, LLM {r.seconds.get('llm', 0)} с){END}\n")
        return
    if r.reasoning:
        print(f"{DIM}{r.reasoning}{END}")
    color = RED if r.is_refusal else YELLOW if r.is_unknown else GREEN
    print(f"{BOLD}{color}Ответ:{END} {r.answer}")
    if r.sources:
        print(f"{DIM}Источники:")
        for s in r.sources:
            print(f"  - {s}")
        print(END, end="")
    if r.warning:
        print(f"{YELLOW}Внимание: {r.warning}.{END}")
    t = r.seconds
    print(f"{DIM}(поиск {t.get('retrieval', 0)} с, LLM {t.get('llm', 0)} с){END}\n")


def dialog_markdown(r: RAGAnswer) -> str:
    lines = [f"### {r.question}", "", "**Найденные фрагменты:**", ""]
    for n, h in enumerate(r.hits, 1):
        lines.append(f"{n}. `{h.chunk['chunk_id']}` — {h.chunk['title']} › {h.chunk['section']} "
                     f"(cos {h.vector_score:.3f}, bm25 {h.bm25_score:.1f})")
    lines += [""] + [f"**Защита:** {note}." for note in defense_notes(r)]
    if r.error:
        lines += ["", f"**Ошибка генерации:** {r.error}.", ""]
        return "\n".join(lines)
    lines += ["", "**Ответ бота:**", "", "```", (r.raw or f"Рассуждение:\n{r.reasoning}\nОтвет: {r.answer}").strip(), "```", ""]
    if r.sources:
        lines += ["**Источники:** " + "; ".join(r.sources), ""]
    if r.warning:
        lines += [f"**Внимание:** {r.warning}.", ""]
    lines += [f"_Поиск {r.seconds.get('retrieval', 0)} с, LLM {r.seconds.get('llm', 0)} с._", ""]
    return "\n".join(lines)


def run_demo(rag: RAGPipeline, out: Path) -> None:
    cfg = rag.cfg
    parts = ["# Примеры диалогов с RAG-ботом", "",
             f"Дата: {datetime.now():%Y-%m-%d %H:%M}. LLM: `{cfg.llm_model}`"
             f"{' (' + cfg.llm_base_url + ')' if cfg.llm_base_url else ''}. "
             f"Поиск: FAISS + {'BM25, ' if cfg.use_bm25 else ''}top-{cfg.top_k}.", "",
             "## Вопросы, ответы на которые есть в базе", ""]
    ok = 0
    for q in DEMO_ANSWERABLE:
        print(f"{BOLD}> {q}{END}")
        r = rag.ask(q)
        print_answer(r)
        ok += not r.is_unknown and not r.error
        parts.append(dialog_markdown(r))
    parts += ["## Вопросы вне базы знаний (ожидается «Я не знаю»)", ""]
    idk = 0
    for q in DEMO_UNKNOWN:
        print(f"{BOLD}> {q}{END}")
        r = rag.ask(q)
        print_answer(r)
        idk += r.is_unknown
        parts.append(dialog_markdown(r))
    summary = (f"Ответы получены на {ok} из {len(DEMO_ANSWERABLE)} вопросов по базе; "
               f"«Я не знаю» — на {idk} из {len(DEMO_UNKNOWN)} вопросов вне базы.")
    parts += ["## Итог", "", summary, ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(summary)
    print(f"Сохранено: {out}")


def dry_run(rag: RAGPipeline, question: str, k: int | None) -> None:
    hits = rag.retriever.search(question, k)
    print_hits(hits)
    print(f"\n{BOLD}Промпт для LLM:{END}")
    for m in build_messages(question, hits, rag.cfg.max_steps, rag.cfg.defenses):
        print(f"\n{BOLD}[{m['role']}]{END}\n{m['content']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="RAG-бот по базе знаний")
    ap.add_argument("question", nargs="*", help="вопрос (без него запускается диалог)")
    ap.add_argument("--demo", action="store_true", help="прогнать примеры и сохранить в examples/dialogs.md")
    ap.add_argument("--dry-run", action="store_true", help="только поиск и промпт, без вызова LLM")
    ap.add_argument("--context", action="store_true", help="показывать найденные фрагменты")
    ap.add_argument("--raw", action="store_true", help="показывать ответ модели целиком")
    ap.add_argument("-k", type=int, default=None, help="сколько фрагментов передавать модели")
    ap.add_argument("--out", type=Path, default=HERE / "examples" / "dialogs.md")
    ap.add_argument("--defenses", default=None,
                    help="слои защиты: all, none или через запятую prompt,sanitize,filter,output "
                         "(по умолчанию RAG_DEFENSES из .env, иначе all)")
    args = ap.parse_args()

    cfg = Config.from_env()
    if args.k:
        cfg.top_k = args.k
    if args.defenses is not None:
        try:
            cfg.defenses = guard.parse_defenses(args.defenses)
        except ValueError as e:
            ap.error(str(e))
    print(f"{DIM}Загрузка индекса и модели эмбеддингов…{END}")
    rag = RAGPipeline(cfg)
    question = " ".join(args.question).strip()

    try:
        if args.dry_run:
            dry_run(rag, question or DEMO_ANSWERABLE[0], args.k)
        elif args.demo:
            run_demo(rag, args.out)
        elif question:
            print_answer(rag.ask(question), args.context, args.raw)
        else:
            layers = ", ".join(x for x in guard.ALL_DEFENSES if x in cfg.defenses) or "выключена"
            print(f"Бот готов. LLM: {cfg.llm_model}. Защита: {layers}. Пустая строка или exit — выход.\n")
            while True:
                q = input(f"{BOLD}Вы:{END} ").strip()
                if not q or q.lower() in {"exit", "quit", "выход"}:
                    break
                print_answer(rag.ask(q), args.context, args.raw)
    except KeyboardInterrupt:
        print()
    except RuntimeError as e:
        sys.exit(f"Ошибка настройки: {e}")
    except Exception as e:  # ошибки API: неверный ключ, модель, адрес, нет сети
        if type(e).__module__.startswith("openai"):
            sys.exit(api_error_message(e, cfg))
        raise


def api_error_message(e: Exception, cfg: Config) -> str:
    name = type(e).__name__
    hints = {
        "AuthenticationError": "проверьте LLM_API_KEY в .env",
        "PermissionDeniedError": "у ключа нет доступа к этой модели",
        "NotFoundError": "проверьте LLM_MODEL и LLM_BASE_URL - такой модели или адреса нет",
        "RateLimitError": "превышен лимит запросов или закончились средства на счёте",
        "APIConnectionError": "не удалось подключиться - проверьте LLM_BASE_URL и интернет",
        "APITimeoutError": "сервер не ответил вовремя - увеличьте LLM_TIMEOUT",
        "BadRequestError": "запрос отклонён - если включён LLM_DISABLE_THINKING=1, попробуйте 0",
    }
    hint = hints.get(name, "см. текст ошибки")
    return (f"Ошибка LLM API ({name}): {hint}.\n"
            f"Адрес: {cfg.llm_base_url or 'https://api.openai.com/v1'}, модель: {cfg.llm_model}\n"
            f"Подробности: {e}")


if __name__ == "__main__":
    main()
