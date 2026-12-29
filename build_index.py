"""Построение векторного индекса базы знаний.

Шаги:
  1. Читает Markdown-статьи из папки базы знаний (README.md пропускает).
  2. Режет их на чанки по токенам модели, стараясь резать по заголовкам и абзацам.
  3. Считает эмбеддинги чанков моделью Qwen3-Embedding-0.6B.
  4. Сохраняет индекс FAISS и метаданные чанков, затем делает пробный поиск.

Запуск:
  python build_index.py
  python build_index.py --kb knowledge_base --out index --chunk-size 500 --overlap 75

Результат в папке index/:
  faiss.index         - векторный индекс (IndexFlatIP, векторы нормализованы => косинусная близость)
  chunks.jsonl        - тексты и метаданные чанков; строка N соответствует вектору N
  index_info.json     - модель, размерность, число чанков, время генерации
  search_examples.md  - пробные запросы и найденные чанки
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

# Инструкция для запросов. Qwen3-Embedding кодирует запросы с инструкцией,
# а документы без неё. Авторы модели советуют писать инструкцию по-английски.
QUERY_PROMPT = (
    "Instruct: Given a question about a fictional universe, "
    "retrieve knowledge base passages that answer the question\nQuery: "
)

# Сначала режем по заголовкам второго и третьего уровня, потом по абзацам,
# строкам и предложениям. Так чанк по возможности остаётся логически цельным.
SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]

# Пробные запросы без имён собственных: они остаются верными и после замены
# названий по terms_map.json. Второй элемент - статья, которая должна найтись.
TEST_QUERIES = [
    ("Кто воспитал мальчика после того, как грабитель убил его родителей?",
     "characters/nocturne.md"),
    ("Почему зелёные кольца долго не действовали на жёлтые предметы?",
     "technologies/resonance-ring.md"),
    ("Какой живой компьютер лечит владельца и открывает тоннели между мирами?",
     "technologies/cradle-casket.md"),
    ("Что изменилось в мире, когда герой вернулся в прошлое, чтобы спасти мать?",
     "events/turnabout.md"),
]

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
FIELD_RE = re.compile(r"^\*\*(.+?):\*\*\s*(.+?)\s*$", re.MULTILINE)


# ---------------------------------------------------------------- модель

def load_model(model_name: str = MODEL_NAME, device: str | None = None):
    """Загружает модель через Sentence-Transformers (при первом запуске скачает ~1,2 ГБ)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    # Чанки не длиннее ~600 токенов, поэтому длинный контекст (32K) не нужен:
    # ограничение экономит память.
    model.max_seq_length = 1024
    return model


def token_counter(tokenizer):
    """Функция длины для сплиттера: число токенов той же модели, что строит эмбеддинги."""
    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return count


# ---------------------------------------------------------------- документы

DOC_SUFFIXES = (".md", ".txt")


def read_documents(kb_dir: Path) -> list[dict]:
    """Читает документы *.md и *.txt. README.md и файлы без расширения пропускает."""
    paths = sorted(p for p in kb_dir.rglob("*") if p.is_file() and p.suffix.lower() in DOC_SUFFIXES)
    return [read_document(p, kb_dir) for p in paths if p.name.lower() != "readme.md"]


def read_document(path: Path, kb_dir: Path) -> dict:
    """Один документ: текст, заголовки и поля карточки."""
    rel = path.relative_to(kb_dir).as_posix()
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    headings = [(m.start(), len(m.group(1)), m.group(2).strip())
                for m in HEADING_RE.finditer(text)]
    h1 = next((h for _, level, h in headings if level == 1), path.stem)
    # Поля карточки вида "**Категория:** персонаж" до первого раздела.
    first_section = next((pos for pos, level, _ in headings if level >= 2), len(text))
    fields = {k.strip(): v.strip() for k, v in FIELD_RE.findall(text[:first_section])}
    return {
        "source": rel,
        "category": path.parent.relative_to(kb_dir).as_posix() or "root",
        "title": h1,
        "fields": fields,
        "headings": headings,
        "text": text,
    }


def section_at(headings: list[tuple[int, int, str]], pos: int) -> str:
    """Раздел (заголовок 2+ уровня), в котором начинается чанк.
    Начало статьи до первого раздела (карточка и вступление) - "Общие сведения"."""
    current = "Общие сведения"
    for start, level, name in headings:
        if start > pos:
            break
        if level >= 2:
            current = name
    return current


def make_splitter(count_tokens, chunk_size: int = 500, overlap: int = 75) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=count_tokens,
        separators=SEPARATORS,
        keep_separator="start",
        add_start_index=True,
    )


def make_chunks(docs: list[dict], splitter: RecursiveCharacterTextSplitter,
                count_tokens) -> list[dict]:
    chunks = []
    for doc in docs:
        text = doc["text"]
        pieces = splitter.create_documents([text])
        for i, piece in enumerate(pieces):
            body = piece.page_content
            start = piece.metadata["start_index"]
            if start < 0:
                start = text.find(body)
            end = start + len(body)
            section = section_at(doc["headings"], start)
            inner = [name for pos, level, name in doc["headings"]
                     if start <= pos < end and level >= 2]
            # В векторе учитываем название статьи и раздела: чанк из середины
            # статьи часто не упоминает, о ком или о чём идёт речь.
            embed_text = f"Статья: {doc['title']}. Раздел: {section}.\n\n{body}"
            chunks.append({
                "vector_id": len(chunks),
                "chunk_id": f"{doc['source']}#{i:03d}",
                "source": doc["source"],
                "category": doc["category"],
                "title": doc["title"],
                "section": section,
                "sections_inside": inner,
                "chunk_index": i,
                "chunks_in_doc": len(pieces),
                "start_char": start,
                "end_char": end,
                "start_line": text.count("\n", 0, start) + 1,
                "end_line": text.count("\n", 0, end) + 1,
                "n_tokens": count_tokens(body),
                "fields": doc["fields"],
                "text": body,
                "embed_text": embed_text,
            })
    return chunks


# ---------------------------------------------------------------- индекс

def save_index(index: faiss.Index, path: Path) -> None:
    # serialize_index + запись средствами Python: работает и с путями
    # не латиницей на Windows, где faiss.write_index может падать.
    np.asarray(faiss.serialize_index(index)).tofile(path)


def load_index(path: Path) -> faiss.Index:
    return faiss.deserialize_index(np.fromfile(path, dtype=np.uint8))


def load_chunks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def search(query: str, model, index: faiss.Index, chunks: list[dict],
           k: int = 3, category: str | None = None) -> list[dict]:
    """Поиск по индексу. category - необязательный фильтр по разделу базы знаний."""
    q = model.encode([query], prompt=QUERY_PROMPT, normalize_embeddings=True,
                     convert_to_numpy=True).astype("float32")
    params = None
    if category:
        ids = np.array([c["vector_id"] for c in chunks if c["category"] == category],
                       dtype="int64")
        params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(ids))
    scores, ids = index.search(q, k, params=params)
    return [dict(chunks[i], score=float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]


def format_hit(rank: int, hit: dict, width: int = 300) -> str:
    snippet = " ".join(hit["text"].split())
    if len(snippet) > width:
        snippet = snippet[:width].rstrip() + "…"
    return (f"{rank}. [{hit['score']:.3f}] {hit['chunk_id']} — {hit['title']} › {hit['section']} "
            f"(строки {hit['start_line']}–{hit['end_line']})\n   {snippet}")


def run_tests(model, index, chunks, out_dir: Path, k: int = 3) -> None:
    lines = ["# Пробные запросы к индексу", ""]
    found = 0
    print("\nПробный поиск:")
    for query, expected in TEST_QUERIES:
        hits = search(query, model, index, chunks, k=k)
        ok = any(h["source"] == expected for h in hits)
        found += ok
        mark = "OK" if ok else "НЕ НАЙДЕНО"
        print(f"\n> {query}\n  ожидается {expected}: {mark}")
        lines += [f"## {query}", "", f"Ожидаемая статья: `{expected}` — **{mark}**", ""]
        for r, h in enumerate(hits, 1):
            print("  " + format_hit(r, h, 160).replace("\n", "\n  "))
            lines += [f"{r}. **{h['score']:.3f}** `{h['chunk_id']}` — {h['title']} › {h['section']} "
                      f"(строки {h['start_line']}–{h['end_line']})", "",
                      "   > " + " ".join(h["text"].split())[:500], ""]
    summary = f"Нужная статья в топ-{k}: {found} из {len(TEST_QUERIES)}"
    print("\n" + summary)
    lines += [summary, ""]
    (out_dir / "search_examples.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- main

def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Построение FAISS-индекса базы знаний")
    ap.add_argument("--kb", type=Path, default=here / "knowledge_base", help="папка базы знаний")
    ap.add_argument("--out", type=Path, default=here / "index", help="куда сохранить индекс")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--device", default=None, help="cpu / cuda; по умолчанию выбирается сам")
    ap.add_argument("--chunk-size", type=int, default=500, help="размер чанка в токенах")
    ap.add_argument("--overlap", type=int, default=75, help="перекрытие чанков в токенах")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-test", action="store_true", help="не делать пробный поиск")
    args = ap.parse_args()

    if not args.kb.is_dir():
        sys.exit(f"Папка базы знаний не найдена: {args.kb}")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print(f"Загрузка модели {args.model}…")
    model = load_model(args.model, args.device)
    dim = model.get_sentence_embedding_dimension()
    t_model = time.perf_counter()

    count_tokens = token_counter(model.tokenizer)
    splitter = make_splitter(count_tokens, args.chunk_size, args.overlap)
    docs = read_documents(args.kb)
    if not docs:
        sys.exit(f"В {args.kb} нет документов *.md / *.txt")
    chunks = make_chunks(docs, splitter, count_tokens)
    t_split = time.perf_counter()
    tokens = [c["n_tokens"] for c in chunks]
    print(f"Документов: {len(docs)}, чанков: {len(chunks)}, "
          f"токенов в чанке: мин {min(tokens)}, сред {sum(tokens) // len(tokens)}, макс {max(tokens)}")

    print(f"Генерация эмбеддингов на {model.device}…")
    vectors = model.encode([c["embed_text"] for c in chunks], batch_size=args.batch_size,
                           normalize_embeddings=True, convert_to_numpy=True,
                           show_progress_bar=True).astype("float32")
    t_embed = time.perf_counter()

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    save_index(index, args.out / "faiss.index")
    with (args.out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({k: v for k, v in c.items() if k != "embed_text"},
                               ensure_ascii=False) + "\n")
    t_end = time.perf_counter()

    info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "model_url": f"https://huggingface.co/{args.model}",
        "embedding_dim": dim,
        "query_prompt": QUERY_PROMPT,
        "index_type": "faiss.IndexFlatIP (векторы нормализованы, близость = косинус)",
        "knowledge_base": str(args.kb),
        "documents": len(docs),
        "chunks": len(chunks),
        "chunk_size_tokens": args.chunk_size,
        "chunk_overlap_tokens": args.overlap,
        "tokens_total": sum(tokens),
        "device": str(model.device),
        "cpu": platform.processor() or platform.machine(),
        "seconds": {
            "model_load": round(t_model - t0, 1),
            "chunking": round(t_split - t_model, 1),
            "embeddings": round(t_embed - t_split, 1),
            "total": round(t_end - t0, 1),
        },
    }
    (args.out / "index_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nИндекс сохранён в {args.out}")
    print(f"Векторов: {index.ntotal}, размерность: {dim}")
    print(f"Время: эмбеддинги {info['seconds']['embeddings']} с, всего {info['seconds']['total']} с")

    if not args.no_test:
        run_tests(model, index, chunks, args.out)


if __name__ == "__main__":
    main()
