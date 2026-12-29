"""Добавление документа в готовый индекс и удаление из него без полной пересборки.

Полная пересборка (build_index.py) заново считает эмбеддинги всех чанков, это ~6 минут на CPU.
Здесь эмбеддинги считаются только для нового документа, остальные векторы берутся из индекса.

    python add_to_index.py knowledge_base/uploads/admin_notes.txt      # добавить (или обновить)
    python add_to_index.py --remove uploads/admin_notes.txt            # убрать из индекса
    python add_to_index.py --list                                      # какие документы в индексе

После добавления скрипт делает пробный поиск и показывает, находится ли документ.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np

from build_index import (MODEL_NAME, load_chunks, load_index, load_model, make_chunks, make_splitter,
                         read_document, save_index, search, token_counter)

HERE = Path(__file__).resolve().parent


def write_index(index_dir: Path, index: faiss.Index, chunks: list[dict], note: str) -> None:
    save_index(index, index_dir / "faiss.index")
    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({k: v for k, v in c.items() if k != "embed_text"}, ensure_ascii=False) + "\n")
    info_path = index_dir / "index_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    info.update({
        "documents": len({c["source"] for c in chunks}),
        "chunks": len(chunks),
        "tokens_total": sum(c["n_tokens"] for c in chunks),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    })
    info.setdefault("changes", []).append(f"{info['updated_at']}: {note}")
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def drop_source(index: faiss.Index, chunks: list[dict], source: str) -> tuple[faiss.Index, list[dict], int]:
    """Новый индекс без чанков документа source. Векторы остальных берутся из старого индекса."""
    keep = [c for c in chunks if c["source"] != source]
    removed = len(chunks) - len(keep)
    if not removed:
        return index, chunks, 0
    vectors = np.vstack([index.reconstruct(c["vector_id"]) for c in keep]) if keep else None
    new = faiss.IndexFlatIP(index.d)
    if vectors is not None:
        new.add(vectors.astype("float32"))
    for i, c in enumerate(keep):
        c["vector_id"] = i
    return new, keep, removed


def main() -> None:
    ap = argparse.ArgumentParser(description="Добавить документ в FAISS-индекс или убрать его")
    ap.add_argument("file", nargs="?", type=Path, help="файл .md или .txt внутри базы знаний")
    ap.add_argument("--remove", metavar="SOURCE", help="убрать документ, например uploads/admin_notes.txt")
    ap.add_argument("--list", action="store_true", help="показать документы в индексе")
    ap.add_argument("--kb", type=Path, default=HERE / "knowledge_base")
    ap.add_argument("--index", type=Path, default=HERE / "index")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--device", default=None)
    ap.add_argument("--query", default=None, help="пробный запрос после добавления")
    args = ap.parse_args()

    index = load_index(args.index / "faiss.index")
    chunks = load_chunks(args.index / "chunks.jsonl")
    kb = args.kb.resolve()

    if args.list:
        counts: dict[str, int] = {}
        for c in chunks:
            counts[c["source"]] = counts.get(c["source"], 0) + 1
        for src, n in sorted(counts.items()):
            print(f"{n:3d}  {src}")
        print(f"Документов: {len(counts)}, чанков: {len(chunks)}, векторов: {index.ntotal}")
        return

    if args.remove:
        source = args.remove.replace("\\", "/")
        index, chunks, removed = drop_source(index, chunks, source)
        if not removed:
            sys.exit(f"В индексе нет документа {source}. Список: python add_to_index.py --list")
        write_index(args.index, index, chunks, f"удалён {source} ({removed} чанк.)")
        print(f"Удалено чанков: {removed}. Сейчас в индексе: {len(chunks)} чанков, {index.ntotal} векторов.")
        return

    if not args.file:
        ap.error("укажите файл, --remove или --list")
    path = args.file.resolve()
    if not path.is_file():
        sys.exit(f"Файл не найден: {args.file}")
    try:
        path.relative_to(kb)
    except ValueError:
        sys.exit(f"Файл должен лежать внутри базы знаний {kb}, чтобы его не потеряла полная пересборка.")

    doc = read_document(path, kb)
    index, chunks, replaced = drop_source(index, chunks, doc["source"])  # повторное добавление = обновление

    print(f"Загрузка модели {args.model}…")
    model = load_model(args.model, args.device)
    if model.get_sentence_embedding_dimension() != index.d:
        sys.exit(f"Размерность модели не совпадает с индексом ({index.d}). Пересоберите индекс build_index.py.")
    count_tokens = token_counter(model.tokenizer)
    new = make_chunks([doc], make_splitter(count_tokens), count_tokens)
    vectors = model.encode([c["embed_text"] for c in new], normalize_embeddings=True,
                           convert_to_numpy=True).astype("float32")
    for i, c in enumerate(new):
        c["vector_id"] = len(chunks) + i
    index.add(vectors)
    chunks += new
    write_index(args.index, index, chunks,
                f"{'обновлён' if replaced else 'добавлен'} {doc['source']} ({len(new)} чанк.)")
    print(f"Добавлен {doc['source']}: чанков {len(new)}. В индексе: {len(chunks)} чанков, {index.ntotal} векторов.")

    # Проверка, что документ находится поиском.
    query = args.query or " ".join(doc["text"].split())[:200]
    hits = search(query, model, index, chunks, k=5)
    rank = next((r for r, h in enumerate(hits, 1) if h["source"] == doc["source"]), None)
    print(f"\nПробный запрос: {query!r}")
    for r, h in enumerate(hits, 1):
        mark = " <-- новый документ" if h["source"] == doc["source"] else ""
        print(f"  {r}. [{h['score']:.3f}] {h['chunk_id']}{mark}")
    print("Документ найден поиском." if rank else "Документ НЕ попал в топ-5 векторного поиска.")


if __name__ == "__main__":
    main()
