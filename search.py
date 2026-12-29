"""Поиск по готовому индексу.

  python search.py "Кто воспитал мальчика после гибели родителей?"
  python search.py "Что такое кольцо силы?" -k 5 --category technologies
"""

import argparse
import json
from pathlib import Path

from build_index import format_hit, load_chunks, load_index, load_model, search


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Поиск по FAISS-индексу базы знаний")
    ap.add_argument("query", help="поисковый запрос")
    ap.add_argument("-k", type=int, default=3, help="сколько чанков вернуть")
    ap.add_argument("--category", help="фильтр: characters / events / objects / technologies")
    ap.add_argument("--index", type=Path, default=here / "index")
    args = ap.parse_args()

    info = json.loads((args.index / "index_info.json").read_text(encoding="utf-8"))
    model = load_model(info["model"])
    index = load_index(args.index / "faiss.index")
    chunks = load_chunks(args.index / "chunks.jsonl")

    hits = search(args.query, model, index, chunks, k=args.k, category=args.category)
    print(f"> {args.query}\n")
    for rank, hit in enumerate(hits, 1):
        print(format_hit(rank, hit, 400), end="\n\n")


if __name__ == "__main__":
    main()
