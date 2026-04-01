"""Command-line demo for vector-search-lite."""
from __future__ import annotations

import argparse
import sys

from .index import VectorIndex


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vector-search-lite",
        description="Search an in-memory TF-IDF index from the command line.",
    )
    parser.add_argument("query", help="Search query.")
    parser.add_argument(
        "-d",
        "--doc",
        action="append",
        metavar="ID=TEXT",
        required=True,
        help="Document as ID=TEXT. Repeat for multiple docs.",
    )
    parser.add_argument("-k", type=int, default=3, help="Number of hits to return.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    index = VectorIndex()
    for item in args.doc:
        if "=" not in item:
            print(f"invalid --doc value: {item}", file=sys.stderr)
            return 2
        doc_id, text = item.split("=", 1)
        index.add(doc_id.strip(), text)

    for hit in index.search(args.query, k=args.k):
        print(f"{hit.score:.3f}\t{hit.doc_id}\t{hit.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
