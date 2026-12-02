"""Command line: index the sample documents and ask a question."""

import argparse
from pathlib import Path

from .api import ingest_folder
from .config import get_settings
from .factory import build_pipeline
from .profiles import get_profile


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="auramind")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="index a folder with auramind/ and medai/ subfolders")
    ingest.add_argument("folder", type=Path)

    ask = sub.add_parser("ask", help="index the folder, then ask one question")
    ask.add_argument("profile", choices=["auramind", "medai"])
    ask.add_argument("question")
    ask.add_argument("--docs", type=Path, default=Path("sample_docs"))

    args = parser.parse_args(argv)
    pipeline = build_pipeline(get_settings())

    if args.command == "ingest":
        for source, chunks in ingest_folder(pipeline, args.folder):
            print(f"{source}: {chunks} chunks")
        return

    if pipeline.store.count() == 0:
        ingest_folder(pipeline, args.docs)
    answer = pipeline.ask(get_profile(args.profile), args.question)
    print(answer.answer)
    print("\nFontes:")
    for i, s in enumerate(answer.sources, start=1):
        print(f"  [{i}] {s.source} (score {s.score:.2f})")
    print(f"\nTempos (ms): {answer.timings_ms}")


if __name__ == "__main__":
    main()
