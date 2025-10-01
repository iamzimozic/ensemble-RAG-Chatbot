import argparse
import json
import os
from typing import List

from dotenv import load_dotenv

from orchestrator import Orchestrator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ensemble RAG Chatbot CLI")
    subparsers = parser.add_subparsers(dest="command")

    # ingest
    p_ingest = subparsers.add_parser("ingest", help="Ingest files/urls and build FAISS index")
    p_ingest.add_argument("--files", nargs="*", default=[], help="File paths to ingest (pdf/txt)")
    p_ingest.add_argument("--urls", nargs="*", default=[], help="Web URLs to ingest")
    p_ingest.add_argument("--persist", default="faiss_index", help="Directory to persist FAISS index")
    p_ingest.add_argument("--chunking", default="recursive", choices=["recursive", "semantic"], help="Chunking strategy")

    # run
    p_run = subparsers.add_parser("run", help="Run a query in a chosen mode")
    p_run.add_argument("--mode", required=False, choices=["summarize", "qa", "verify", "paraphrase"], help="Operation mode (optional if dynamic router on)")
    p_run.add_argument("--query", required=True, help="Text or question input")
    p_run.add_argument("--style", default="formal", help="Style for paraphrase mode")
    p_run.add_argument("--length", default="medium", choices=["short", "medium", "detailed"], help="Output length preference")
    p_run.add_argument("--index", default="faiss_index", help="Existing FAISS index directory")
    p_run.add_argument("--k", type=int, default=4, help="Top-k for retriever")
    p_run.add_argument("--hybrid", action="store_true", help="Enable BM25+dense hybrid retrieval")
    p_run.add_argument("--dynamic-router", action="store_true", help="Enable LLM-based routing")

    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    if args.command == "ingest":
        orch = Orchestrator(index_path=None)
        orch.pipeline.chunking_strategy = args.chunking
        n = orch.ingest(file_paths=args.files, urls=args.urls, persist_path=args.persist)
        print(json.dumps({"status": "ok", "chunks": n, "persist": args.persist}))
        return

    if args.command == "run":
        orch = Orchestrator(
            index_path=args.index,
            k=args.k,
            hybrid=args.hybrid,
            dynamic_router=args.dynamic_router,
        )
        result = orch.run(mode=args.mode, query=args.query, style=args.style, length=args.length)
        print(json.dumps(result, ensure_ascii=False))
        return

    print("No command provided. Use 'ingest' or 'run'.")


if __name__ == "__main__":
    main()
