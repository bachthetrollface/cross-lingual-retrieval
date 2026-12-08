import argparse
from functools import partial
from pathlib import Path

import torch


def add_optional_reranker_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rerank", action="store_true", help="Use the project's default multilingual MiniLM")
    parser.add_argument("--reranker", help="Local reranker checkpoint or Hugging Face model ID")
    parser.add_argument("--reranker-revision", help="Hugging Face branch, tag, or commit")
    parser.add_argument("--reranker-max-length", type=int, help="Override the reranker's saved pair length")
    parser.add_argument("--rerank-batch-size", type=int, default=32)
    parser.add_argument("--rerank-k", type=int, default=20)


def validate_optional_reranker(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.rerank_batch_size < 1:
        parser.error("Reranking batch size must be positive")
    if args.rerank and not 1 <= args.rerank_k <= args.retrieve_k:
        parser.error("Require 1 <= --rerank-k <= --retrieve-k")
    if args.reranker_revision is not None and args.reranker is None:
        parser.error("--reranker-revision requires --reranker")
    if args.reranker_max_length is not None and args.reranker_max_length < 1:
        parser.error("--reranker-max-length must be positive")


def configure_reranker(args: argparse.Namespace, device: torch.device, dtype: torch.dtype):
    if not args.rerank:
        return None, None, ""

    from .models import load_reranker, rerank_batch

    model, source, revision = load_reranker(
        args.reranker, args.reranker_revision, device=device, max_length=args.reranker_max_length, dtype=dtype,
    )
    reranker = partial(rerank_batch, model, top_k=args.rerank_k, batch_size=args.rerank_batch_size)
    checkpoint = Path(source)
    name = f"{checkpoint.parent.name}-{checkpoint.name}" if revision is None else f"{checkpoint.name}-{revision[:8]}"
    settings = {
        "weights": source, "revision": revision, "dtype": str(dtype), "max_length": model.max_seq_length,
        "retrieve_k": args.retrieve_k, "rerank_k": args.rerank_k, "batch_size": args.rerank_batch_size,
        "query_text": "benchmark input",
    }
    return reranker, settings, f".reranked-{name}"
