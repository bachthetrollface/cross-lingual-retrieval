import argparse
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, ExitStack
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from .benchmarks import SUITES, Case, corpus_documents, evaluation_cases, load_topics, pool_documents
from .index import PassageIndex, disk_index, full_index_path, memory_index
from .io import write_json
from .metrics import KS, retrieval_metrics
from .models import MODELS, DenseEncoder, encode, inference_options

MIB = 1024**2
BatchReranker = Callable[[Sequence[tuple[str, str]], list[list[str]]], list[list[str]]]
CorpusReranker = Callable[[Case, list[tuple[str, str]] | None], AbstractContextManager[BatchReranker]]


def percentiles(values: list[float]) -> dict[str, float]:
    return {
        "avg": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
    }


@torch.inference_mode()
def retrieve_candidates(
    encoder: DenseEncoder, index: PassageIndex, items: Sequence[tuple[str, str]],
    device: torch.device, batch_size: int, k: int,
) -> list[list[str]]:
    vectors = encode(
        encoder, (text for _, text in items), query=True, batch_size=batch_size,
        device=device, output_device=device,
    )
    return index.search(vectors, k=k)


@torch.inference_mode()
def search_with_profile(
    encoder: DenseEncoder, index: PassageIndex, queries: dict[str, str], device: torch.device,
    batch_size: int, warmup_batches: int, *, k: int = max(KS),
    reranker: BatchReranker | None = None, dense_rankings: dict[str, list[str]] | None = None,
) -> tuple[dict[str, list[str]], dict]:
    using_cuda = device.type == "cuda"
    batches = list(batched(queries.items(), batch_size))
    if not batches:
        raise ValueError("No queries to evaluate")

    def rank(items):
        candidates = retrieve_candidates(encoder, index, items, device, batch_size, k)
        ranked = candidates if reranker is None else reranker(items, candidates)
        return candidates, ranked

    if using_cuda:
        torch.cuda.empty_cache()
    for index_in_warmup in range(warmup_batches):
        rank(batches[index_in_warmup % len(batches)])

    rankings, seconds, rates = {}, [], []
    process = psutil.Process()
    memory = {"host_rss_mib": []}
    if using_cuda:
        memory.update({"gpu_peak_allocated_mib": [], "gpu_peak_reserved_mib": []})
    for items in batches:
        if using_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        candidates, ranked = rank(items)
        if using_cuda:
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        seconds.append(elapsed)
        rates.append(len(items) / elapsed)
        memory["host_rss_mib"].append(process.memory_info().rss / MIB)
        if using_cuda:
            memory["gpu_peak_allocated_mib"].append(torch.cuda.max_memory_allocated(device) / MIB)
            memory["gpu_peak_reserved_mib"].append(torch.cuda.max_memory_reserved(device) / MIB)
        rankings.update({qid: ids for (qid, _), ids in zip(items, ranked, strict=True)})
        if dense_rankings is not None:
            dense_rankings.update({qid: ids for (qid, _), ids in zip(items, candidates, strict=True)})

    return rankings, {
        "timed_batches": len(batches),
        "batch_latency_ms": percentiles([duration * 1000 for duration in seconds]),
        "batch_throughput_qps": percentiles(rates),
        "overall_throughput_qps": len(queries) / sum(seconds),
        **{key: percentiles(values) for key, values in memory.items()},
    }


def evaluate(
    args: argparse.Namespace, cases: list[Case], *,
    reranker_for_corpus: CorpusReranker | None = None,
    retrieve_k: int = max(KS), report_suffix: str = "", reranking_settings: dict | None = None,
) -> None:
    device, dtype = inference_options(args.device)
    encoder = DenseEncoder(
        args.model, args.checkpoint, checkpoint_revision=args.checkpoint_revision,
        query_length=args.query_length, doc_length=args.doc_length, dtype=dtype,
    ).to(device).eval()
    output = args.output
    if output is None:
        if args.checkpoint is None:
            run_name = f"{args.model}-pretrained"
        elif encoder.revision is None:
            run_name = Path(encoder.source).parent.name
        else:
            run_name = f"{encoder.source.replace('/', '--')}-{encoder.revision[:8]}"
        output = Path("reports") / f"{run_name}.{args.scope}{report_suffix}.json"
    report = {
        "model": args.model,
        "weights": encoder.source,
        "revision": encoder.revision,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "encoder_dtype": str(dtype),
        "query_length": encoder.query_length,
        "doc_length": encoder.doc_length,
        "query_batch_size": args.query_batch_size,
        "doc_batch_size": args.doc_batch_size,
        "warmup_batches": args.warmup_batches,
        "scope": args.scope,
        "results": [],
    }
    if args.scope == "pool":
        report.update({"distractors": args.distractors, "pool_seed": args.seed, "index_vector_dtype": "float32"})
    else:
        report.update({"shard_size": args.shard_size, "index_vector_dtype": "float16"})
    if reranking_settings is not None:
        report["reranking"] = reranking_settings

    index = None
    index_key = None
    reranker = None
    with ExitStack() as corpus_resources:
        for case in cases:
            print(f"Evaluating {case.suite} {case.pair} ({args.scope})", flush=True)
            topics = load_topics(case, args.cache_dir, device)
            key = (case.suite, case.corpus) if args.scope == "pool" else case.corpus
            if index_key != key:
                corpus_resources.close()
                index = reranker = documents = None
                if args.scope == "pool":
                    documents = pool_documents(case, topics, args.cache_dir, args.distractors, args.seed)
                    index = memory_index(encoder, documents, device, args.doc_batch_size)
                else:
                    path = full_index_path(args.cache_dir, encoder, case.corpus, args.shard_size, device)
                    index = disk_index(path, encoder, corpus_documents(case), device, args.doc_batch_size, args.shard_size)
                if reranker_for_corpus is not None:
                    reranker = corpus_resources.enter_context(reranker_for_corpus(case, documents))
                del documents
                index_key = key
            dense_rankings = {} if reranker is not None else None
            rankings, profile = search_with_profile(
                encoder, index, topics.queries, device, args.query_batch_size, args.warmup_batches,
                k=retrieve_k, reranker=reranker, dense_rankings=dense_rankings,
            )
            values = retrieval_metrics(rankings, topics.qrels, topics.relevant_grade)
            result = {
                "suite": case.suite,
                "pair": case.pair,
                "corpus": case.corpus,
                "queries": len(topics.queries),
                "documents": index.count,
                "index_mib": index.size_bytes / MIB,
                "translation": topics.translation,
                "binary_relevance_threshold": topics.relevant_grade,
                "metrics": values,
                "profile": profile,
            }
            if dense_rankings is not None:
                result["retriever_metrics"] = retrieval_metrics(dense_rankings, topics.qrels, topics.relevant_grade)
            report["results"].append(result)
            write_json(output, report)
            print(
                f"Recall@20 {values['recall@20']:.4f} · nDCG@10 {values['ndcg@10']:.4f} · "
                f"{profile['overall_throughput_qps']:.1f} queries/s",
                flush=True,
            )
    print(f"Wrote {output}")


def evaluation_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--checkpoint", help="Local model directory or Hugging Face model ID")
    parser.add_argument("--checkpoint-revision", help="Hugging Face branch, tag, or commit")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--pairs", nargs="+", help="Language pairs with the query language first, e.g. vi-en en-fr")
    parser.add_argument("--scope", choices=("pool", "full"), default="pool")
    parser.add_argument("--distractors", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42, help="Distractor sampling seed")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--query-length", type=int)
    parser.add_argument("--doc-length", type=int)
    parser.add_argument("--query-batch-size", type=int, default=16)
    parser.add_argument("--doc-batch-size", type=int, default=64)
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument("--shard-size", type=int, default=65_536, help="Passages per disk shard in full-corpus mode")
    return parser


def parse_cases(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[Case]:
    if min(args.query_batch_size, args.doc_batch_size, args.shard_size) < 1:
        parser.error("Batch and shard sizes must be positive")
    if min(args.distractors, args.warmup_batches) < 0:
        parser.error("Distractor and warm-up counts must be nonnegative")
    try:
        return evaluation_cases(args.suites, args.pairs)
    except ValueError as error:
        parser.error(str(error))


def main() -> None:
    parser = evaluation_parser("Benchmark pretrained or fine-tuned retrieval models")
    args = parser.parse_args()
    evaluate(args, parse_cases(parser, args))


if __name__ == "__main__":
    main()
