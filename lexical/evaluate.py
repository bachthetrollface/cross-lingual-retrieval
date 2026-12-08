import argparse
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from functools import partial
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from reranking.options import add_optional_reranker_arguments, configure_reranker, validate_optional_reranker
from retrieval.benchmarks import SUITES, Case, corpus_documents, evaluation_cases, load_topics, pool_documents
from retrieval.io import write_json
from retrieval.metrics import KS, retrieval_metrics

from .index import BM25, TOKENIZER, analyzer_for, index_path, open_index
from .translation import MODEL, REVISION, NllbTranslator

MIB = 1024**2
QueryBatch = Sequence[tuple[str, str]]
RankBatch = Callable[[QueryBatch], tuple[list[list[str]], list[list[str]]]]


def percentiles(values: list[float]) -> dict[str, float]:
    return {
        "avg": float(np.mean(values)),
        **{f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)},
    }


def profile_search(
    queries: dict[str, str], rank: RankBatch, device: torch.device,
    batch_size: int, warmup_batches: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict]:
    batches = list(batched(queries.items(), batch_size))
    if not batches:
        raise ValueError("No queries to evaluate")
    for batch_number in range(warmup_batches):
        rank(batches[batch_number % len(batches)])

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    candidate_rankings, rankings = {}, {}
    latency, qps = [], []
    process = psutil.Process()
    memory = {"host_rss_mib": []}
    using_cuda = device.type == "cuda"
    if using_cuda:
        memory.update({"gpu_peak_allocated_mib": [], "gpu_peak_reserved_mib": []})
    for items in batches:
        synchronize()
        if using_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        candidates, ranked = rank(items)
        synchronize()
        seconds = perf_counter() - start
        latency.append(seconds)
        qps.append(len(items) / seconds)
        memory["host_rss_mib"].append(process.memory_info().rss / MIB)
        if using_cuda:
            memory["gpu_peak_allocated_mib"].append(torch.cuda.max_memory_allocated(device) / MIB)
            memory["gpu_peak_reserved_mib"].append(torch.cuda.max_memory_reserved(device) / MIB)
        ids, _ = zip(*items, strict=True)
        candidate_rankings.update(zip(ids, candidates, strict=True))
        rankings.update(zip(ids, ranked, strict=True))

    profile = {
        "timed_batches": len(batches),
        "batch_latency_ms": percentiles([seconds * 1000 for seconds in latency]),
        "batch_throughput_qps": percentiles(qps),
        "overall_throughput_qps": len(queries) / sum(latency),
        **{name: percentiles(values) for name, values in memory.items()},
    }
    return candidate_rankings, rankings, profile


def evaluate(args: argparse.Namespace, cases: list[Case]) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    translator = NllbTranslator(device, dtype)
    report = {
        "model": "nllb-bm25",
        "weights": MODEL,
        "revision": REVISION,
        "bm25": {**BM25, "tokenizer": TOKENIZER, "device": "cpu"},
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "query_batch_size": args.query_batch_size,
        "translation_batch_size": args.translation_batch_size,
        "warmup_batches": args.warmup_batches,
        "scope": args.scope,
        "retrieve_k": args.retrieve_k,
        "results": [],
    }
    if args.scope == "pool":
        report.update({"distractors": args.distractors, "pool_seed": args.seed})
    reranker, reranking_settings, suffix = configure_reranker(args, device, dtype)
    if reranking_settings is not None:
        report["reranking"] = reranking_settings
    output = args.output or Path("reports") / f"nllb-bm25.{args.scope}{suffix}.json"

    index, current_path = None, None
    analyzers = {}
    with ExitStack() as resources:
        for case in cases:
            print(f"Evaluating {case.suite} {case.pair} ({args.scope})", flush=True)
            topics = load_topics(case, args.cache_dir, device)
            source, target = case.query_language, case.doc_language
            queries, translation = translator.cached_queries(
                topics.queries, source, target, args.cache_dir, args.translation_batch_size,
            )
            if target not in analyzers:
                analyzers[target] = analyzer_for(target)
            analyzer = analyzers[target]
            path = index_path(args.cache_dir, case, topics, args.scope, args.distractors, args.seed, analyzer)
            if current_path != path:
                resources.close()

                def documents():
                    if args.scope == "pool":
                        return pool_documents(case, topics, args.cache_dir, args.distractors, args.seed)
                    return corpus_documents(case)

                index = resources.enter_context(open_index(path, documents, analyzer))
                current_path = path

            def rank(items: QueryBatch, *, live_translation: bool = False):
                if live_translation:
                    texts = translator.translate([text for _, text in items], source, target)
                else:
                    texts = [queries[qid] for qid, _ in items]
                candidates = [index.search(text, args.retrieve_k) for text in texts]
                ranked = candidates if reranker is None else reranker(items, candidates, lookup=index.lookup)
                return candidates, ranked

            runtime_device = device if reranker is not None else torch.device("cpu")
            bm25_rankings, rankings, profile = profile_search(
                topics.queries, rank, runtime_device, args.query_batch_size, args.warmup_batches,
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
                "query_translation": translation,
                "analyzer": analyzer.metadata,
                "binary_relevance_threshold": topics.relevant_grade,
                "queries_without_matches": sum(not hits for hits in bm25_rankings.values()),
                "metrics": values,
                "profile": profile,
            }
            if reranker is not None:
                result["retriever_metrics"] = retrieval_metrics(bm25_rankings, topics.qrels, topics.relevant_grade)
            if args.profile_live_translation and translation is not None:
                translator.prepare(source)
                _, _, result["end_to_end_profile"] = profile_search(
                    topics.queries, partial(rank, live_translation=True), device,
                    args.query_batch_size, args.warmup_batches,
                )
            report["results"].append(result)
            write_json(output, report)
            print(
                f"Recall@20 {values['recall@20']:.4f} · nDCG@10 {values['ndcg@10']:.4f} · "
                f"{profile['overall_throughput_qps']:.1f} queries/s",
                flush=True,
            )
    print(f"Wrote {output}")


def parse_args() -> tuple[argparse.Namespace, list[Case]]:
    parser = argparse.ArgumentParser(description="Evaluate translated-query BM25 with optional cross-encoder reranking")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--pairs", nargs="+", help="Language pairs with the query language first, e.g. vi-en en-fr")
    parser.add_argument("--scope", choices=("pool", "full"), default="pool")
    parser.add_argument("--distractors", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42, help="Distractor sampling seed")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", help="Device for NLLB and the optional cross-encoder")
    parser.add_argument("--query-batch-size", type=int, default=16)
    parser.add_argument("--translation-batch-size", type=int, default=32)
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument(
        "--profile-live-translation", action=argparse.BooleanOptionalAction, default=True,
        help="Also time uncached NLLB and search (enabled by default)",
    )
    add_optional_reranker_arguments(parser)
    parser.add_argument("--retrieve-k", type=int, help="BM25 depth, defaults to 20 or 50 with reranking")
    args = parser.parse_args()
    args.rerank = args.rerank or args.reranker is not None
    if args.retrieve_k is None:
        args.retrieve_k = 50 if args.rerank else max(KS)
    if min(args.query_batch_size, args.translation_batch_size) < 1:
        parser.error("Batch sizes must be positive")
    if min(args.distractors, args.warmup_batches) < 0:
        parser.error("Distractor and warm-up counts must be nonnegative")
    if args.retrieve_k < max(KS):
        parser.error(f"Require --retrieve-k >= {max(KS)}")
    validate_optional_reranker(parser, args)
    try:
        cases = evaluation_cases(args.suites, args.pairs)
    except ValueError as error:
        parser.error(str(error))
    return args, cases


def main() -> None:
    args, cases = parse_args()
    evaluate(args, cases)


if __name__ == "__main__":
    main()
