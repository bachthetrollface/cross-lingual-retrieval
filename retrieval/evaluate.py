import argparse
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from .benchmarks import SUITES, corpus_documents, evaluation_cases, load_topics, pool_documents
from .index import PassageIndex, disk_index, full_index_path, memory_index
from .io import write_json
from .metrics import retrieval_metrics
from .models import MODELS, DenseEncoder, encode, inference_options

MIB = 1024**2


def percentiles(values: list[float]) -> dict[str, float]:
    return {
        "avg": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
    }


@torch.inference_mode()
def search_with_profile(
    encoder: DenseEncoder, index: PassageIndex, queries: dict[str, str], device: torch.device,
    batch_size: int, warmup_batches: int,
) -> tuple[dict[str, list[str]], dict]:
    using_cuda = device.type == "cuda"
    batches = list(batched(queries.items(), batch_size))
    if not batches:
        raise ValueError("No queries to evaluate")

    def search(items):
        vectors = encode(
            encoder, (text for _, text in items), query=True, batch_size=batch_size,
            device=device, output_device=device,
        )
        return index.search(vectors)

    if using_cuda:
        torch.cuda.empty_cache()
    for index_in_warmup in range(warmup_batches):
        search(batches[index_in_warmup % len(batches)])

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
        ranked = search(items)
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

    return rankings, {
        "timed_batches": len(batches),
        "batch_latency_ms": percentiles([duration * 1000 for duration in seconds]),
        "batch_throughput_qps": percentiles(rates),
        "overall_throughput_qps": len(queries) / sum(seconds),
        **{key: percentiles(values) for key, values in memory.items()},
    }


def evaluate(args, cases) -> None:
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
        output = Path("reports") / f"{run_name}.{args.scope}.json"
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

    index = None
    index_key = None
    for case in cases:
        print(f"Evaluating {case.suite} {case.pair} ({args.scope})", flush=True)
        topics = load_topics(case, args.cache_dir, device)
        key = (case.suite, case.corpus) if args.scope == "pool" else case.corpus
        if index_key != key:
            index = None
            if args.scope == "pool":
                documents = pool_documents(case, topics, args.cache_dir, args.distractors, args.seed)
                index = memory_index(encoder, documents, device, args.doc_batch_size)
                del documents
            else:
                path = full_index_path(args.cache_dir, encoder, case.corpus, args.shard_size, device)
                index = disk_index(path, encoder, corpus_documents(case), device, args.doc_batch_size, args.shard_size)
            index_key = key
        rankings, profile = search_with_profile(
            encoder, index, topics.queries, device, args.query_batch_size, args.warmup_batches,
        )
        values = retrieval_metrics(rankings, topics.qrels, topics.relevant_grade)
        report["results"].append({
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
        })
        write_json(output, report)
        print(
            f"Recall@20 {values['recall@20']:.4f} · nDCG@10 {values['ndcg@10']:.4f} · "
            f"{profile['overall_throughput_qps']:.1f} queries/s",
            flush=True,
        )
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pretrained or fine-tuned retrieval models")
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
    args = parser.parse_args()
    if min(args.query_batch_size, args.doc_batch_size, args.shard_size) < 1:
        parser.error("Batch and shard sizes must be positive")
    if min(args.distractors, args.warmup_batches) < 0:
        parser.error("Distractor and warm-up counts must be nonnegative")
    try:
        cases = evaluation_cases(args.suites, args.pairs)
    except ValueError as error:
        parser.error(str(error))
    evaluate(args, cases)


if __name__ == "__main__":
    main()
