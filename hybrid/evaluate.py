import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

from lexical.evaluate import MIB, QueryBatch, profile_search
from lexical.index import BM25, TOKENIZER, analyzer_for, index_path, open_index
from lexical.translation import MODEL, REVISION, NllbTranslator
from reranking.options import add_optional_reranker_arguments, configure_reranker, validate_optional_reranker
from retrieval.benchmarks import Case, corpus_documents, load_topics, pool_documents
from retrieval.index import disk_index, full_index_path, memory_index
from retrieval.io import write_json
from retrieval.metrics import KS, retrieval_metrics

from .fusion import reciprocal_rank_fusion, weighted_sum


@torch.inference_mode()
def rank_batch(args, encoder, lexical_index, dense_index, items: QueryBatch, translated: list[str], device):
    from retrieval.models import encode

    vectors = encode(
        encoder, (text for _, text in items), query=True, batch_size=args.query_batch_size,
        device=device, output_device=device,
    )
    k = args.candidate_k
    if args.fusion == "rrf":
        lexical_lists = [lexical_index.search(text, k=k) for text in translated]
        dense_lists = dense_index.search(vectors, k=k)
        return [
            reciprocal_rank_fusion(lexical, dense, k=args.rrf_k, limit=args.retrieve_k)
            for lexical, dense in zip(lexical_lists, dense_lists, strict=True)
        ]

    lexical_lists = [lexical_index.search_with_scores(text, k=k) for text in translated]
    dense_lists = dense_index.search_with_scores(vectors, k=k)
    return [
        weighted_sum(lexical, dense, alpha=args.alpha, limit=args.retrieve_k)
        for lexical, dense in zip(lexical_lists, dense_lists, strict=True)
    ]


def evaluate(args: argparse.Namespace, cases: list[Case]) -> None:
    from retrieval.models import DenseEncoder, inference_options

    device, dtype = inference_options(args.device)
    encoder = DenseEncoder(
        args.model, args.checkpoint, checkpoint_revision=args.checkpoint_revision,
        query_length=args.query_length, doc_length=args.doc_length, dtype=dtype,
    ).to(device).eval()
    translator = NllbTranslator(device, dtype)
    reranker, reranking_settings, suffix = configure_reranker(args, device, dtype)

    if args.fusion == "rrf":
        fusion_settings = {"method": "rrf", "k": args.rrf_k}
        fusion_name = f"rrf-k{args.rrf_k}"
    else:
        fusion_settings = {"method": "weighted-sum", "alpha": args.alpha, "normalization": "per-query min-max"}
        fusion_name = f"weighted-sum-alpha{args.alpha}"
    output = args.output or Path("reports") / f"hybrid-{args.model}.{args.scope}.{fusion_name}{suffix}.json"
    report = {
        "model": args.model,
        "weights": encoder.source,
        "revision": encoder.revision,
        "translation_model": {"weights": MODEL, "revision": REVISION},
        "bm25": {**BM25, "tokenizer": TOKENIZER, "device": "cpu"},
        "fusion": {**fusion_settings, "candidate_k": args.candidate_k, "retrieve_k": args.retrieve_k},
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "encoder_dtype": str(dtype),
        "query_length": encoder.query_length,
        "doc_length": encoder.doc_length,
        "query_batch_size": args.query_batch_size,
        "doc_batch_size": args.doc_batch_size,
        "translation_batch_size": args.translation_batch_size,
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

    current_path = None
    analyzers = {}
    with ExitStack() as resources:
        for case in cases:
            print(f"Evaluating hybrid {case.suite} {case.pair} ({args.scope}, {args.fusion})", flush=True)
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
                dense_index = lexical_index = None
                if args.scope == "pool":
                    documents = pool_documents(case, topics, args.cache_dir, args.distractors, args.seed)
                    dense_index = memory_index(encoder, documents, device, args.doc_batch_size)
                    lexical_index = resources.enter_context(open_index(path, lambda: documents, analyzer))
                    del documents
                else:
                    dense_path = full_index_path(args.cache_dir, encoder, case.corpus, args.shard_size, device)
                    dense_index = disk_index(
                        dense_path, encoder, corpus_documents(case), device, args.doc_batch_size, args.shard_size,
                    )
                    lexical_index = resources.enter_context(open_index(path, partial(corpus_documents, case), analyzer))
                if dense_index.count != lexical_index.count:
                    raise ValueError(f"Dense and BM25 indexes have different passage counts for {case.corpus}")
                current_path = path

            def rank(items: QueryBatch, *, live_translation: bool = False):
                texts = (
                    translator.translate([text for _, text in items], source, target)
                    if live_translation else [queries[qid] for qid, _ in items]
                )
                candidates = rank_batch(args, encoder, lexical_index, dense_index, items, texts, device)
                ranked = candidates if reranker is None else reranker(items, candidates, lookup=lexical_index.lookup)
                return candidates, ranked

            fused, rankings, profile = profile_search(
                topics.queries, rank, device, args.query_batch_size, args.warmup_batches,
            )
            values = retrieval_metrics(rankings, topics.qrels, topics.relevant_grade)
            total_bytes = dense_index.size_bytes + lexical_index.size_bytes
            result = {
                "suite": case.suite,
                "pair": case.pair,
                "corpus": case.corpus,
                "queries": len(topics.queries),
                "documents": dense_index.count,
                "index_mib": total_bytes / MIB,
                "dense_index_mib": dense_index.size_bytes / MIB,
                "bm25_index_mib": lexical_index.size_bytes / MIB,
                "translation": topics.translation,
                "query_translation": translation,
                "analyzer": analyzer.metadata,
                "binary_relevance_threshold": topics.relevant_grade,
                "metrics": values,
                "profile": profile,
            }
            if reranker is not None:
                result["retriever_metrics"] = retrieval_metrics(fused, topics.qrels, topics.relevant_grade)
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


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[Case]]:
    from retrieval.evaluate import evaluation_parser, parse_cases

    parser = evaluation_parser("Evaluate BM25 and dense retrieval with rank or score fusion")
    parser.add_argument("--fusion", choices=("rrf", "weighted-sum"), default="rrf")
    parser.add_argument("--rrf-k", type=int, help="RRF rank constant (default: 60)")
    parser.add_argument("--alpha", type=float, help="Dense weight for weighted-sum fusion (default: 0.5)")
    parser.add_argument("--candidate-k", type=int, default=50, help="Passages retrieved by each branch")
    parser.add_argument("--retrieve-k", type=int, default=50, help="Passages kept after fusion")
    parser.add_argument("--translation-batch-size", type=int, default=32)
    parser.add_argument(
        "--profile-live-translation", action=argparse.BooleanOptionalAction, default=True,
        help="Also time uncached NLLB and search (enabled by default)",
    )
    add_optional_reranker_arguments(parser)
    args = parser.parse_args(argv)

    if args.fusion == "rrf":
        if args.alpha is not None:
            parser.error("--alpha requires --fusion weighted-sum")
        args.rrf_k = 60 if args.rrf_k is None else args.rrf_k
        if args.rrf_k < 0:
            parser.error("--rrf-k must be nonnegative")
    else:
        if args.rrf_k is not None:
            parser.error("--rrf-k requires --fusion rrf")
        args.alpha = 0.5 if args.alpha is None else args.alpha
        if not 0 <= args.alpha <= 1:
            parser.error("--alpha must be between 0 and 1")
    if min(args.candidate_k, args.translation_batch_size) < 1:
        parser.error("Candidate depth and translation batch size must be positive")
    if args.retrieve_k < max(KS):
        parser.error(f"Require --retrieve-k >= {max(KS)}")
    args.rerank = args.rerank or args.reranker is not None
    validate_optional_reranker(parser, args)
    return args, parse_cases(parser, args)


def main() -> None:
    args, cases = parse_args()
    evaluate(args, cases)


if __name__ == "__main__":
    main()
