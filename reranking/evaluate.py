from contextlib import contextmanager
from functools import partial
from pathlib import Path

from retrieval.evaluate import evaluate, evaluation_parser, parse_cases
from retrieval.models import inference_options

from .corpus import passage_lookup
from .models import add_depth_arguments, load_reranker, rerank_batch, validate_depths


def main() -> None:
    parser = evaluation_parser("Benchmark a dense retriever with a cross-encoder reranker")
    parser.add_argument("--reranker", help="Local reranker checkpoint or Hugging Face model ID")
    parser.add_argument("--reranker-revision", help="Hugging Face branch, tag, or commit for the reranker")
    parser.add_argument("--reranker-max-length", type=int, help="Override the reranker's saved pair length")
    parser.add_argument("--rerank-batch-size", type=int, default=32, help="Query–passage pairs per forward pass")
    add_depth_arguments(parser)
    args = parser.parse_args()
    cases = parse_cases(parser, args)
    try:
        validate_depths(args.retrieve_k, args.rerank_k)
        if args.rerank_batch_size < 1 or (args.reranker_max_length is not None and args.reranker_max_length < 1):
            raise ValueError("Reranking batch size and pair length must be positive")
        device, dtype = inference_options(args.device)
        model, source, revision = load_reranker(
            args.reranker, args.reranker_revision, device=device, max_length=args.reranker_max_length, dtype=dtype,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    @contextmanager
    def reranker_for_corpus(case, documents):
        with passage_lookup(case, args.cache_dir, documents) as lookup:
            yield partial(rerank_batch, model, lookup=lookup, top_k=args.rerank_k, batch_size=args.rerank_batch_size)

    checkpoint = Path(source)
    name = f"{checkpoint.parent.name}-{checkpoint.name}" if revision is None else f"{checkpoint.name}-{revision[:8]}"
    evaluate(
        args, cases, reranker_for_corpus=reranker_for_corpus, retrieve_k=args.retrieve_k,
        report_suffix=f".reranked-{name}",
        reranking_settings={
            "weights": source, "revision": revision, "dtype": str(dtype), "max_length": model.max_seq_length,
            "retrieve_k": args.retrieve_k, "rerank_k": args.rerank_k, "batch_size": args.rerank_batch_size,
        },
    )


if __name__ == "__main__":
    main()
