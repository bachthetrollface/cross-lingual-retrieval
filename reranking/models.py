from collections.abc import Callable, Sequence
from operator import itemgetter

import torch
from sentence_transformers import CrossEncoder
from torch import nn

from retrieval.checkpoints import resolve_checkpoint
from retrieval.metrics import KS

DEFAULT_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
DEFAULT_MAX_LENGTH = 256
DEFAULT_RETRIEVE_K = 50
DEFAULT_RERANK_K = 20


def load_reranker(
    checkpoint: str | None, revision: str | None, *, device: torch.device,
    max_length: int | None, dtype: torch.dtype = torch.float32,
) -> tuple[CrossEncoder, str, str | None]:
    if checkpoint is None:
        if revision is not None:
            raise ValueError("A reranker revision requires a checkpoint")
        source, revision = DEFAULT_RERANKER, DEFAULT_REVISION
        max_length = DEFAULT_MAX_LENGTH if max_length is None else max_length
    else:
        source, revision, _ = resolve_checkpoint(checkpoint, revision)
    model = CrossEncoder(
        source, revision=revision, device=str(device), activation_fn=nn.Identity(),
        model_kwargs={"dtype": dtype},
    )
    if model.num_labels != 1:
        raise ValueError(f"Expected a single-score reranker checkpoint at {source}")
    if max_length is not None:
        model.max_seq_length = max_length
    return model, source, revision


def add_depth_arguments(parser) -> None:
    parser.add_argument("--retrieve-k", type=int, default=DEFAULT_RETRIEVE_K)
    parser.add_argument("--rerank-k", type=int, default=DEFAULT_RERANK_K)


def validate_depths(retrieve_k: int, rerank_k: int) -> None:
    if retrieve_k < max(KS) or not 1 <= rerank_k <= retrieve_k:
        raise ValueError(f"Require --retrieve-k >= {max(KS)} and 1 <= --rerank-k <= --retrieve-k")


def rerank_batch(
    model: CrossEncoder, items: Sequence[tuple[str, str]], rankings: list[list[str]],
    lookup: Callable[[set[str]], dict[str, str]], *, top_k: int, batch_size: int,
) -> list[list[str]]:
    heads = [ranking[:top_k] for ranking in rankings]
    passages = lookup({docid for head in heads for docid in head})
    pairs = [
        (query, passages[docid])
        for (_, query), head in zip(items, heads, strict=True)
        for docid in head
    ]
    if not pairs:
        return rankings
    scores = iter(model.predict(pairs, batch_size=batch_size, show_progress_bar=False))
    results = []
    for head, ranking in zip(heads, rankings, strict=True):
        ordered = sorted([(docid, next(scores)) for docid in head], key=itemgetter(1), reverse=True)
        results.append([docid for docid, _ in ordered] + ranking[len(head):])
    return results
