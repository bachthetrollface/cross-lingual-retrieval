import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from .data import DEFAULT_SAMPLE, DIRECTIONS, Sample, triple_ids
from .models import MODELS, DenseEncoder, encode, inference_options


def group_p_shuffle(logits: torch.Tensor, group_p: float) -> torch.Tensor:
    if group_p == 0:
        return logits
    values, columns = logits.sort(dim=1, descending=True)
    cumulative = values.softmax(dim=1).cumsum(dim=1).clamp(max=1)
    groups = (cumulative / group_p).ceil()
    permutation = torch.rand_like(values).argsort(dim=1)
    group_order = groups.gather(1, permutation).argsort(dim=1, stable=True)
    shuffled = values.gather(1, permutation.gather(1, group_order))
    return torch.empty_like(logits).scatter_(1, columns, shuffled)


def distillcse_loss(
    student_logits: torch.Tensor,
    teacher_scores: torch.Tensor,
    teacher_temperature: float,
    group_p: float,
) -> torch.Tensor:
    """Match a teacher distribution over the same query-to-passage candidates."""
    teacher_logits = group_p_shuffle(teacher_scores.detach() / teacher_temperature, group_p)
    return F.kl_div(
        student_logits.log_softmax(dim=1), teacher_logits.softmax(dim=1), reduction="batchmean",
    )


class Teachers:
    def __init__(self, paths: list[Path], sample: Sample):
        query_ids, document_ids = triple_ids(sample.train)
        self.queries = {qid: index for index, qid in enumerate(query_ids)}
        self.documents = {docid: index for index, docid in enumerate(document_ids)}
        self.caches = []
        for path in paths:
            cache = torch.load(path, map_location="cpu", weights_only=True)
            if (
                cache["sample_sha256"] != sample.sha256
                or cache["query_ids"] != query_ids
                or cache["document_ids"] != document_ids
            ):
                raise ValueError(f"{path} was built for a different sample")
            self.caches.append(cache)

    @torch.no_grad()
    def scores(
        self, direction: tuple[str, str], query_ids: list[str], document_ids: list[str], device: torch.device,
    ) -> torch.Tensor:
        query_language, document_language = direction
        query_rows = [self.queries[qid] for qid in query_ids]
        document_rows = [self.documents[docid] for docid in document_ids]
        scores = []
        for cache in self.caches:
            queries = cache["queries"][query_language][query_rows].to(device=device, dtype=torch.float32)
            documents = cache["documents"][document_language][document_rows].to(device=device, dtype=torch.float32)
            queries = F.normalize(queries, dim=-1)
            documents = F.normalize(documents, dim=-1)
            scores.append(queries @ documents.T)
        return torch.stack(scores).mean(dim=0)


def cache_teacher(
    name: str, checkpoint: str | Path | None, sample: Sample, output: Path, device_arg: str | None,
    batch_size: int, *, checkpoint_revision: str | None = None,
) -> None:
    device, dtype = inference_options(device_arg)
    encoder = DenseEncoder(name, checkpoint, checkpoint_revision=checkpoint_revision, dtype=dtype).to(device).eval()
    query_ids, document_ids = triple_ids(sample.train)
    if not query_ids:
        raise ValueError("No training triples to embed")
    cache = {
        "sample_sha256": sample.sha256,
        "query_ids": query_ids,
        "document_ids": document_ids,
        "model": name,
        "source": encoder.source,
        "revision": encoder.revision,
        "query_length": encoder.query_length,
        "doc_length": encoder.doc_length,
        "queries": {},
        "documents": {},
    }
    for query_language, document_language in DIRECTIONS:
        print(f"Encoding {name} teacher for {query_language}-{document_language}", flush=True)
        cache["queries"][query_language] = encode(
            encoder, (sample.queries[query_language][qid] for qid in query_ids),
            query=True, batch_size=batch_size, device=device,
        ).half()
        cache["documents"][document_language] = encode(
            encoder, (sample.documents[document_language][docid] for docid in document_ids),
            query=False, batch_size=batch_size, device=device,
        ).half()

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            torch.save(cache, file)
            file.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache a frozen retrieval teacher on the training sample")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--checkpoint", help="Local model directory or Hugging Face model ID")
    parser.add_argument("--checkpoint-revision", help="Hugging Face branch, tag, or commit")
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    cache_teacher(
        args.model, args.checkpoint, Sample.load(args.sample), args.output, args.device, args.batch_size,
        checkpoint_revision=args.checkpoint_revision,
    )


if __name__ == "__main__":
    main()
