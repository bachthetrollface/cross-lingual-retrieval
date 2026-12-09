import argparse
import os
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import torch
from datasets import Dataset
from sentence_transformers.base.evaluation import BaseEvaluator
from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
from transformers import set_seed

from retrieval.data import DEFAULT_SAMPLE, DIRECTIONS, Sample, triple_ids
from retrieval.evaluate import retrieve_candidates
from retrieval.index import memory_index
from retrieval.io import write_json
from retrieval.metrics import Qrels, retrieval_metrics
from retrieval.models import MODELS, DenseEncoder

from .models import DEFAULT_MAX_LENGTH, add_depth_arguments, load_reranker, rerank_batch, validate_depths


def training_pairs(sample: Sample) -> Dataset:
    queries, passages, labels = [], [], []
    for query_language, doc_language in DIRECTIONS:
        for query_id, positive_id, negative_id in sample.train:
            query = sample.queries[query_language][query_id]
            for docid, label in ((positive_id, 1.0), (negative_id, 0.0)):
                queries.append(query)
                passages.append(sample.documents[doc_language][docid])
                labels.append(label)
    return Dataset.from_dict({"query": queries, "passage": passages, "label": labels})


@dataclass
class ValidationCase:
    pair: str
    queries: list[tuple[str, str]]
    passages: dict[str, str]
    candidates: list[list[str]]


def validation_cases(
    sample: Sample, encoder: DenseEncoder, device: torch.device, batch_size: int, k: int,
) -> list[ValidationCase]:
    query_ids, docids = triple_ids(sample.validation)
    cases = []
    for query_language, doc_language in DIRECTIONS:
        queries = [(qid, sample.queries[query_language][qid]) for qid in query_ids]
        passages = {docid: sample.documents[doc_language][docid] for docid in docids}
        index = memory_index(encoder, passages.items(), device, batch_size)
        candidates = []
        for items in batched(queries, batch_size):
            candidates.extend(retrieve_candidates(encoder, index, items, device, batch_size, k))
        cases.append(ValidationCase(f"{query_language}-{doc_language}", queries, passages, candidates))
    return cases


class HeldOutRerankingEvaluator(BaseEvaluator):
    def __init__(self, cases: list[ValidationCase], sample: Sample, top_k: int, batch_size: int):
        super().__init__()
        self.primary_metric = "val/mean/ndcg@10"
        self.cases = cases
        self.top_k = top_k
        self.batch_size = batch_size
        self.qrels: Qrels = {}
        for query, positive, _ in sample.validation:
            self.qrels.setdefault(query, {})[positive] = 1

    def __call__(self, model: CrossEncoder, output_path=None, epoch=-1, steps=-1) -> dict[str, float]:
        metrics, per_direction = {}, []
        for case in self.cases:
            ranked = rerank_batch(
                model, case.queries, case.candidates, lambda _: case.passages,
                top_k=self.top_k, batch_size=self.batch_size,
            )
            rankings = {qid: ids for (qid, _), ids in zip(case.queries, ranked, strict=True)}
            values = retrieval_metrics(rankings, self.qrels)
            per_direction.append(values)
            metrics.update({f"val/{case.pair}/{key}": value for key, value in values.items()})
        for key in per_direction[0]:
            metrics[f"val/mean/{key}"] = sum(values[key] for values in per_direction) / len(per_direction)
        return metrics


def train(args: argparse.Namespace) -> None:
    sample = Sample.load(args.sample)
    if not sample.train or not sample.validation:
        raise ValueError("Both training and validation splits must contain triples")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    training_args = CrossEncoderTrainingArguments(
        output_dir=str(args.output), use_cpu=not use_cuda, fp16=use_cuda, seed=args.seed,
        num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.val_batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr, warmup_steps=0.1, lr_scheduler_type="cosine", weight_decay=0.01,
        eval_strategy="epoch", save_strategy="best", save_total_limit=2, save_only_model=True,
        metric_for_best_model="val/mean/ndcg@10", greater_is_better=True,
        ddp_find_unused_parameters=False,
        report_to="wandb" if args.wandb_mode != "disabled" else "none", logging_steps=args.log_every,
        run_name=args.output.name,
    )
    set_seed(args.seed)
    device = training_args.device
    with training_args.main_process_first(local=False, desc="creating the run directory"):
        if training_args.should_save:
            args.output.mkdir(parents=True, exist_ok=False)

    cases = []
    retriever_settings = {}
    # The trainer runs the evaluator on rank zero and shares scoring across ranks.
    if training_args.should_save:
        retriever = DenseEncoder(
            args.retriever, args.retriever_checkpoint, checkpoint_revision=args.retriever_revision,
            dtype=torch.float16 if use_cuda else torch.float32,
        ).to(device).eval()
        cases = validation_cases(sample, retriever, device, args.val_batch_size, args.retrieve_k)
        retriever_settings = {
            "model": args.retriever, "weights": retriever.source, "revision": retriever.revision,
            "query_length": retriever.query_length, "doc_length": retriever.doc_length,
        }
        del retriever

    model, source, revision = load_reranker(
        args.init_from, args.init_revision, device=device, max_length=args.max_length,
    )
    dataset = training_pairs(sample)
    evaluator = HeldOutRerankingEvaluator(cases, sample, args.rerank_k, args.val_batch_size)
    trainer = CrossEncoderTrainer(
        model=model, args=training_args, train_dataset=dataset,
        loss=BinaryCrossEntropyLoss(model), evaluator=evaluator,
    )
    run = None
    if trainer.is_world_process_zero():
        settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        config = {
            **settings, "weights": source, "revision": revision, "max_length": model.max_seq_length,
            "sample_sha256": sample.sha256, "train_pairs": len(dataset), "validation_triples": len(sample.validation),
            "validation_retriever": retriever_settings, "world_size": training_args.world_size,
        }
        write_json(args.output / "run.json", config)
        if args.wandb_mode != "disabled":
            import wandb
            run = wandb.init(
                project=args.wandb_project, name=args.output.name, mode=args.wandb_mode,
                dir=str(args.output), config=config,
            )
    try:
        trainer.train()
    finally:
        if run is not None:
            run.finish()
    if trainer.is_world_process_zero():
        checkpoint = Path(trainer.state.best_model_checkpoint)
        (args.output / "best").symlink_to(checkpoint.name, target_is_directory=True)
        write_json(args.output / "history.json", trainer.state.log_history)
        print(f"Best checkpoint {args.output / 'best'} · mean nDCG@10 {trainer.state.best_metric:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a cross-encoder on the aligned Vietnamese–English sample")
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-from", help="Initialize from a trained reranker checkpoint or Hugging Face model ID")
    parser.add_argument("--init-revision", help="Hugging Face branch, tag, or commit for --init-from")
    parser.add_argument("--retriever", choices=MODELS, default="me5-small", help="Fixed retriever for validation")
    parser.add_argument("--retriever-checkpoint", help="Local checkpoint or Hugging Face ID for the validation retriever")
    parser.add_argument("--retriever-revision", help="Hugging Face branch, tag, or commit for the validation retriever")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16, help="Labeled query–passage pairs per device")
    parser.add_argument("--val-batch-size", type=int, default=32)
    parser.add_argument(
        "--max-length", type=int, help=f"Joint query–passage token limit (default {DEFAULT_MAX_LENGTH} for MiniLM)",
    )
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "cross-lingual-retrieval"))
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default=os.environ.get("WANDB_MODE", "online"))
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    add_depth_arguments(parser)
    args = parser.parse_args()
    try:
        validate_depths(args.retrieve_k, args.rerank_k)
        if min(args.epochs, args.batch_size, args.val_batch_size, args.gradient_accumulation_steps, args.log_every) < 1:
            raise ValueError("Epochs, batch sizes, accumulation steps, and logging interval must be positive")
        if args.lr <= 0 or (args.max_length is not None and args.max_length < 1):
            raise ValueError("Learning rate and pair length must be positive")
        if args.init_revision is not None and args.init_from is None:
            raise ValueError("--init-revision requires --init-from")
        if args.retriever_revision is not None and args.retriever_checkpoint is None:
            raise ValueError("--retriever-revision requires --retriever-checkpoint")
        train(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
