import argparse
from dataclasses import dataclass
from datetime import timedelta
from itertools import batched
from math import ceil
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from torch import distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from transformers import get_cosine_schedule_with_warmup, set_seed

from .data import DEFAULT_SAMPLE, DIRECTIONS, Sample, Triple, triple_ids
from .distillation import Teachers, distillcse_loss
from .io import write_json
from .metrics import KS, retrieval_metrics
from .models import MODELS, TRAINABLE_MODELS, DenseEncoder, encode

LOSS_NAMES = ("loss", "contrastive_loss", "distill_loss")


@dataclass
class Workers:
    rank: int
    size: int
    device: torch.device

    @classmethod
    def start(cls, device_arg: str | None) -> "Workers":
        rank = int(os.environ.get("RANK", 0))
        size = int(os.environ.get("WORLD_SIZE", 1))
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if (device_arg or ("cuda" if torch.cuda.is_available() else "cpu")) == "cuda":
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")
        if size > 1:
            options = {"device_id": device} if device.type == "cuda" else {}
            backend = "nccl" if device.type == "cuda" else "gloo"
            dist.init_process_group(backend, timeout=timedelta(minutes=45), **options)
        return cls(rank, size, device)

    def gather_passages(self, local_passages: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return local_passages
        return torch.cat(all_gather(local_passages.contiguous()))

    def mean(self, totals: torch.Tensor, count: int) -> torch.Tensor:
        if self.size > 1:
            dist.all_reduce(totals)
        return totals.cpu() / count


@dataclass
class Batch:
    local: tuple[Triple, ...]
    document_ids: list[str]
    columns: torch.Tensor
    targets: torch.Tensor

    @classmethod
    def split(cls, rows: tuple[Triple, ...], workers: Workers) -> "Batch":
        per_worker = len(rows) // workers.size
        local = rows[workers.rank * per_worker:(workers.rank + 1) * per_worker]
        offsets = {}
        for index, docid in enumerate(doc for _, pos, neg in rows for doc in (pos, neg)):
            offsets.setdefault(docid, index)
        column_by_id = {docid: column for column, docid in enumerate(offsets)}
        return cls(
            local=local,
            document_ids=list(offsets),
            columns=torch.tensor(list(offsets.values()), device=workers.device),
            targets=torch.tensor([column_by_id[pos] for _, pos, _ in local], device=workers.device),
        )


def direction_loss(
    model: DenseEncoder | DistributedDataParallel,
    encoder: DenseEncoder,
    sample: Sample,
    batch: Batch,
    direction: tuple[str, str],
    teachers: Teachers | None,
    args: argparse.Namespace,
    workers: Workers,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query_language, document_language = direction
    query_ids = [qid for qid, _, _ in batch.local]
    query_tokens = encoder.tokenize(
        (sample.queries[query_language][qid] for qid in query_ids),
        query=True, device=workers.device,
    )
    doc_tokens = encoder.tokenize(
        (sample.documents[document_language][doc] for _, pos, neg in batch.local for doc in (pos, neg)),
        query=False, device=workers.device,
    )
    with torch.autocast(workers.device.type, dtype=torch.float16, enabled=workers.device.type == "cuda"):
        queries, local_passages = model(query_tokens, doc_tokens)
    passages = workers.gather_passages(local_passages).index_select(0, batch.columns)
    logits = (queries @ passages.T) / args.temperature
    supervised = F.cross_entropy(logits, batch.targets)
    distillation = supervised.new_zeros(())
    if teachers is not None:
        teacher_scores = teachers.scores(direction, query_ids, batch.document_ids, workers.device)
        distillation = distillcse_loss(logits, teacher_scores, args.teacher_temperature, args.group_p)
    return supervised + args.kd_weight * distillation, supervised, distillation


@torch.inference_mode()
def validate(encoder: DenseEncoder, sample: Sample, workers: Workers, batch_size: int) -> dict:
    query_ids, document_ids = triple_ids(sample.validation)
    qrels = {query: {pos: 1} for query, pos, _ in sample.validation}
    metrics, per_direction = {}, []
    for query_language, document_language in DIRECTIONS:
        queries = encode(
            encoder, (sample.queries[query_language][qid] for qid in query_ids),
            query=True, batch_size=batch_size, device=workers.device, amp=workers.device.type == "cuda",
            output_device=workers.device,
        )
        documents = encode(
            encoder, (sample.documents[document_language][doc] for doc in document_ids),
            query=False, batch_size=batch_size, device=workers.device, amp=workers.device.type == "cuda",
            output_device=workers.device,
        )
        scores = queries @ documents.T
        top = scores.topk(min(max(KS), len(document_ids)), dim=1).indices.cpu().tolist()
        rankings = {qid: [document_ids[i] for i in row] for qid, row in zip(query_ids, top, strict=True)}
        values = retrieval_metrics(rankings, qrels)
        per_direction.append(values)
        pair = f"{query_language}-{document_language}"
        metrics.update({f"val/{pair}/{key}": value for key, value in values.items()})
    for key in per_direction[0]:
        metrics[f"val/mean/{key}"] = sum(values[key] for values in per_direction) / len(per_direction)
    return metrics


def save_best(encoder: DenseEncoder, output: Path, epoch: int, metrics: dict) -> None:
    checkpoint = Path(f"epoch-{epoch:02}")
    best = output / "best"
    previous_best = output / "previous-best"
    current = best.readlink() if best.is_symlink() else None
    oldest = previous_best.readlink() if previous_best.is_symlink() else None
    links = [(best, checkpoint)]
    if current is not None:
        links.insert(0, (previous_best, current))

    with TemporaryDirectory(dir=output) as temporary:
        pending_dir = Path(temporary)
        staging = pending_dir / "checkpoint"
        encoder.save(staging)
        write_json(staging / "validation.json", metrics)
        for link, target in links:
            (pending_dir / link.name).symlink_to(target, target_is_directory=True)
        staging.replace(output / checkpoint)
        for link, _ in links:
            (pending_dir / link.name).replace(link)

    if oldest is None or oldest in (current, checkpoint) or oldest.parent != Path("."):
        return
    expired = output / oldest
    if expired.name.startswith("epoch-") and not expired.is_symlink() and (expired / "validation.json").is_file():
        shutil.rmtree(expired)


def direction_metrics(direction: tuple[str, str], values: torch.Tensor) -> dict[str, float]:
    pair = "-".join(direction)
    return {f"train/{pair}/{name}": value for name, value in zip(LOSS_NAMES, values.tolist(), strict=True)}


def loss_metrics(values: torch.Tensor) -> dict[str, float]:
    metrics = {}
    for direction, row in zip(DIRECTIONS, values, strict=True):
        metrics.update(direction_metrics(direction, row))
    metrics["train/loss"] = values[:, 0].mean().item()
    return metrics


def train(args: argparse.Namespace, workers: Workers) -> None:
    set_seed(args.seed + workers.rank)
    sample = Sample.load(args.sample)
    if not sample.train or not sample.validation:
        raise ValueError("Both training and validation splits must contain triples")
    if args.batch_size % workers.size or len(sample.train) % workers.size:
        raise ValueError("Global batch size and training set size must be divisible by the number of workers")

    spec = MODELS[args.model]
    lr = spec.learning_rate if args.lr is None else args.lr
    use_checkpointing = spec.checkpoint_gradients if args.gradient_checkpointing is None else args.gradient_checkpointing
    steps_per_epoch = ceil(len(sample.train) / args.batch_size) * len(DIRECTIONS)
    total_steps = args.epochs * steps_per_epoch
    config = {
        **vars(args), "lr": lr, "world_size": workers.size, "sample_sha256": sample.sha256,
        "train_triples": len(sample.train), "validation_triples": len(sample.validation),
        "gradient_checkpointing": use_checkpointing,
        "base_model": spec.hub_id, "base_revision": spec.revision,
        "scheduled_updates": total_steps, "updates_per_epoch": steps_per_epoch,
    }
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    config["teacher_cache"] = [str(path) for path in args.teacher_cache]

    is_main = workers.rank == 0
    if is_main:
        args.output.mkdir(parents=True, exist_ok=False)

    encoder = DenseEncoder(
        args.model, args.init_from, query_length=args.query_length, doc_length=args.doc_length,
    ).to(workers.device)
    config.update({"query_length": encoder.query_length, "doc_length": encoder.doc_length})
    if use_checkpointing:
        encoder.embedder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    using_cuda = workers.device.type == "cuda"
    model = encoder
    if workers.size > 1:
        model = DistributedDataParallel(
            encoder, device_ids=[workers.device.index] if using_cuda else None,
            gradient_as_bucket_view=True,
        )
    teachers = Teachers(args.teacher_cache, sample) if args.teacher_cache else None
    if teachers is not None:
        fields = ("model", "source", "revision", "query_length", "doc_length")
        config["teachers"] = [{key: cache[key] for key in fields} for cache in teachers.caches]
    if is_main:
        write_json(args.output / "run.json", config)
    decay, no_decay = [], []
    for parameter in encoder.parameters():
        (decay if parameter.ndim > 1 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, fused=using_cuda,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=using_cuda)

    run = None
    if is_main and args.wandb_mode != "disabled":
        import wandb
        run = wandb.init(
            project=args.wandb_project, name=args.output.name, mode=args.wandb_mode,
            dir=str(args.output), config=config,
        )

    history = []
    best = (-1.0, -1.0)
    step = 0
    optimizer_steps = 0
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_totals = torch.zeros((len(DIRECTIONS), len(LOSS_NAMES)), device=workers.device)
            generator = torch.Generator().manual_seed(args.seed + epoch - 1)
            order = torch.randperm(len(sample.train), generator=generator).tolist()
            for rows in batched((sample.train[index] for index in order), args.batch_size):
                batch = Batch.split(rows, workers)
                for index, direction in enumerate(DIRECTIONS):
                    optimizer.zero_grad(set_to_none=True)
                    losses = direction_loss(model, encoder, sample, batch, direction, teachers, args, workers)
                    scaler.scale(losses[0]).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        scheduler.step()
                        optimizer_steps += 1
                    step += 1

                    values = torch.stack([loss.detach() for loss in losses]) * len(batch.local)
                    epoch_totals[index] += values
                    if args.wandb_mode != "disabled" and step % args.log_every == 0:
                        step_metrics = direction_metrics(direction, workers.mean(values, len(rows)))
                        if run is not None:
                            run.log({**step_metrics, "train/lr": scheduler.get_last_lr()[0]}, step=step)

            metrics = loss_metrics(workers.mean(epoch_totals, len(sample.train)))
            if is_main:
                encoder.eval()
                metrics.update(validate(encoder, sample, workers, args.val_batch_size))
                metrics.update({
                    "epoch": epoch, "step": step, "optimizer_steps": optimizer_steps,
                    "train/lr": scheduler.get_last_lr()[0],
                })
                print(
                    f"Epoch {epoch} · loss {metrics['train/loss']:.4f} · "
                    f"validation Recall@20 {metrics['val/mean/recall@20']:.4f} · "
                    f"nDCG@10 {metrics['val/mean/ndcg@10']:.4f}",
                    flush=True,
                )
                selection = (metrics["val/mean/recall@20"], metrics["val/mean/ndcg@10"])
                if selection > best:
                    save_best(encoder, args.output, epoch, metrics)
                    best = selection
                history.append(metrics)
                write_json(args.output / "history.json", history)
                if run is not None:
                    run.log(metrics, step=step)
            if workers.size > 1:
                dist.barrier()
    finally:
        if run is not None:
            run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Vietnamese–English dense retriever")
    parser.add_argument("model", choices=TRAINABLE_MODELS)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16, help="Global triple batch size")
    parser.add_argument("--val-batch-size", type=int, default=32)
    parser.add_argument("--query-length", type=int)
    parser.add_argument("--doc-length", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--teacher-cache", type=Path, action="append", default=[])
    parser.add_argument("--teacher-temperature", type=float, default=0.05)
    parser.add_argument("--group-p", type=float, default=0.1)
    parser.add_argument("--kd-weight", type=float, default=0.2)
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "cross-lingual-retrieval"))
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default=os.environ.get("WANDB_MODE", "online"))
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.val_batch_size, args.log_every) < 1:
        parser.error("Epochs, batch sizes, and logging interval must be positive")
    if min(args.temperature, args.teacher_temperature) <= 0 or (args.lr is not None and args.lr <= 0):
        parser.error("Temperatures and learning rate must be positive")
    if not (0 <= args.group_p <= 1 and 0 <= args.warmup_ratio < 1 and args.kd_weight >= 0):
        parser.error("Invalid Group-P, warmup ratio, or distillation weight")

    workers = Workers.start(args.device)
    try:
        train(args, workers)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
