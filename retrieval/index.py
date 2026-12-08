from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
from itertools import batched
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import torch

from .metrics import KS

if TYPE_CHECKING:
    from .models import DenseEncoder


@dataclass
class Shard:
    ids: np.ndarray
    vectors: torch.Tensor | Path

    @property
    def size_bytes(self) -> int:
        vectors_bytes = (
            self.vectors.stat().st_size if isinstance(self.vectors, Path) else self.vectors.nbytes
        )
        return self.ids.nbytes + vectors_bytes


class PassageIndex:
    def __init__(self, shards: list[Shard]):
        if not shards:
            raise ValueError("The corpus is empty")
        self.shards = shards
        self.offsets = []
        self.count = 0
        for shard in shards:
            self.offsets.append(self.count)
            self.count += len(shard.ids)

    @property
    def size_bytes(self) -> int:
        return sum(shard.size_bytes for shard in self.shards)

    def lookup(self, index: int) -> str:
        shard = bisect_right(self.offsets, index) - 1
        return str(self.shards[shard].ids[index - self.offsets[shard]])

    def search(self, queries: torch.Tensor, k: int = max(KS)) -> list[list[str]]:
        _, indices = self._topk(queries, k)
        return [[self.lookup(index) for index in row] for row in indices.cpu().tolist()]

    def search_with_scores(self, queries: torch.Tensor, k: int = max(KS)) -> list[list[tuple[str, float]]]:
        scores, indices = self._topk(queries, k)
        return [
            [(self.lookup(index), score) for index, score in zip(index_row, score_row, strict=True)]
            for index_row, score_row in zip(indices.cpu().tolist(), scores.cpu().tolist(), strict=True)
        ]

    def _topk(self, queries: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        if k < 1:
            raise ValueError("Search depth must be positive")
        scores = queries.new_empty((len(queries), 0))
        indices = torch.empty_like(scores, dtype=torch.long)
        for offset, shard in zip(self.offsets, self.shards, strict=True):
            vectors = shard.vectors
            if isinstance(vectors, Path):
                vectors = torch.from_numpy(np.load(vectors, mmap_mode="c"))
            vectors = vectors.to(queries.device, dtype=queries.dtype)
            similarities = queries @ vectors.T
            best_scores, best_indices = similarities.topk(min(k, len(shard.ids)), dim=1)
            scores = torch.cat((scores, best_scores), dim=1)
            indices = torch.cat((indices, best_indices + offset), dim=1)
            scores, positions = scores.topk(min(k, scores.shape[1]), dim=1)
            indices = indices.gather(1, positions)
        return scores, indices


def memory_index(
    encoder: DenseEncoder, rows: Iterable[tuple[str, str]], device: torch.device, batch_size: int,
) -> PassageIndex:
    from .models import encode

    ids, texts = zip(*rows, strict=True)
    vectors = encode(encoder, texts, query=False, batch_size=batch_size, device=device, output_device=device)
    return PassageIndex([Shard(np.asarray(ids), vectors)])


def full_index_path(
    directory: Path, encoder: DenseEncoder, corpus: str, shard_size: int, device: torch.device,
) -> Path:
    files = []
    if encoder.revision is None:
        for path in sorted(Path(encoder.source).iterdir()):
            if path.is_file():
                info = path.stat()
                files.append((path.name, info.st_size, info.st_mtime_ns))
    settings = [
        encoder.name, encoder.source, encoder.revision, files, encoder.doc_length,
        encoder.spec.pooling, encoder.spec.doc_prefix, shard_size, device.type,
        torch.__version__,
    ]
    digest = hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:20]
    return directory / "indexes" / f"{corpus}-{encoder.name}-{digest}"


def disk_index(
    path: Path, encoder: DenseEncoder, rows: Iterable[tuple[str, str]], device: torch.device,
    batch_size: int, shard_size: int,
) -> PassageIndex:
    if not path.is_dir():
        from .models import encode

        print(f"Building disk index {path.name}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staging = Path(temporary) / "index"
            staging.mkdir()
            count = 0
            for number, shard in enumerate(batched(rows, shard_size)):
                ids, texts = zip(*shard, strict=True)
                vectors = encode(encoder, texts, query=False, batch_size=batch_size, device=device)
                np.save(staging / f"{number:06d}.vectors.npy", vectors.half().numpy())
                np.save(staging / f"{number:06d}.ids.npy", np.asarray(ids))
                count += len(shard)
                if (number + 1) % 16 == 0:
                    print(f"Indexed {count:,} passages", flush=True)
            if not count:
                raise ValueError("The corpus is empty")
            try:
                staging.rename(path)
            except OSError:
                if not path.is_dir():
                    raise
    return PassageIndex([
        Shard(np.load(ids, mmap_mode="r"), ids.with_name(ids.name.replace(".ids.", ".vectors.")))
        for ids in sorted(path.glob("*.ids.npy"))
    ])
