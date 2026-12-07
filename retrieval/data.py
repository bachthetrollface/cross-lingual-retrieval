import argparse
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, try_to_load_from_cache

from .io import write_json

MMARCO = "unicamp-dl/mmarco"
MMARCO_REVISION = "6d039c4638c0ba3e46a9cb7b498b145e7edc6230"
LANGUAGES = {"en": "english", "vi": "vietnamese", "fr": "french", "zh": "chinese"}
DIRECTIONS = (("vi", "en"), ("en", "vi"))
DEFAULT_SAMPLE = Path("data/mmarco-sample.json")

Triple = tuple[str, str, str]


@dataclass
class Sample:
    train: list[Triple]
    validation: list[Triple]
    queries: dict[str, dict[str, str]]
    documents: dict[str, dict[str, str]]
    sha256: str

    @classmethod
    def load(cls, path: Path) -> "Sample":
        contents = path.read_bytes()
        data = json.loads(contents)
        return cls(
            train=[tuple(row) for row in data["train"]],
            validation=[tuple(row) for row in data["validation"]],
            queries=data["queries"],
            documents=data["documents"],
            sha256=hashlib.sha256(contents).hexdigest(),
        )


def mmarco_file(filename: str, *, cache_dir: Path | None = None) -> Path:
    if cache_dir is not None:
        cached = try_to_load_from_cache(MMARCO, filename, repo_type="dataset", revision=MMARCO_REVISION)
        if isinstance(cached, str):
            return Path(cached)
    return Path(hf_hub_download(
        MMARCO, filename, repo_type="dataset", revision=MMARCO_REVISION, cache_dir=cache_dir,
    ))


def mmarco_collection(language: str, *, cache_dir: Path | None = None) -> Path:
    return mmarco_file(f"data/google/collections/{LANGUAGES[language]}_collection.tsv", cache_dir=cache_dir)


def mmarco_queries(language: str, split: str, *, cache_dir: Path | None = None) -> Path:
    small = ".small" if split == "dev" else ""
    return mmarco_file(
        f"data/google/queries/{split}/{LANGUAGES[language]}_queries.{split}{small}.tsv",
        cache_dir=cache_dir,
    )


def tsv_text(path: Path) -> Iterator[tuple[str, str]]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            id_, text = line.rstrip("\r\n").split("\t", 1)
            yield id_, text


def triples(path: Path) -> Iterator[Triple]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            query_id, positive_id, negative_id = line.rstrip("\r\n").split("\t")
            if positive_id != negative_id:
                yield query_id, positive_id, negative_id


def sample_triples(rows: Iterable[Triple], count: int, rng: random.Random) -> list[Triple]:
    """Sample distinct query IDs uniformly and select one random triple per sampled ID."""
    seen = set()
    selected: dict[str, tuple[int, int]] = {}
    reservoir: list[Triple] = []
    for row in rows:
        query_id = row[0]
        if query_id in selected:
            slot, visits = selected[query_id]
            visits += 1
            if rng.randrange(visits) == 0:
                reservoir[slot] = row
            selected[query_id] = slot, visits
        elif query_id not in seen:
            seen.add(query_id)
            slot = rng.randrange(len(seen))
            if len(reservoir) < count:
                selected[query_id] = len(reservoir), 1
                reservoir.append(row)
            elif slot < count:
                del selected[reservoir[slot][0]]
                selected[query_id] = slot, 1
                reservoir[slot] = row
    if len(reservoir) != count:
        raise ValueError(f"Requested {count} distinct queries, found {len(reservoir)}")
    rng.shuffle(reservoir)
    return reservoir


def triple_ids(rows: Iterable[Triple]) -> tuple[list[str], list[str]]:
    query_ids, document_ids = {}, {}
    for query, positive, negative in rows:
        query_ids[query] = None
        document_ids[positive] = document_ids[negative] = None
    return list(query_ids), list(document_ids)


def select_text(path: Path, ids: list[str]) -> dict[str, str]:
    remaining = set(ids)
    texts = {}
    for id_, text in tsv_text(path):
        if id_ in remaining and text.strip():
            texts[id_] = text
            remaining.remove(id_)
            if not remaining:
                break
    if remaining:
        raise ValueError(f"{path.name} is missing {len(remaining)} IDs, including {min(remaining)}")
    return texts


def prepare(output: Path, train_count: int, val_count: int, seed: int) -> None:
    if min(train_count, val_count) < 1:
        raise ValueError("Both split sizes must be positive")
    with TemporaryDirectory(prefix="mmarco-prepare-") as staging:
        cache_dir = Path(staging)
        print("Sampling aligned mMARCO v2 triple IDs", flush=True)
        triple_path = mmarco_file("data/triples.train.ids.small.tsv", cache_dir=cache_dir)
        rows = sample_triples(triples(triple_path), train_count + val_count, random.Random(seed))
        query_ids, document_ids = triple_ids(rows)
        queries, documents = {}, {}
        for language in ("en", "vi"):
            print(f"Joining {language} queries and passages by ID", flush=True)
            queries[language] = select_text(mmarco_queries(language, "train", cache_dir=cache_dir), query_ids)
            documents[language] = select_text(mmarco_collection(language, cache_dir=cache_dir), document_ids)
        write_json(output, {
            "metadata": {"dataset": MMARCO, "revision": MMARCO_REVISION, "seed": seed},
            "train": rows[:train_count],
            "validation": rows[train_count:],
            "queries": queries,
            "documents": documents,
        })
    print(f"Wrote {train_count} training and {val_count} validation triples to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample aligned Vietnamese and English mMARCO triples")
    parser.add_argument("--output", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--train-count", type=int, default=10_000)
    parser.add_argument("--val-count", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.output, args.train_count, args.val_count, args.seed)


if __name__ == "__main__":
    main()
