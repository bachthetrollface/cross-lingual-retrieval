from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from itertools import batched
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from retrieval.benchmarks import Case, corpus_documents


def build_text_store(path: Path, case: Case) -> None:
    print(f"Building passage text cache for {case.corpus}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        with closing(sqlite3.connect(pending)) as database, database:
            database.execute("CREATE TABLE passages (id TEXT PRIMARY KEY, text TEXT NOT NULL) WITHOUT ROWID")
            database.executemany("INSERT INTO passages VALUES (?, ?)", corpus_documents(case))
        pending.replace(path)


@contextmanager
def passage_lookup(
    case: Case, cache_dir: Path, documents: list[tuple[str, str]] | None,
) -> Iterator[Callable[[set[str]], dict[str, str]]]:
    if documents is not None:
        texts = dict(documents)
        yield lambda ids: {docid: texts[docid] for docid in ids}
        return

    path = cache_dir / "passage-text" / f"{case.corpus}.sqlite3"
    if not path.is_file():
        build_text_store(path, case)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as database:
        def lookup(ids: set[str]) -> dict[str, str]:
            texts = {}
            for batch in batched(ids, 500):
                placeholders = ", ".join("?" for _ in batch)
                texts.update(database.execute(f"SELECT id, text FROM passages WHERE id IN ({placeholders})", batch))
            return texts

        yield lookup
