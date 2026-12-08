from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from itertools import batched
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata

from retrieval.benchmarks import Case, Topics

BM25 = {"engine": "SQLite FTS5", "sqlite_version": sqlite3.sqlite_version, "k1": 1.2, "b": 0.75}
TOKENIZER = "unicode61 remove_diacritics 0 tokenchars '_'"
INDEX_VERSION = 1
WORDS = re.compile(r"\b\w+\b")


@dataclass(frozen=True)
class Analyzer:
    segment: Callable[[str], str]
    metadata: dict[str, str]

    def terms(self, text: str) -> list[str]:
        text = unicodedata.normalize("NFC", text)
        return WORDS.findall(self.segment(text).casefold())


def analyzer_for(language: str) -> Analyzer:
    if language == "vi":
        from underthesea import word_tokenize

        return Analyzer(lambda text: word_tokenize(text, format="text"), {"underthesea": version("underthesea")})
    if language == "zh":
        import jieba

        return Analyzer(lambda text: " ".join(jieba.cut(text, HMM=False)), {"jieba": version("jieba")})
    return Analyzer(str.strip, {"tokenizer": "Unicode words"})


def index_path(
    cache_dir: Path, case: Case, topics: Topics, scope: str, distractors: int, seed: int, analyzer: Analyzer,
) -> Path:
    recipe = [INDEX_VERSION, case.corpus, scope, analyzer.metadata, TOKENIZER, unicodedata.unidata_version]
    if scope == "pool":
        recipe.extend([case.suite, distractors, seed, sorted(topics.judged_documents)])
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    return cache_dir / "bm25" / f"{case.corpus}.{scope}.{digest}.sqlite3"


class BM25Index:
    def __init__(self, database: sqlite3.Connection, path: Path, analyzer: Analyzer):
        self.database = database
        self.analyzer = analyzer
        self.size_bytes = path.stat().st_size
        self.count, = database.execute("SELECT count FROM corpus").fetchone()

    def search(self, text: str, k: int) -> list[str]:
        return [docid for docid, _ in self.search_with_scores(text, k)]

    def search_with_scores(self, text: str, k: int) -> list[tuple[str, float]]:
        terms = dict.fromkeys(self.analyzer.terms(text))
        if not terms:
            return []
        expression = " OR ".join(f'"{term}"' for term in terms)
        # FTS5 ranks smaller scores first. Expose scores with larger values first.
        hits = self.database.execute(
            """
            SELECT passages.docid, -hits.rank
            FROM (
                SELECT rowid, rank FROM keywords
                WHERE keywords MATCH ?
                ORDER BY rank, rowid
                LIMIT ?
            ) AS hits
            JOIN passages ON passages.rowid = hits.rowid
            ORDER BY hits.rank, hits.rowid
            """,
            (expression, k),
        )
        return hits.fetchall()

    def lookup(self, ids: set[str]) -> dict[str, str]:
        texts = {}
        for batch in batched(ids, 500):
            placeholders = ", ".join("?" for _ in batch)
            texts.update(self.database.execute(
                f"SELECT docid, text FROM passages WHERE docid IN ({placeholders})", batch,
            ))
        return texts


def build_index(path: Path, documents: Iterable[tuple[str, str]], analyzer: Analyzer) -> None:
    print(f"Building BM25 index {path.name}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        with closing(sqlite3.connect(pending)) as database, database:
            database.execute("CREATE TABLE passages (docid TEXT NOT NULL UNIQUE, text TEXT NOT NULL)")
            database.execute(
                f'''CREATE VIRTUAL TABLE keywords USING fts5(terms, content='', tokenize="{TOKENIZER}")'''
            )
            count = 0
            for rows in batched(documents, 2_000):
                database.executemany("INSERT INTO passages (docid, text) VALUES (?, ?)", rows)
                database.executemany(
                    "INSERT INTO keywords (rowid, terms) VALUES (?, ?)",
                    ((rowid, " ".join(analyzer.terms(text))) for rowid, (_, text) in enumerate(rows, count + 1)),
                )
                count += len(rows)
            if not count:
                raise ValueError("Cannot build a BM25 index over an empty corpus")
            database.execute("INSERT INTO keywords (keywords) VALUES ('optimize')")
            database.execute("CREATE TABLE corpus (count INTEGER NOT NULL)")
            database.execute("INSERT INTO corpus VALUES (?)", (count,))
        pending.replace(path)


@contextmanager
def open_index(
    path: Path, documents: Callable[[], Iterable[tuple[str, str]]], analyzer: Analyzer,
) -> Iterator[BM25Index]:
    if not path.is_file():
        build_index(path, documents(), analyzer)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as database:
        yield BM25Index(database, path, analyzer)
