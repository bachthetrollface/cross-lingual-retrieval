from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import gzip
import hashlib
from itertools import batched
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from .data import MMARCO_REVISION, mmarco_collection, mmarco_file, mmarco_queries, tsv_text
from .io import write_json
from .metrics import Qrels

MIRACL = "miracl/miracl"
MIRACL_REVISION = "5be20db9509754dadad47689368639fcec739c00"
MIRACL_CORPUS = "miracl/miracl-corpus"
MIRACL_CORPUS_REVISION = "d921ec7e349ce0d28daf30b2da9da5ee698bef0d"
TRECS = {"mmarco-dl19": "2019", "mmarco-dl20": "2020"}
SUITES = ("mmarco-dev", *TRECS, "miracl")
MMARCO_PAIRS = ("vi-en", "en-vi", "en-en", "vi-vi", "en-fr", "en-zh")
MIRACL_PAIRS = ("en-en", "fr-fr", "zh-zh", "vi-en", "en-fr", "en-zh")
TRANSLATORS = {
    ("en", "vi"): "989c9fb9ec63987901022baf0182dcec3e149be6",
    ("fr", "en"): "c4aed37b318c763fd177aa449b44e3b783cc6c02",
    ("zh", "en"): "cf109095479db38d6df799875e34039d4938aaa6",
}


@dataclass(frozen=True)
class Case:
    suite: str
    pair: str

    @property
    def query_language(self) -> str:
        return self.pair.split("-")[0]

    @property
    def doc_language(self) -> str:
        return self.pair.split("-")[1]

    @property
    def corpus(self) -> str:
        family = "miracl" if self.suite == "miracl" else "mmarco"
        revision = MIRACL_CORPUS_REVISION if family == "miracl" else MMARCO_REVISION
        return f"{family}-{self.doc_language}-{revision[:12]}"


@dataclass
class Topics:
    queries: dict[str, str]
    qrels: Qrels
    relevant_grade: int
    translation: dict[str, str] | None

    @property
    def judged_documents(self) -> set[str]:
        return {docid for judgments in self.qrels.values() for docid in judgments}


def evaluation_cases(suites: list[str], pairs: list[str] | None) -> list[Case]:
    cases = []
    for suite in dict.fromkeys(suites):
        supported = MIRACL_PAIRS if suite == "miracl" else MMARCO_PAIRS
        chosen = supported if pairs is None else tuple(pair for pair in dict.fromkeys(pairs) if pair in supported)
        cases.extend(Case(suite, pair) for pair in chosen)
    if pairs and (missing := set(pairs) - {case.pair for case in cases}):
        raise ValueError(f"Selected suites do not supply these pairs: {', '.join(sorted(missing))}")
    return sorted(cases, key=lambda case: (case.suite, case.doc_language))


def read_qrels(path: Path) -> Qrels:
    qrels: Qrels = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                query, _, document, grade = line.split()
                qrels.setdefault(query, {})[document] = int(grade)
    return qrels


def download_small(url: str, path: Path) -> Path:
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "cross-lingual-retrieval"})
    with urlopen(request, timeout=60) as response:
        content = response.read()
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(content)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def miracl_file(language: str, kind: str) -> Path:
    prefix = f"miracl-v1.0-{language}"
    return Path(hf_hub_download(
        MIRACL, f"{prefix}/{kind}/{kind}.{prefix}-dev.tsv",
        repo_type="dataset", revision=MIRACL_REVISION,
    ))


@torch.inference_mode()
def translate_queries(
    queries: dict[str, str], source: str, target: str, cache_dir: Path, device: torch.device,
) -> tuple[dict[str, str], dict[str, str]]:
    revision = TRANSLATORS[source, target]
    model_id = f"Helsinki-NLP/opus-mt-{source}-{target}"
    metadata = {"model": model_id, "revision": revision, "source_language": source, "query_language": target}
    digest = hashlib.sha256(json.dumps([metadata, queries], sort_keys=True).encode()).hexdigest()[:16]
    path = cache_dir / "translations" / f"{source}-{target}-{digest}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), metadata

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"Translating {len(queries)} judged queries from {source} to {target}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, revision=revision).to(device).eval()
    translated = {}
    for items in batched(queries.items(), 32):
        inputs = tokenizer(
            [text for _, text in items], padding=True, truncation=True, max_length=192, return_tensors="pt",
        ).to(device)
        outputs = model.generate(**inputs, num_beams=4, max_length=128)
        texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        translated.update({qid: text for (qid, _), text in zip(items, texts, strict=True)})
    if any(not text.strip() for text in translated.values()):
        raise ValueError(f"{model_id} returned an empty translation")
    write_json(path, translated)
    return translated, metadata


def load_topics(case: Case, cache_dir: Path, device: torch.device) -> Topics:
    query_language = case.query_language
    if case.suite == "miracl":
        source_language = case.doc_language
        queries = dict(tsv_text(miracl_file(source_language, "topics")))
        qrels = read_qrels(miracl_file(source_language, "qrels"))
        relevant_grade = 1
    elif case.suite == "mmarco-dev":
        source_language = query_language
        queries = dict(tsv_text(mmarco_queries(source_language, "dev")))
        qrels = read_qrels(mmarco_file("data/qrels.dev.small.tsv"))
        relevant_grade = 1
    else:
        year = TRECS[case.suite]
        source_language = "en"
        topic_name = f"msmarco-test{year}-queries.tsv.gz"
        qrel_name = f"{year}qrels-pass.txt"
        topics_path = download_small(
            f"https://msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking/{topic_name}",
            cache_dir / "trec" / topic_name,
        )
        with gzip.open(topics_path, "rt", encoding="utf-8") as file:
            queries = dict(line.rstrip("\r\n").split("\t", 1) for line in file)
        qrels = read_qrels(download_small(
            f"https://trec.nist.gov/data/deep/{qrel_name}", cache_dir / "trec" / qrel_name,
        ))
        relevant_grade = 2

    if missing := qrels.keys() - queries.keys():
        raise ValueError(f"{case.suite} is missing query text for {len(missing)} judged queries")
    queries = {qid: queries[qid] for qid in qrels}
    translation = None
    if source_language != query_language:
        queries, translation = translate_queries(queries, source_language, query_language, cache_dir, device)
    return Topics(queries, qrels, relevant_grade, translation)


def corpus_documents(case: Case) -> Iterator[tuple[str, str]]:
    language = case.doc_language
    if case.suite != "miracl":
        yield from tsv_text(mmarco_collection(language))
        return
    prefix = f"miracl-corpus-v1.0-{language}"
    snapshot = Path(snapshot_download(
        MIRACL_CORPUS, repo_type="dataset", revision=MIRACL_CORPUS_REVISION,
        allow_patterns=[f"{prefix}/docs-*.jsonl.gz"],
    ))
    shards = sorted((snapshot / prefix).glob("docs-*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No MIRACL shards for {language} in {snapshot}")
    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as file:
            for line in file:
                document = json.loads(line)
                yield str(document["docid"]), f"{document['title']} {document['text']}".strip()


def sample_documents(
    rows: Iterable[tuple[str, str]], judged_ids: set[str], distractors: int, seed: int,
) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    judged, sampled = {}, []
    unjudged = 0
    for docid, text in rows:
        if docid in judged_ids:
            judged[docid] = text
            if not distractors and len(judged) == len(judged_ids):
                break
        elif distractors:
            unjudged += 1
            if len(sampled) < distractors:
                sampled.append((docid, text))
            elif (slot := rng.randrange(unjudged)) < distractors:
                sampled[slot] = docid, text
    if missing := judged_ids - judged.keys():
        raise ValueError(f"Corpus is missing {len(missing)} judged passages, including {min(missing)}")
    return list(judged.items()) + sampled


def pool_documents(case: Case, topics: Topics, cache_dir: Path, distractors: int, seed: int):
    judged = topics.judged_documents
    digest = hashlib.sha256("\n".join(sorted(judged)).encode()).hexdigest()[:16]
    pool_dir = cache_dir / "pools" / f"{case.suite}-{digest}-{distractors}-{seed}"
    path = pool_dir / f"{case.corpus}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))

    print(f"Preparing {case.suite} {case.doc_language} passage pool", flush=True)
    if case.suite == "miracl" or case.doc_language == "en":
        rows = sample_documents(corpus_documents(case), judged, distractors, seed)
    else:
        # Use one set of MS MARCO passage IDs across all aligned languages.
        reference = pool_documents(Case(case.suite, "en-en"), topics, cache_dir, distractors, seed)
        ids = {docid for docid, _ in reference}
        rows = sample_documents(corpus_documents(case), ids, 0, seed)
        texts = dict(rows)
        rows = [(docid, texts[docid]) for docid, _ in reference]
    write_json(path, rows)
    return rows
