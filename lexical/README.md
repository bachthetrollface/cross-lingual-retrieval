# Translated-query BM25 benchmark

Run these commands in the project's [Kaggle T4 notebook](../README.md#kaggle-notebook), from the repository root after the main setup cell. The commands download corpora and public weights into the notebook environment.

~~~bash
python -m pip install -r lexical/requirements.txt
python -m lexical.evaluate --device cuda
~~~

By default this uses all 24 suite and language-pair combinations from the dense evaluation, with the same judged passages and up to 50,000 seeded distractors. Match any custom `--suites`, `--pairs`, `--scope`, `--distractors`, and `--seed` used by the dense run. For example, use `--suites miracl --pairs en-en vi-en --scope full` for the full English MIRACL corpus. The SQLite build streams the full corpus to disk, and its finished size includes stored passage text.

The baseline translates the benchmark's input query into the passage language with a pinned NLLB-200 distilled 600M checkpoint. Same-language cases go directly to BM25. The report records the benchmark's topic preparation under `translation` and the NLLB step under `query_translation`, so both steps of round-trip cases are visible. SQLite FTS5 indexes Unicode words in English and French, Underthesea-segmented words in Vietnamese, and Jieba-segmented words in Chinese. The index and query use the same analyzer. Equal scores follow corpus order, and queries with no lexical hits get empty rankings.

## Optional reranking on BM25 candidates

The standalone baseline uses BM25 for its final ranking. The runs below measure the effect of a cross-encoder on BM25 candidates. In the [final retrieval comparison](../README.md#final-retrieval-comparison), the reranker operates on the fused lexical and dense ranking.

These use the same four checkpoints and 512-token pair limit as the [dense reranking experiments](../DOCUMENTATION.md#reranking-benchmark). Each cross-encoder sees the original benchmark input query and passages retrieved by BM25. The default retrieves 50 and reranks the first 20.

~~~bash
common=(--device cuda --reranker-max-length 512)

python -m lexical.evaluate "${common[@]}" --rerank \
  --output reports/nllb-bm25-minilm-pretrained.json
python -m lexical.evaluate "${common[@]}" --reranker runs/mmarco-minilm/best \
  --output reports/nllb-bm25-minilm-finetuned.json
python -m lexical.evaluate "${common[@]}" --reranker BAAI/bge-reranker-v2-m3 \
  --output reports/nllb-bm25-bge-pretrained.json
python -m lexical.evaluate "${common[@]}" --reranker runs/bge-reranker-v2-m3/best \
  --output reports/nllb-bm25-bge-finetuned.json
~~~

Use `--reranker-revision` to match the Hub revision in the corresponding dense run. Trained reranker paths can also be replaced by their exported Hub model IDs.

Each case reports Recall, MRR, and graded nDCG at 5, 10, and 20 using the shared scorer. BM25-only metrics are under `metrics` in the baseline report and `retriever_metrics` in the reranking reports. All judged queries count, including zero-hit queries. The `profile` field measures lexical search and optional reranking with cached translations. For cross-language cases, `end_to_end_profile` includes warmed-up live NLLB by default. Use `--no-profile-live-translation` to skip the second pass. Model loading, corpus preparation, and index building happen before timed batches.
