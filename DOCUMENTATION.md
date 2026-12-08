# Cross-language retrieval design

Compare pretrained, supervised, and distilled embedding models on Vietnamese–English passage retrieval in both directions. Measure how pretrained and fine-tuned cross-encoders rerank the retrieved passages. The final benchmarks also cover same-language retrieval and transfer to English→French and English→Chinese. Train and benchmark on Kaggle T4s and select checkpoints for the local demo. [Notebook setup](README.md#kaggle-notebook)

```mermaid
flowchart LR
    A["mMARCO v2 TSVs"] --> B["Aligned sample JSON"]
    B --> C["Embedding training and validation"]
    B --> D["Reranker training and validation"]
    C --> E["Selected embedding checkpoint"]
    D --> F["Selected reranker checkpoint"]
    E --> G["Final benchmarks"]
    F --> G
    H["Pretrained baselines"] --> G
    G --> I["Quality and runtime reports"]
```

## Codebase and encoders

Sentence Transformers handles tokenization, pooling, and normalization. PyTorch handles the training steps and cross-GPU negatives through DistributedDataParallel. One shared encoder processes queries and passages independently. It returns one L2-normalized vector per text, so dot product gives cosine similarity. Model revisions are pinned. [Model registry](retrieval/models.py) · [Training loop](retrieval/train.py)

| Model keys | Pooling and input formatting |
| --- | --- |
| `me5-small`, `me5-base`, `me5-large` | Masked mean. Use the literal `query: ` and `passage: ` prefixes in every language. |
| `bge-m3` | Dense retrieval uses the final `[CLS]` state. Feed raw text. |
| `xlm-roberta`, `xlm-roberta-large` | Masked mean on raw text. Large has 24 layers and a hidden size of 1,024. |
| `mbert` | Official multilingual cased Base checkpoint with 12 layers and a hidden size of 768. Masked mean on raw text. |
| `mminilmv2-l6`, `mminilmv2-l12` | Multilingual backbones distilled from XLM-R Large, with a hidden size of 384. Masked mean on raw text. |
| `qwen3-0.6b` | Trainable embedding model and pretrained teacher. Use a query instruction, raw passage text, left padding, and the last non-padding token. |

The raw XLM-R, mBERT, and mMiniLMv2 checkpoints use masked mean as a retrieval design choice. Pooling operates on final token states, so the loader disables the optional learned classifier pooler. This explains `UNEXPECTED` messages for `pooler.dense.*`. Each model retains its own tokenizer, even when vocabularies overlap. [Encoder implementation](retrieval/models.py) · [mE5 recipe](https://huggingface.co/intfloat/multilingual-e5-large) · [BGE-M3 dense pooling](https://huggingface.co/BAAI/bge-m3/blob/main/1_Pooling/config.json) · [Qwen3 recipe](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

## Training and validation

Use the Google-translated **mMARCO v2** release with original English and aligned Vietnamese text. A training triple contains a query ID, a positive passage ID, and a negative passage ID. At seed 42, sample one random released triple per selected query ID, with **10,000 training and 1,000 validation triples** in query-disjoint splits. Both language versions of a query share the split. Preparation reads the raw TSVs, saves the selected texts and IDs to `data/mmarco-sample.json`, and deletes its temporary downloads. Plan for about 8 GB of scratch space during preparation. Reuse the saved sample across runs. [mMARCO release](https://github.com/unicamp-dl/mMARCO) · [Data preparation](retrieval/data.py)

For validation, both trainers pool the distinct positive and negative passage IDs in the 1,000 held-out triples. Each direction uses text from its target passage language and treats the held-out positive passage as relevant. Both trainers log Recall, MRR, and nDCG at 5, 10, and 20 per direction and average each metric over the two directions. [Embedding validation](retrieval/train.py#L116) · [Reranker validation](reranking/train.py#L43)

### Embedding models

```bash
bash scripts/train.sh me5-small --device cuda --wandb-mode offline
```

```mermaid
flowchart LR
    A["16 aligned triples"] --> B["VI queries + EN passages"]
    B --> C["Optimizer update 1"]
    C --> D["EN queries + VI passages on the same IDs"]
    D --> E["Optimizer update 2"]
```

- **Training.** Each T4 handles eight triples per direction. Gather positive and explicit negative passage vectors across ranks, then deduplicate by passage ID. Each directional update applies contrastive cross-entropy to scores for 16 queries against up to 32 distinct candidates. The first update takes effect before the second forward pass. Ten epochs schedule **12,500 updates**. [Training loop](retrieval/train.py)
- **Optimization.** Full fine-tuning uses FP16 mixed precision, caps of 64 query and 160 passage tokens, and cosine scores with temperature 0.05. AdamW uses learning rate `2e-5` by default. mE5-large, BGE-M3, XLM-R Large, and Qwen3-Embedding-0.6B use `1e-5` and gradient checkpointing. Weight decay is 0.01, warmup is 10%, decay is cosine, and gradient clipping is 1.0. [Model settings](retrieval/models.py)
- **Validation.** Each epoch re-encodes the held-out queries and the entire held-out passage pool with the current embedding model. It scores every query against the pool and keeps the top 20. Mean Recall@20 selects the checkpoint, with mean nDCG@10 as the tiebreaker. Each run keeps up to two record-setting checkpoints under `best` and `previous-best`. Per-direction metrics go to `history.json` and W&B when enabled. [Embedding validation and checkpoint selection](retrieval/train.py)

### DistillCSE

The default teachers are the best supervised **mE5-large** and **BGE-M3** checkpoints plus pretrained **Qwen3-Embedding-0.6B**. Freeze each teacher and cache its training query and passage vectors so batches can be reshuffled without encoding again. The student matches teacher scores for the same candidate IDs and column order, which lets embeddings have different dimensions. Teacher caches are tied to the prepared sample hash. Local checkpoint folders and Hugging Face model IDs are accepted. [Distillation and cache](retrieval/distillation.py) · [Checkpoint loading](retrieval/checkpoints.py)

Run individual teachers and the ensemble against a supervised run with the same student initialization and sample. The ensemble averages teacher cosine logits. Group-P shuffles the temperature-scaled logits within cumulative-probability bands with `P=0.1`. The loss adds `0.2 × KL(teacher ∥ student)` to supervised contrastive cross-entropy. The default teacher and student temperatures are both 0.05. [DistillCSE paper](https://aclanthology.org/2023.findings-emnlp.547/) · [LM-KD reference](https://github.com/phongdq25/LM-KD/blob/4fecdf46f19edd5809dcf0838ac5852cee05034a/src/baselines/embedding/distillcse/loss.py)

Distilled students use the same validation pool and checkpoint selection as supervised embedding models. [Distillation commands](README.md#distillcse)

### Cross-encoder rerankers

- **Training.** Initialize from the mMARCO-trained multilingual MiniLM (`mmarco-minilm`) or BGE Reranker v2 M3 (`bge-reranker-v2-m3`). Each triple yields a positive and a negative query–passage pair in each direction, for 40,000 labeled pairs at the default sample size. The cross-encoder scores each pair jointly and the Sentence Transformers trainer optimizes binary cross-entropy. [Reranker trainer](reranking/train.py) · [Sentence Transformers MS MARCO recipes](https://www.sbert.net/examples/cross_encoder/training/ms_marco/README.html)
- **Launcher settings.** Train for 10 epochs on two CUDA GPUs with FP16 mixed precision. The shared 512-token budget includes the query, passage, and special tokens. Overlength pairs are trimmed from the longer input until they fit. Use `--max-length` to set the shared budget. On two GPUs, MiniLM uses 16 pairs per GPU per step. BGE uses eight pairs per GPU with two gradient accumulation steps. [Training launcher](scripts/train_reranker.sh)
- **Validation.** Before training, a fixed embedding model searches the held-out pool once per direction and retrieves up to 50 candidates per query. Each epoch the reranker reorders the first 20 of those same candidates. All held-out queries contribute to the metrics, including queries whose positive passage was missed by the retriever. Mean nDCG@10 selects `runs/<model>/best`, and the run records its inputs and metrics in `run.json` and `history.json`. [Reranker validation and checkpoint selection](reranking/train.py)

The validation retriever defaults to pretrained mE5-small. To use the supervised checkpoint from the embedding example, pass it to both reranker runs.

```bash
bash scripts/train_reranker.sh mmarco-minilm --retriever-checkpoint runs/me5-small/best
bash scripts/train_reranker.sh bge-reranker-v2-m3 --retriever-checkpoint runs/me5-small/best
```

## Final evaluation

Select checkpoints on the prepared validation split, then benchmark them on the standalone suites below with their own queries and relevance judgments. Each language pair names the query language first. Use matching suites, pairs, corpus scope, pool seed, token limits, batch sizes, and hardware when comparing runs. [Benchmark cases](retrieval/benchmarks.py) · [Shared evaluator](retrieval/evaluate.py)

| Benchmark | Query → passage languages | Judgments |
| --- | --- | --- |
| mMARCO dev-small | vi→en, en→vi, en→en, vi→vi, en→fr, en→zh | Shared MS MARCO judgments for 6,980 queries. |
| TREC DL 2019 and 2020 | Same pairs on aligned mMARCO passages | Graded passage judgments. Translate English test queries to Vietnamese where required. |
| MIRACL dev | Native en→en, fr→fr, zh→zh. Adapted vi→en, en→fr, en→zh. | Translate the queries for adapted pairs and keep the original passage IDs and judgments. |

- **Search scope.** The default pool contains all judged passages plus up to 50,000 seeded distractors. mMARCO uses the same passage IDs across languages. Pool preparation downloads the corresponding corpus files. `--scope full` searches the entire target corpus using disk-backed vectors. Full-corpus reranking uses a reusable SQLite cache to look up passage text. [Benchmark loaders](retrieval/benchmarks.py) · [Vector index](retrieval/index.py) · [Passage text cache](reranking/corpus.py)
- **Quality.** Report Recall, MRR, and graded nDCG at 5, 10, and 20 per pair. TREC Recall and MRR treat grades 2 and 3 as relevant. [Metrics](retrieval/metrics.py) · [TREC DL judgments](https://trec.nist.gov/data/deep2020.html)
- **Runtime.** After warmup, the dense evaluator times query tokenization, encoding, and search. The reranking evaluator also times passage lookup, pair tokenization, scoring, and sorting. Reports include average, p50, and p99 batch latency, batch throughput, process RSS, and CUDA peak allocated and reserved memory, plus overall queries per second. Translation and index preparation run before timing. Use `--query-batch-size 1` to measure single-query latency. [Profiling code](retrieval/evaluate.py)

### Embedding benchmark

Run `scripts/evaluate.sh` for dense retrieval at depth 20. Use the model key alone for pretrained weights, or pass `--checkpoint` with the saved weights from supervised training or DistillCSE. The commands below compare three mE5-small variants across every suite and language pair in the table. Reports default to `reports/`. [Embedding evaluation commands](README.md#evaluation)

```bash
bash scripts/evaluate.sh me5-small
bash scripts/evaluate.sh me5-small --checkpoint runs/me5-small/best
bash scripts/evaluate.sh me5-small --checkpoint runs/me5-small-distill-ensemble/best
```

### Reranking benchmark

The wrapper `scripts/evaluate_reranker.sh` runs `python3 -m reranking.evaluate` with the supplied arguments. The first positional argument is the embedding model key. `--checkpoint` selects the embedding weights and `--reranker` selects the cross-encoder weights. The evaluator uses the same benchmark suites, language pairs, and relevance judgments as the embedding evaluator. It retrieves 50 passages by bi-encoder similarity, scores the first 20 with the cross-encoder, and keeps the tail in dense order. [Evaluation wrapper](scripts/evaluate_reranker.sh) · [Reranking evaluator](reranking/evaluate.py)

For each suite and language pair, the report gives the original dense ordering's metrics under `results[].retriever_metrics` and the reranked ordering's metrics under `results[].metrics`. Both use the same candidates from that run. Compare nDCG@10 and MRR@10 to see what changed near the top. Recall@20 measures the same set of passages when only those 20 are reordered. [Report fields](retrieval/evaluate.py#L159)

These four runs use the same supervised mE5-small checkpoint and a shared 512-token budget. The default reranker is the original mMARCO-trained MiniLM. All four commands cover the same default suite and language pairs as the embedding benchmark. If your embedding run used a subset or customized the passage pool, add its `--suites`, `--pairs`, `--scope`, `--distractors`, and `--seed` settings to `common`. Omit `--checkpoint` and its path to use pretrained mE5-small.

```bash
common=(me5-small --checkpoint runs/me5-small/best --reranker-max-length 512)

bash scripts/evaluate_reranker.sh "${common[@]}" --output reports/minilm-pretrained.json
bash scripts/evaluate_reranker.sh "${common[@]}" --reranker runs/mmarco-minilm/best \
  --output reports/minilm-finetuned.json
bash scripts/evaluate_reranker.sh "${common[@]}" --reranker BAAI/bge-reranker-v2-m3 \
  --output reports/bge-pretrained.json
bash scripts/evaluate_reranker.sh "${common[@]}" --reranker runs/bge-reranker-v2-m3/best \
  --output reports/bge-finetuned.json
```

To load the exact Hub revision used to initialize BGE, pass the `revision` recorded in `runs/bge-reranker-v2-m3/run.json` as `--reranker-revision` on the pretrained BGE command. [Training metadata](reranking/train.py#L133)

## Kaggle and deployment handoff

Install pinned packages directly into Kaggle’s Python with pip and select the CUDA 12.6 build for T4 x2. Keep caches in scratch space and use the same prepared sample for every comparison. Export the selected Sentence Transformers checkpoint with its tokenizer and retrieval settings. The upload script uses a write-enabled `HF_TOKEN` and creates private Hub model repos by default. [Kaggle setup](README.md#kaggle-notebook) · [Hub upload](README.md#push-to-hugging-face)

For the local demo, build a passage index for each target language with the selected embedding checkpoint. Retrieve 50 passages, rerank the first 20 with the selected multilingual MiniLM checkpoint, and display the first 10. Measure local latency separately from the T4 benchmarks. [Reranking commands](README.md#cross-encoder-reranking) · [Multilingual MiniLM reranker](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
