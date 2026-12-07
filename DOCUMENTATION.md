# Cross-language retrieval design

Compare pretrained, supervised, and distilled bi-encoders on Vietnamese–English passage retrieval in both directions. Evaluate same-language retrieval and transfer to English→French and English→Chinese. Train and benchmark on Kaggle T4s and hand off a compact checkpoint for the local demo. The [README](README.md) has the notebook cells and launch commands.

```mermaid
flowchart LR
    A["mMARCO v2 TSVs"] --> B["Aligned sample JSON"]
    B --> C["Supervised or DistillCSE training"]
    C --> D["Saved checkpoint"]
    D --> F["Standalone evaluation"]
    E["Pretrained checkpoint"] --> F
    F --> G["Quality and runtime report"]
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
| `qwen3-0.6b` | Teacher. Use a query instruction, raw passage text, left padding, and the last non-padding token. |

The raw XLM-R, mBERT, and mMiniLMv2 checkpoints use masked mean as a retrieval design choice. Pooling operates on final token states, so the loader disables the optional learned classifier pooler. This explains `UNEXPECTED` messages for `pooler.dense.*`. Each model retains its own tokenizer, even when vocabularies overlap. [Encoder implementation](retrieval/models.py) · [mE5 recipe](https://huggingface.co/intfloat/multilingual-e5-large) · [BGE-M3 dense pooling](https://huggingface.co/BAAI/bge-m3/blob/main/1_Pooling/config.json) · [Qwen3 recipe](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

## Data and training

Use the Google-translated **mMARCO v2** release with original English and aligned Vietnamese text. A training triple contains a query ID, a positive passage ID, and a negative passage ID. At seed 42, sample one random released triple per selected query ID, with **10,000 training and 1,000 validation triples** in query-disjoint splits. Both language versions of a query share the split. Preparation reads the raw TSVs, saves the selected texts and IDs to `data/mmarco-sample.json`, and deletes its temporary downloads. Plan for about 8 GB of scratch space during preparation. Reuse the saved sample across runs. [mMARCO release](https://github.com/unicamp-dl/mMARCO) · [Data preparation](retrieval/data.py)

```mermaid
flowchart LR
    A["16 aligned triples"] --> B["VI queries + EN passages"]
    B --> C["Optimizer update 1"]
    C --> D["EN queries + VI passages on the same IDs"]
    D --> E["Optimizer update 2"]
```

- **Batching.** Each T4 handles eight triples per direction. Gather positive and explicit negative passage vectors across ranks, then deduplicate by passage ID. Each directional update scores 16 queries against up to 32 distinct candidates. The first update takes effect before the second forward pass. Ten epochs schedule **12,500 updates**.
- **Optimization.** Full fine-tuning uses FP16 mixed precision, caps of 64 query and 160 passage tokens, and cosine scores with temperature 0.05. AdamW uses learning rate `2e-5` for the smaller encoders and `1e-5` with gradient checkpointing for mE5-large, BGE-M3, and XLM-R Large. Weight decay is 0.01, warmup is 10%, decay is cosine, and gradient clipping is 1.0.
- **Selection.** Each epoch ranks against the held-out triples’ pooled passages in both directions. Select the higher mean Recall@20, with mean nDCG@10 as the tiebreaker. Keep up to two record-setting checkpoints at `best` and `previous-best`. W&B and `history.json` record per-direction metrics. [Training loop](retrieval/train.py)

## DistillCSE

The default teachers are the best supervised **mE5-large** and **BGE-M3** checkpoints plus pretrained **Qwen3-Embedding-0.6B**. Freeze each teacher and cache its training query and passage vectors so batches can be reshuffled without encoding again. The student matches teacher scores for the same candidate IDs and column order, which lets embeddings have different dimensions. Teacher caches are tied to the prepared sample hash. Local checkpoint folders and Hugging Face model IDs are accepted. [Distillation and cache](retrieval/distillation.py) · [Checkpoint loading](retrieval/checkpoints.py)

Run individual teachers and the ensemble against a supervised run with the same student initialization and sample. The ensemble averages teacher cosine logits. Group-P shuffles the temperature-scaled logits within cumulative-probability bands with `P=0.1`. The loss adds `0.2 × KL(teacher ∥ student)` to supervised contrastive cross-entropy. The default teacher and student temperatures are both 0.05. [DistillCSE paper](https://aclanthology.org/2023.findings-emnlp.547/) · [LM-KD reference](https://github.com/phongdq25/LM-KD/blob/4fecdf46f19edd5809dcf0838ac5852cee05034a/src/baselines/embedding/distillcse/loss.py)

## Standalone evaluation

Evaluate pretrained, fine-tuned, and distilled weights through the same entry point. Each language pair names the query language first. Use matching suites, pairs, candidate scope, token caps, and hardware for comparisons. [Evaluator](retrieval/evaluate.py)

| Benchmark | Query → passage languages | Judgments |
| --- | --- | --- |
| mMARCO dev-small | vi→en, en→vi, en→en, vi→vi, en→fr, en→zh | Shared MS MARCO judgments for 6,980 queries. |
| TREC DL 2019 and 2020 | Same pairs on aligned mMARCO passages | Graded passage judgments. Translate English test queries to Vietnamese where required. |
| MIRACL dev | Native en→en, fr→fr, zh→zh. Adapted vi→en, en→fr, en→zh. | Translate the queries for adapted pairs and keep the original passage IDs and judgments. |

- **Search scope.** The default pool contains all judged passages plus up to 50,000 seeded distractors. mMARCO uses the same passage IDs across languages. Pool preparation downloads the corresponding corpus files. `--scope full` searches the entire target corpus using disk-backed vectors. [Benchmark loaders](retrieval/benchmarks.py) · [Index implementation](retrieval/index.py)
- **Quality.** Report Recall, MRR, and graded nDCG at 5, 10, and 20 per pair. TREC Recall and MRR treat grades 2 and 3 as relevant. [Metrics](retrieval/metrics.py) · [TREC DL judgments](https://trec.nist.gov/data/deep2020.html)
- **Runtime.** After warmup, time synchronized query tokenization, encoding, and search through the returned passage IDs. Report average, p50, and p99 for batch latency, batch throughput, process RSS, and CUDA peak allocated and reserved memory. The JSON also records overall queries per second. Query translations and index construction run before timing. [Profiling code](retrieval/evaluate.py)

## Kaggle and deployment handoff

Install pinned packages directly into Kaggle’s Python with pip and select the CUDA 12.6 build for T4 x2. Keep caches in scratch space and use the same prepared sample for every comparison. Export the selected Sentence Transformers checkpoint with its tokenizer and retrieval settings. The upload script uses a write-enabled `HF_TOKEN` and creates private Hub model repos by default. [Kaggle setup](README.md#kaggle-notebook) · [Hub upload](README.md#push-to-hugging-face)

For the local demo, mE5-small is the planned starting point. Build a passage index for each target language using the deployed checkpoint. The proposed two-stage demo retrieves 50 passages, reranks 20 with a separate multilingual MiniLM cross-encoder, and displays 10. Its latency is a separate measurement from the T4 benchmarks. [Multilingual MiniLM reranker](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
