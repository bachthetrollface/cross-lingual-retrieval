# Cross-language passage retrieval

Fine-tuning for Sentence Transformers bi-encoders and a multilingual cross-encoder on English–Vietnamese mMARCO v2. mE5 keeps its retrieval prefixes, BGE-M3 uses dense CLS pooling, and the masked language models use mean pooling. Qwen3-Embedding uses a query instruction, unprefixed passages, and last-token pooling. [mMARCO release](https://github.com/unicamp-dl/mMARCO) · [Sentence Transformers modules](https://sbert.net/docs/sentence_transformer/usage/custom_models.html)

For checkpoint selection and comparable benchmark runs, see the [training, validation, and final evaluation protocol](DOCUMENTATION.md#training-and-validation).

## Setup

Use Python 3.12 or 3.13. Setup installs the pinned packages directly with `python3 -m pip`. Set `PYTHON` to use a specific interpreter. Setup defaults to PyTorch 2.15.0 with CUDA 13.2. Set `CUDA_WHEEL=cu126` for a CUDA 12 host or `CUDA_WHEEL=cpu` for local checks. [PyTorch CUDA support matrix](https://github.com/pytorch/pytorch/blob/v2.15.0/RELEASE.md#pytorch-cuda-support-matrix)

```bash
bash scripts/setup.sh
wandb login
python3 -m retrieval.data
```

Data preparation samples one random triple per selected query ID from the released training triples, then makes query-disjoint splits of 10,000 and 1,000. English and Vietnamese text are joined by the released query and passage IDs. Allow roughly 8 GB of scratch space. Preparation removes its temporary downloads after saving `data/mmarco-sample.json`.

### Kaggle notebook

Select **GPU T4 x2** and enable Internet in a Python 3.12 or 3.13 notebook. Copy the checkout to `/kaggle/working/cross-lingual-retrieval` if you attached it as an input. Run the setup cell before importing PyTorch or Transformers. Download caches go in `/tmp` to keep them out of notebook outputs. [Kaggle notebook storage and session limits](https://www.kaggle.com/docs/notebooks)

```python
import os
import subprocess
import sys
from kaggle_secrets import UserSecretsClient

os.chdir("/kaggle/working/cross-lingual-retrieval")
if not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["HF_HOME"] = "/tmp/retrieval-hf"
os.environ["TEACHER_CACHE_DIR"] = "/tmp/retrieval-teachers"
os.environ["PYTHON"] = sys.executable
subprocess.run(["bash", "scripts/setup.sh"], check=True, env={
    **os.environ, "CUDA_WHEEL": "cu126",
})
```

Run training in a separate notebook cell. `--device cuda` makes a GPU setup problem fail immediately. Use `--sample /kaggle/input/.../mmarco-sample.json` to reuse a prepared sample. Pass the same sample to teacher caching and distillation.

```bash
%%bash
set -e
"$PYTHON" -c 'import torch; assert torch.cuda.device_count() == 2; print(torch.cuda.get_device_name(0), torch.version.cuda)'
"$PYTHON" -m retrieval.data
bash scripts/train.sh me5-small --device cuda --wandb-mode offline
```

## Training

```bash
for model in me5-small me5-base me5-large bge-m3 xlm-roberta xlm-roberta-large mbert mminilmv2-l6 mminilmv2-l12 qwen3-0.6b; do
  bash scripts/train.sh "$model"
done
```

Use `bash scripts/train.sh me5-small` for a single run. `bash scripts/train.sh qwen3-0.6b --device cuda --wandb-mode offline` runs full fine-tuning for Qwen3-Embedding-0.6B. `GPUS=1` selects one GPU and `WANDB_MODE=offline` logs locally. Use `RUN_DIR=runs/name` for a repeat with different settings.

XLM-RoBERTa Large has 24 layers and a hidden size of 1,024. Google's official multilingual BERT checkpoint is Base, with 12 layers and a hidden size of 768. [XLM-RoBERTa Large config](https://huggingface.co/FacebookAI/xlm-roberta-large/blob/c23d21b0620b635a76227c604d44e43a9f0ee389/config.json) · [Google BERT releases](https://github.com/google-research/bert#pre-trained-models)

Each global batch of 16 triples produces two updates, first Vietnamese queries against English passages, then English queries against Vietnamese passages. With two GPUs, each rank handles eight triples and sees passages from both ranks as negatives. Ten epochs give 12,500 scheduled updates. Training uses FP16 mixed precision on CUDA, lengths of 64 query and 160 passage tokens, and gradient checkpointing for mE5-large, BGE-M3, XLM-RoBERTa Large, and Qwen3-Embedding-0.6B.

Start with AdamW at `1e-5` for the models that use gradient checkpointing by default and `2e-5` for the other models. Weight decay is `0.01` with a 10% linear warmup, cosine decay, and gradient clipping at `1.0`. Use `--lr` to override. Every epoch ranks against the held-out triples’ pooled passages. Mean Recall@20 across the two directions selects `runs/<name>/best`, with mean nDCG@10 as the tiebreaker. Each improvement moves the former best to `runs/<name>/previous-best` and removes any older retained checkpoint. W&B and `history.json` record per-direction metrics.

## DistillCSE

```bash
# Uses the best supervised mE5-large and BGE-M3 checkpoints and pretrained Qwen3.
bash scripts/cache_teachers.sh all
# For one run, use bash scripts/distill.sh me5-small ensemble.

# Run individual-teacher and ensemble comparisons for the smaller encoders in the sweep.
for student in me5-small me5-base mbert mminilmv2-l6 mminilmv2-l12; do
  for teacher in me5-large bge-m3 qwen3-0.6b ensemble; do
    bash scripts/distill.sh "$student" "$teacher"
  done
done
```

Students start from the same pretrained weights as the supervised comparison. The loss adds `0.2 × KL` to the supervised contrastive loss over the same query–passage candidates. The ensemble averages teacher cosine logits before the softmax and Group-P shuffles scaled logits within cumulative-probability bands (`P=0.1`). Cached teacher embeddings let the student rebuild scores for each shuffled global batch. [LM-KD reference](https://github.com/phongdq25/LM-KD/blob/4fecdf46f19edd5809dcf0838ac5852cee05034a/src/baselines/embedding/distillcse/loss.py) · [DistillCSE paper](https://aclanthology.org/2023.findings-emnlp.547/)

For an XLM-RoBERTa Base student comparison, use `xlm-roberta` for both supervised training and distillation.

To use your own teachers, cache each model separately. Pass an exported checkpoint directory containing the config, tokenizer, and weights, or a Hugging Face model ID. `HF_TOKEN` supplies access to private models. You can pin a Hub branch, tag, or commit with `--checkpoint-revision`.

```bash
bash scripts/cache_teachers.sh me5-large --checkpoint /kaggle/input/my-teachers/me5-large
bash scripts/cache_teachers.sh bge-m3 --checkpoint username/vi-en-bge-m3 --checkpoint-revision main
bash scripts/cache_teachers.sh qwen3-0.6b
bash scripts/distill.sh me5-small ensemble --device cuda --wandb-mode offline
```

## Evaluation

```bash
bash scripts/evaluate.sh me5-small
bash scripts/evaluate.sh me5-small --checkpoint runs/me5-small/best
bash scripts/evaluate.sh me5-small --checkpoint runs/me5-small-distill-ensemble/best

# A targeted full-corpus run
bash scripts/evaluate.sh me5-small --suites miracl --pairs vi-en en-en --scope full --query-batch-size 128
```

| Suite | Query → passage language pairs |
| --- | --- |
| mMARCO dev-small, TREC DL 2019 and 2020 | vi→en, en→vi, en→en, vi→vi, en→fr, en→zh |
| MIRACL dev | en→en, fr→fr, zh→zh, vi→en, en→fr, en→zh |

TREC DL supplies the judged MS MARCO test topics and graded qrels. The test queries are translated where needed. MIRACL cross-language cases translate the original queries while retaining the source passage collection and judgments. MIRACL has no native Vietnamese corpus. [TREC 2019](https://trec.nist.gov/data/deep2019.html) · [TREC 2020](https://trec.nist.gov/data/deep2020.html) · [MIRACL](https://project-miracl.github.io/)

The default pooled benchmark ranks all judged passages plus up to 50,000 seeded distractors per corpus. mMARCO pools share passage IDs across languages. Use `--scope full` for exhaustive retrieval over disk-backed vectors. English MIRACL alone requires about 63 GiB of vectors per 1,024-dimensional model.

Reports in `reports/` contain Recall, MRR, and graded nDCG at 5, 10, and 20 for each pair. TREC Recall and MRR count grades 2 and 3 as relevant. The timed phase includes query tokenization, encoding, search, and returned IDs. It reports average, p50, and p99 for batch latency, throughput, process RSS, and per-batch peak CUDA memory, plus overall queries per second. Translation and index construction happen before timing. Use `--query-batch-size 1` to measure single-query latency.

### Final retrieval comparison

| Run | Query and passage ranking |
| --- | --- |
| Translated-query BM25 | Translate each cross-language query into the passage language with NLLB. Rank passages by BM25. |
| Dense retrieval | Search with the original benchmark query and the selected dense checkpoint. |
| Hybrid retrieval | Run both retrievers on the same passage pool and fuse their ranked lists by passage ID. |
| Hybrid retrieval with reranking | Apply a cross-encoder to the top fused candidates using the original benchmark query. |

Compare hybrid retrieval against both standalone baselines to measure the effect of fusion. Compare the two hybrid runs on the same fused candidates to measure the effect of reranking. Match query IDs, passage scope, pool seed, and relevance judgments across all runs. Report quality per suite and language pair.

BM25 with a cross-encoder is an optional experiment for measuring reranking on lexical candidates.

Run the lexical baseline in the Kaggle T4 environment after the main setup cell.

```bash
python -m pip install -r lexical/requirements.txt
python -m lexical.evaluate --device cuda --output reports/nllb-bm25.json
```

Lexical and hybrid reports include `profile` for timing with cached translations and `end_to_end_profile` for cross-language timing with live NLLB by default. Use `--no-profile-live-translation` to skip the second pass. See the [lexical evaluation guide](lexical/README.md) for details.

### Hybrid evaluation

Run the hybrid evaluator in the same Kaggle environment. Use the same model, checkpoint, and passage-pool settings as the standalone dense and lexical runs.

```bash
dense=(me5-small --checkpoint runs/me5-small/best --device cuda)

python -m hybrid.evaluate "${dense[@]}" --fusion rrf --output reports/hybrid-rrf.json
python -m hybrid.evaluate "${dense[@]}" --fusion weighted-sum --alpha 0.7 \
  --output reports/hybrid-weighted-sum.json
python -m hybrid.evaluate "${dense[@]}" --fusion rrf --rerank --reranker-max-length 512 \
  --output reports/hybrid-rrf-reranked.json
```

`--fusion rrf` is the default and sums `1 / (k + rank)` for every list containing the passage, using one-based ranks and `--rrf-k 60` by default. `--fusion weighted-sum` min–max normalizes each retriever's returned scores per query and ranks by `(1 - alpha) * BM25 + alpha * dense`. A missing hit contributes zero, and a list with equal scores gives each returned hit a normalized score of one. `--alpha` defaults to `0.5`, with `0` reproducing the lexical ordering and `1` reproducing the dense ordering.

Both branches retrieve 50 candidates by default (`--candidate-k`). Fusion keeps 50 (`--retrieve-k`). With `--rerank`, MiniLM reranks the top 20 (`--rerank-k`) using the original query. Use `--reranker` to select another checkpoint and give the reranked run the same fusion settings as its hybrid comparison. Its JSON report includes the fused ranking's metrics under `retriever_metrics` and the reranked metrics under `metrics`.

## Cross-encoder reranking

Fine-tune the mMARCO-trained multilingual MiniLM planned for the local demo or BGE Reranker v2 M3. Each existing training triple supplies a positive and a negative pair in both language directions for the Sentence Transformers binary cross-entropy recipe. [MiniLM checkpoint](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) · [BGE reranker checkpoint](https://huggingface.co/BAAI/bge-reranker-v2-m3) · [Sentence Transformers MS MARCO recipes](https://www.sbert.net/examples/cross_encoder/training/ms_marco/README.html)

```bash
# Reuse data/mmarco-sample.json from retrieval.data.
bash scripts/train_reranker.sh mmarco-minilm
bash scripts/train_reranker.sh bge-reranker-v2-m3
```

The launcher defaults to two CUDA GPUs and 10 epochs. The query, passage, and special tokens share a 512-token budget. If a pair exceeds it, the tokenizer trims from the longer side until it fits. Use `--max-length 256` for a shorter budget, `GPUS=1` for one GPU, or `RUN_DIR=runs/name` for a separate run. BGE starts with eight training pairs per device and two gradient accumulation steps.

The fixed retriever searches the held-out triples' pooled passages once. The reranker is evaluated each epoch on those candidates, retaining queries whose relevant passages were missed. Mean nDCG@10 across both directions selects `runs/<model>/best`. The run records `run.json` and `history.json`. To use a fine-tuned dense retriever, pass the same checkpoint via `--retriever-checkpoint` for training validation and `--checkpoint` for standalone evaluation.

Reranker training logs to W&B online by default in the `cross-lingual-retrieval` project. Use `--wandb-mode offline` to log locally, `--wandb-mode disabled` to turn it off, or `--wandb-project` to select another project. The launcher also accepts `WANDB_MODE` and `WANDB_PROJECT`.

```bash
# Compare the original MiniLM with its fine-tuned checkpoint on the default benchmark pairs.
bash scripts/evaluate_reranker.sh me5-small --reranker-max-length 512
bash scripts/evaluate_reranker.sh me5-small --reranker-max-length 512 \
  --reranker runs/mmarco-minilm/best
```

The benchmark uses the same suites, language pairs, and scopes as dense evaluation. By default it retrieves 50 passages, reorders the first 20, and preserves the order of the tail. Set `--retrieve-k` and `--rerank-k` to change the depths. Reports show dense-only metrics on that same candidate list alongside the reranked Recall, MRR, and graded nDCG at 5, 10, and 20. The runtime profile includes passage lookup, pair tokenization, scoring, and sorting. Full-corpus evaluation builds a reusable SQLite text cache in the evaluation cache directory. [Pretrained and fine-tuned MiniLM and BGE commands](DOCUMENTATION.md#reranking-benchmark)

## Push to Hugging Face

Set `HF_TOKEN` with write access to the destination. The script uploads model files from the checkpoint and prints the commit URL. New repos are private by default. Add `--public` to create a public repo. [Hugging Face access tokens](https://huggingface.co/docs/hub/en/security-tokens)

```bash
bash scripts/push_to_hub.sh runs/me5-small/best username/vi-en-me5-small
bash scripts/evaluate.sh me5-small --checkpoint username/vi-en-me5-small
```
