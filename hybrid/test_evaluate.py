import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from hybrid.evaluate import evaluate, parse_args
from hybrid.fusion import reciprocal_rank_fusion, weighted_sum
from lexical.index import analyzer_for, open_index
from lexical.translation import NllbTranslator
from retrieval.benchmarks import Topics
from retrieval.index import PassageIndex, Shard


class FusionTests(unittest.TestCase):
    def test_rrf_rewards_overlap_and_breaks_ties_by_passage_id(self):
        self.assertEqual(
            reciprocal_rank_fusion(["lexical", "joint"], ["dense", "joint"], limit=3),
            ["joint", "dense", "lexical"],
        )
        self.assertEqual(reciprocal_rank_fusion([], ["dense"], limit=3), ["dense"])

    def test_weighted_sum_uses_dense_alpha_with_only_one_branch_at_the_endpoints(self):
        lexical = [("lexical", 20.0), ("joint", 15.0), ("low", 10.0)]
        dense = [("dense", 0.9), ("joint", 0.8), ("low", 0.7)]
        self.assertEqual(weighted_sum(lexical, dense, limit=2, alpha=0.25), ["lexical", "joint"])
        self.assertEqual(weighted_sum(lexical, dense, limit=2, alpha=0.75), ["dense", "joint"])
        self.assertEqual(weighted_sum(lexical, dense, limit=3, alpha=0), ["lexical", "joint", "low"])
        self.assertEqual(weighted_sum(lexical, dense, limit=3, alpha=1), ["dense", "joint", "low"])

    def test_weighted_sum_handles_empty_and_constant_score_lists(self):
        dense = [("b", 0.2), ("a", 0.2)]
        self.assertEqual(weighted_sum([], dense, limit=2, alpha=0.5), ["a", "b"])
        self.assertEqual(weighted_sum([], dense, limit=2, alpha=0), [])
        with self.assertRaises(ValueError):
            weighted_sum([], dense, limit=2, alpha=float("nan"))


class IndexScoreTests(unittest.TestCase):
    def test_dense_scores_stay_aligned_across_shards(self):
        index = PassageIndex([
            Shard(np.array(["first", "second"]), torch.tensor([[1., 0.], [0., 1.]])),
            Shard(np.array(["third"]), torch.tensor([[0.5, 0.5]])),
        ])
        query = torch.tensor([[1., 0.], [0., 1.]])
        scored = index.search_with_scores(query, k=3)
        self.assertEqual(scored, [
            [("first", 1.), ("third", 0.5), ("second", 0.)],
            [("second", 1.), ("third", 0.5), ("first", 0.)],
        ])
        self.assertEqual(index.search(query, k=3), [[docid for docid, _ in hits] for hits in scored])

    def test_bm25_scores_are_higher_for_better_hits(self):
        rows = [("best", "apple"), ("next", "apple and some more words"), ("miss", "orange")]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fts.sqlite3"
            with open_index(path, lambda: rows, analyzer_for("en")) as index:
                scored = index.search_with_scores("apple", k=3)
                self.assertEqual(index.search("apple", k=3), [docid for docid, _ in scored])
                self.assertEqual([docid for docid, _ in scored], ["best", "next"])
                self.assertGreater(scored[0][1], scored[1][1])
                self.assertEqual(index.search_with_scores("unmatched", k=3), [])


class HybridEvaluationTests(unittest.TestCase):
    def test_both_cli_methods_use_benchmark_text_and_score_the_fused_ranking(self):
        rows = [("lex", "apple"), ("joint", "apple and some more words"), ("dense", "orange")]
        topics = Topics({"q": "quả táo"}, {"q": {"joint": 2}}, 2, None)
        fake = ModuleType("retrieval.models")
        fake.MODELS = {"me5-small": None}
        encoder = SimpleNamespace(
            source="fixture", revision="demo-revision", name="me5-small", query_length=32, doc_length=64,
            spec=SimpleNamespace(pooling="mean", doc_prefix="passage: "), to=Mock(),
        )
        encoder.to.return_value.eval.return_value = encoder
        fake.DenseEncoder = Mock(return_value=encoder)
        fake.inference_options = Mock(return_value=(torch.device("cpu"), torch.float32))

        def encode(_encoder, texts, *, query, **_):
            listed = list(texts)
            if query:
                self.assertEqual(listed, ["quả táo"])
                return torch.tensor([[1.]])
            self.assertEqual(listed, [text for _, text in rows])
            return torch.tensor([[0.], [0.5], [1.]])

        fake.encode = encode
        fake_reranker = ModuleType("reranking.models")
        fake_reranker.load_reranker = Mock(return_value=(SimpleNamespace(max_seq_length=512), "repo/model", "abcdef12"))

        def rerank(_model, items, candidates, lookup, **_):
            self.assertEqual(list(items), [("q", "quả táo")])
            self.assertEqual(candidates, [["dense", "lex", "joint"]])
            self.assertEqual(lookup({"joint"}), {"joint": rows[1][1]})
            return [["joint", "dense", "lex"]]

        fake_reranker.rerank_batch = rerank
        modules = {"retrieval.models": fake, "reranking.models": fake_reranker}
        for method, scope, extra in (
            ("rrf", "pool", ["--no-profile-live-translation"]),
            ("weighted-sum", "full", ["--alpha", "0.75", "--rerank"]),
        ):
            with self.subTest(method=method), TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
                root = Path(directory)
                args, cases = parse_args([
                    "me5-small", "--suites", "mmarco-dl19", "--pairs", "vi-en",
                    "--scope", scope, "--cache-dir", str(root), "--output", str(root / "report.json"),
                    "--fusion", method, "--candidate-k", "2", "--warmup-batches", "1", *extra,
                ])
                with (
                    patch("hybrid.evaluate.load_topics", return_value=topics),
                    patch("hybrid.evaluate.pool_documents", return_value=rows),
                    patch("hybrid.evaluate.corpus_documents", side_effect=lambda _: iter(rows)),
                    patch.object(NllbTranslator, "cached_queries", return_value=({"q": "apple"}, {"model": "NLLB"})),
                    patch.object(NllbTranslator, "prepare") as prepare,
                    patch.object(NllbTranslator, "translate", return_value=["apple"]) as translate,
                ):
                    evaluate(args, cases)
                report = json.loads(args.output.read_text())
                result, = report["results"]
                self.assertEqual(report["fusion"]["method"], method)
                self.assertEqual(result["metrics"]["mrr@10"], 1.0)
                self.assertEqual(result["documents"], 3)
                profiles = [result["profile"]]
                if method == "weighted-sum":
                    self.assertEqual(report["fusion"]["alpha"], 0.75)
                    self.assertAlmostEqual(result["retriever_metrics"]["mrr@10"], 1 / 3)
                    prepare.assert_called_once_with("vi")
                    self.assertEqual(translate.call_args_list, [call(["quả táo"], "vi", "en")] * 2)
                    profiles.append(result["end_to_end_profile"])
                else:
                    self.assertNotIn("end_to_end_profile", result)
                    prepare.assert_not_called()
                    translate.assert_not_called()
                for profile in profiles:
                    self.assertEqual(profile["timed_batches"], 1)
                    self.assertEqual(set(profile["batch_latency_ms"]), {"avg", "p50", "p95", "p99"})
                    self.assertGreater(profile["overall_throughput_qps"], 0)
                    self.assertGreater(profile["host_rss_mib"]["p50"], 0)


if __name__ == "__main__":
    unittest.main()
