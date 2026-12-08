import unittest
from unittest.mock import Mock

import numpy as np
import torch

from reranking.models import rerank_batch
from reranking.train import HeldOutRerankingEvaluator, ValidationCase, training_pairs
from retrieval.data import Sample
from retrieval.index import PassageIndex, Shard


class RerankingTest(unittest.TestCase):
    def test_training_pairs_use_aligned_text_and_keep_the_validation_split_out(self):
        sample = Sample(
            train=[("q", "p", "n")],
            validation=[("held-out", "p", "n")],
            queries={"vi": {"q": "Câu hỏi"}, "en": {"q": "Question"}},
            documents={
                "en": {"p": "Positive", "n": "Negative"},
                "vi": {"p": "Liên quan", "n": "Không liên quan"},
            },
            sha256="fixture",
        )
        self.assertEqual(list(training_pairs(sample)), [
            {"query": "Câu hỏi", "passage": "Positive", "label": 1.0},
            {"query": "Câu hỏi", "passage": "Negative", "label": 0.0},
            {"query": "Question", "passage": "Liên quan", "label": 1.0},
            {"query": "Question", "passage": "Không liên quan", "label": 0.0},
        ])

    def test_reranking_scores_only_the_head_and_preserves_dense_ties_and_tail(self):
        model = Mock()
        model.predict.return_value = [0.2, 0.8, 0.5, 0.5]
        rankings = [["a", "b", "c"], ["b", "a", "d"]]
        lookup = Mock(return_value={"a": "Passage A", "b": "Passage B"})

        ranked = rerank_batch(model, [("q1", "First"), ("q2", "Second")], rankings, lookup, top_k=2, batch_size=3)

        self.assertEqual(ranked, [["b", "a", "c"], ["b", "a", "d"]])
        self.assertEqual(rankings, [["a", "b", "c"], ["b", "a", "d"]])
        lookup.assert_called_once_with({"a", "b"})
        model.predict.assert_called_once_with(
            [("First", "Passage A"), ("First", "Passage B"), ("Second", "Passage B"), ("Second", "Passage A")],
            batch_size=3, show_progress_bar=False,
        )

    def test_validation_includes_queries_whose_positive_is_missing_from_the_candidates(self):
        sample = Sample([], [("hit", "p1", "n"), ("miss", "p2", "n")], {}, {}, "fixture")
        case = ValidationCase(
            "vi-en", [("hit", "first"), ("miss", "second")],
            {"p1": "Positive", "n": "Negative"}, [["n", "p1"], ["n"]],
        )
        evaluator = HeldOutRerankingEvaluator([case], sample, top_k=2, batch_size=4)
        model = Mock()
        model.predict.return_value = [0.2, 0.9, 0.3]

        metrics = evaluator(model)

        self.assertEqual(metrics["val/vi-en/recall@20"], 0.5)
        self.assertEqual(metrics[evaluator.primary_metric], 0.5)

    def test_index_can_request_candidates_beyond_the_default_metric_cutoff(self):
        index = PassageIndex([
            Shard(np.asarray([f"doc-{i}" for i in range(12)]), torch.arange(12).float().reshape(-1, 1)),
            Shard(np.asarray([f"doc-{i}" for i in range(12, 25)]), torch.arange(12, 25).float().reshape(-1, 1)),
        ])
        query = torch.ones(1, 1)
        full = [f"doc-{i}" for i in reversed(range(25))]
        self.assertEqual(index.search(query), [full[:20]])
        self.assertEqual(index.search(query, k=50), [full])
