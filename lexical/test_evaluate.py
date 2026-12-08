import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from retrieval.benchmarks import SUITES, Topics, evaluation_cases

from lexical.evaluate import evaluate, parse_args
from lexical.translation import NllbTranslator


class TranslationCacheTests(unittest.TestCase):
    def test_same_language_bypasses_model_and_cross_language_cache_keeps_query_ids(self):
        translator = NllbTranslator(torch.device("cpu"), torch.float32)
        queries = {"b": "a question", "a": "another one"}
        with TemporaryDirectory() as directory, patch.object(
            translator, "translate", return_value=["câu hỏi", "một câu khác"],
        ) as translate:
            cache = Path(directory)
            self.assertEqual(translator.cached_queries(queries, "en", "en", cache, 2), (queries, None))
            translate.assert_not_called()
            expected = {"b": "câu hỏi", "a": "một câu khác"}
            self.assertEqual(translator.cached_queries(queries, "en", "vi", cache, 2)[0], expected)
            cached, metadata = translator.cached_queries(queries, "en", "vi", cache, 2)
            self.assertEqual(list(cached), ["b", "a"])
            self.assertEqual(metadata["target_code"], "vie_Latn")
            translate.assert_called_once_with(list(queries.values()), "en", "vi")


class LexicalEvaluationTests(unittest.TestCase):
    def test_default_case_matrix_matches_existing_benchmarks(self):
        with patch.object(sys, "argv", ["lexical.evaluate"]):
            args, cases = parse_args()
        self.assertEqual(cases, evaluation_cases(list(SUITES), None))
        self.assertEqual(len(cases), 24)
        self.assertEqual(args.retrieve_k, 20)
        self.assertTrue(args.profile_live_translation)

    def test_full_scope_uses_corpus_and_reuses_the_lexical_index(self):
        topics = Topics({"q": "café"}, {"q": {"answer": 1}}, 1, None)
        documents = [("decoy", "cafe"), ("answer", "café")]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(sys, "argv", [
                "lexical.evaluate", "--suites", "miracl", "--pairs", "en-en", "--scope", "full",
                "--device", "cpu", "--warmup-batches", "0", "--cache-dir", str(root),
                "--output", str(root / "report.json"),
            ]):
                args, cases = parse_args()
            with (
                patch("lexical.evaluate.load_topics", return_value=topics),
                patch("lexical.evaluate.corpus_documents", return_value=iter(documents)) as corpus,
                patch("lexical.evaluate.pool_documents") as pool,
            ):
                evaluate(args, cases)
                evaluate(args, cases)
                corpus.assert_called_once()
                pool.assert_not_called()
            result, = json.loads(args.output.read_text())["results"]
        self.assertEqual(result["documents"], 2)
        self.assertEqual(result["metrics"]["mrr@10"], 1.0)
        self.assertIsNone(result["query_translation"])
        self.assertNotIn("end_to_end_profile", result)

    def test_reranking_preserves_query_text_and_scores_both_rankings(self):
        documents = [("first", "apple"), ("answer", "apple")]
        topics = Topics(
            {"found": "quả táo", "miss": "không có"},
            {"found": {"answer": 2, "first": 1}, "miss": {"answer": 2}},
            2, {"model": "topic-preparation"},
        )
        fake = ModuleType("reranking.models")
        fake.load_reranker = Mock(return_value=(SimpleNamespace(max_seq_length=512), "repo/model", "abcdef12"))

        def rerank(_model, items, candidates, lookup, **_):
            self.assertEqual(list(items), list(topics.queries.items()))
            self.assertEqual(lookup({"answer"}), {"answer": "apple"})
            self.assertEqual(candidates, [["first", "answer"], []])
            return [["answer", "first"], []]

        fake.rerank_batch = rerank
        with TemporaryDirectory() as directory, patch.dict(sys.modules, {"reranking.models": fake}):
            root = Path(directory)
            with patch.object(sys, "argv", [
                "lexical.evaluate", "--suites", "mmarco-dl19", "--pairs", "vi-en", "--rerank",
                "--device", "cpu", "--warmup-batches", "0",
                "--cache-dir", str(root), "--output", str(root / "report.json"),
            ]):
                args, cases = parse_args()
            translations = {"found": "apple", "miss": "unmatched"}
            with (
                patch("lexical.evaluate.load_topics", return_value=topics),
                patch("lexical.evaluate.pool_documents", return_value=documents),
                patch.object(NllbTranslator, "cached_queries", return_value=(translations, {"model": "NLLB"})),
                patch.object(NllbTranslator, "prepare"),
                patch.object(NllbTranslator, "translate", return_value=list(translations.values())),
            ):
                evaluate(args, cases)
            result, = json.loads(args.output.read_text())["results"]

        self.assertEqual(result["binary_relevance_threshold"], 2)
        self.assertEqual(result["translation"], {"model": "topic-preparation"})
        self.assertEqual(result["query_translation"], {"model": "NLLB"})
        self.assertEqual(result["queries_without_matches"], 1)
        self.assertEqual(result["metrics"]["recall@20"], 0.5)
        self.assertEqual(result["metrics"]["mrr@10"], 0.5)
        self.assertEqual(result["retriever_metrics"]["mrr@10"], 0.25)
        self.assertEqual(result["end_to_end_profile"]["timed_batches"], 1)


if __name__ == "__main__":
    unittest.main()
