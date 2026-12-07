from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from retrieval.data import Sample, prepare
from retrieval.io import write_json


class PreparationCleanupTest(unittest.TestCase):
    def test_temporary_downloads_are_removed_after_the_sample_is_saved(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "sample.json"
            shared_collection = root / "english_collection.tsv"
            shared_collection.write_text("p1\tfirst passage\np2\tsecond passage\n", encoding="utf-8")
            remote_files = {
                "triples.train.ids.small.tsv": "q1\tp1\tp2\nq2\tp2\tp1\n",
                "english_queries.train.tsv": "q1\tfirst query\nq2\tsecond query\nunused\tunused query\n",
                "vietnamese_queries.train.tsv": "q1\tcâu hỏi một\nq2\tcâu hỏi hai\n",
                "vietnamese_collection.tsv": "p1\tđoạn một\np2\tđoạn hai\n",
            }
            downloads = []
            cache_dirs = set()

            def lookup(repo, filename, **kwargs):
                return str(shared_collection) if Path(filename).name == shared_collection.name else None

            def download(repo, filename, *, cache_dir, **kwargs):
                path = cache_dir / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(remote_files[path.name], encoding="utf-8")
                downloads.append(path)
                cache_dirs.add(cache_dir)
                return str(path)

            def save(path, data):
                self.assertEqual(len(downloads), len(remote_files))
                self.assertTrue(all(file.is_file() for file in downloads))
                write_json(path, data)

            with (
                patch("retrieval.data.try_to_load_from_cache", side_effect=lookup),
                patch("retrieval.data.hf_hub_download", side_effect=download),
                patch("retrieval.data.write_json", side_effect=save),
            ):
                prepare(output, train_count=1, val_count=1, seed=42)

            sample = Sample.load(output)
            self.assertEqual((len(sample.train), len(sample.validation)), (1, 1))
            self.assertEqual(set(sample.queries["en"]), {"q1", "q2"})
            self.assertEqual(sample.documents["en"]["p1"], "first passage")
            self.assertEqual(len(cache_dirs), 1)
            self.assertTrue(all(not cache_dir.exists() for cache_dir in cache_dirs))
            self.assertTrue(shared_collection.is_file())
