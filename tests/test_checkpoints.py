import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from huggingface_hub.utils import filter_repo_objects

from retrieval.checkpoints import CHECKPOINT_CONFIG, resolve_checkpoint
from retrieval.push_to_hub import push_checkpoint


class CheckpointTest(unittest.TestCase):
    def test_local_directory_reads_saved_settings_without_hub_access(self):
        settings = {"model": "me5-large", "doc_length": 128}
        with TemporaryDirectory() as directory, patch("retrieval.checkpoints.hf_hub_download") as download:
            checkpoint = Path(directory)
            (checkpoint / CHECKPOINT_CONFIG).write_text(json.dumps(settings), encoding="utf-8")
            self.assertEqual(resolve_checkpoint(str(checkpoint)), (str(checkpoint.resolve()), None, settings))
            download.assert_not_called()

    def test_hub_metadata_uses_the_resolved_commit(self):
        commit = "a" * 40
        settings = {"model": "me5-large", "doc_length": 96}
        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / "snapshots" / commit
            snapshot.mkdir(parents=True)
            metadata = snapshot / CHECKPOINT_CONFIG
            metadata.write_text(json.dumps(settings), encoding="utf-8")
            with patch("retrieval.checkpoints.hf_hub_download") as download:
                download.side_effect = [str(snapshot / "config.json"), str(metadata)]
                self.assertEqual(resolve_checkpoint("hf://user/teacher", "candidate"), ("user/teacher", commit, settings))
                self.assertEqual(download.call_args_list, [
                    call("user/teacher", "config.json", revision="candidate"),
                    call("user/teacher", CHECKPOINT_CONFIG, revision=commit),
                ])

    def test_upload_resolves_best_and_filters_non_model_files(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "epoch-01"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}", encoding="utf-8")
            (checkpoint / "model.safetensors").touch()
            best = Path(directory) / "best"
            best.symlink_to(checkpoint.name, target_is_directory=True)
            with patch.dict("os.environ", {"HF_TOKEN": "test-token"}), patch("retrieval.push_to_hub.HfApi") as hub:
                api = hub.return_value
                api.create_repo.return_value = SimpleNamespace(repo_id="user/student")
                api.upload_folder.return_value = SimpleNamespace(commit_url="https://huggingface.co/user/student/commit/abc")
                result = push_checkpoint(best, "user/student")

                self.assertEqual(result, "https://huggingface.co/user/student/commit/abc")
                hub.assert_called_once_with(token="test-token")
                api.create_repo.assert_called_once_with("user/student", repo_type="model", private=True, exist_ok=True)
                upload = api.upload_folder.call_args.kwargs
                self.assertEqual(upload["folder_path"], checkpoint.resolve())
                files = ["model.safetensors", CHECKPOINT_CONFIG, "1_Pooling/config.json", ".env", "data/sample.json"]
                self.assertEqual(list(filter_repo_objects(files, allow_patterns=upload["allow_patterns"])), files[:3])
