import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

from retrieval.data import DIRECTIONS, Sample
from retrieval.train import main, save_best


class TinyEncoder(nn.Module):
    query_length = 64
    doc_length = 160

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def save(self, path: Path) -> None:
        path.mkdir()
        (path / "model.safetensors").touch()


class CheckpointRetentionTest(unittest.TestCase):
    def test_save_keeps_the_two_latest_best_epochs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            encoder = TinyEncoder()
            for epoch, expected in ((1, ["epoch-01"]), (3, ["epoch-01", "epoch-03"]), (5, ["epoch-03", "epoch-05"])):
                save_best(encoder, output, epoch, {"epoch": epoch})
                self.assertEqual(sorted(path.name for path in output.glob("epoch-*")), expected)
                self.assertEqual((output / "best").readlink(), Path(expected[-1]))
                if len(expected) == 2:
                    self.assertEqual((output / "previous-best").readlink(), Path(expected[0]))
                else:
                    self.assertFalse((output / "previous-best").is_symlink())

    def test_failed_save_preserves_existing_checkpoints(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            encoder = TinyEncoder()
            save_best(encoder, output, 1, {"epoch": 1})
            save_best(encoder, output, 2, {"epoch": 2})
            with patch.object(encoder, "save", side_effect=OSError("write failed")):
                with self.assertRaisesRegex(OSError, "write failed"):
                    save_best(encoder, output, 3, {"epoch": 3})

            self.assertEqual(sorted(path.name for path in output.glob("epoch-*")), ["epoch-01", "epoch-02"])
            self.assertEqual((output / "best").readlink(), Path("epoch-02"))
            self.assertEqual((output / "previous-best").readlink(), Path("epoch-01"))


class TrainingProtocolTest(unittest.TestCase):
    def test_each_direction_updates_the_shared_encoder(self):
        sample = Sample(
            train=[("q", "p", "n")],
            validation=[("held-out", "p", "n")],
            queries={},
            documents={},
            sha256="fixture",
        )
        passes = []

        def loss(model, encoder, sample, batch, direction, teachers, args, workers):
            passes.append((direction, encoder.weight.item()))
            value = encoder.weight.square()
            return value, value, value.new_zeros(())

        with TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            args = [
                "train", "mbert", "--output", str(output), "--epochs", "1",
                "--device", "cpu", "--wandb-mode", "disabled",
            ]
            with (
                patch.object(sys, "argv", args),
                patch("retrieval.train.Sample.load", return_value=sample),
                patch("retrieval.train.DenseEncoder", TinyEncoder),
                patch("retrieval.train.direction_loss", side_effect=loss),
                patch("retrieval.train.save_best"),
                patch("retrieval.train.validate", return_value={"val/mean/recall@20": 1, "val/mean/ndcg@10": 1}),
            ):
                main()
            history = json.loads((output / "history.json").read_text())
            run = json.loads((output / "run.json").read_text())

        self.assertEqual([direction for direction, _ in passes], list(DIRECTIONS))
        self.assertLess(passes[1][1], passes[0][1])
        self.assertEqual(run["scheduled_updates"], 2)
        self.assertEqual(history[0]["optimizer_steps"], 2)
