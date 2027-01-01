"""Regression checks for the paper's complete and split training logs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from paper.experiment_logs import training_rows


class TrainingLogTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "pretrain" / "paper_mor_token_k3_rezero_seed1234"
        self.run.mkdir(parents=True)
        self.first = self.run / "training_metrics.part-01.jsonl"
        self.second = self.run / "training_metrics.part-02.jsonl"
        self.second.write_text('{"step":7010,"lm_loss":3.1}\n{"event":"trainer"}\n')
        self.first.write_text('{"step":7000,"lm_loss":3.2}\n')

    def test_reads_split_log_in_order(self):
        rows = training_rows(self.root, "rezero", 3)
        self.assertEqual([r["step"] for r in rows], [7000, 7010])

    def test_joined_copy_takes_precedence(self):
        full = self.run / "training_metrics.jsonl"
        full.write_text(json.dumps({"step": 10, "lm_loss": 4.2}) + "\n")
        rows = training_rows(self.root / "pretrain", "rezero", 3)
        self.assertEqual([r["step"] for r in rows], [10])

    def test_missing_part_fails_before_returning_partial_results(self):
        self.second.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "part-02"):
            next(training_rows(self.root, "rezero", 3))
