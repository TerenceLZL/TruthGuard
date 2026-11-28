import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from phishing_chain.cli import main
from phishing_chain.common import read_json, read_jsonl
from phishing_chain.data import DATASETS


class SmokePipeline(unittest.TestCase):
    def test_five_folds_from_json_through_encoder_training_and_summary(self):
        # A small randomly initialized BERT exercises the actual tokenizer, pooling,
        # GRU and D3QN paths. Predictions from this fixture have no scientific meaning.
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "encoder"
            model.mkdir()
            (model / "vocab.txt").write_text(
                "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nplease\ncontact\nus\nsecurity\nteam\n"
                "meeting\nwith\nverify\nyour\naccount\nmessage\n", encoding="utf8")
            tok = BertTokenizerFast(vocab_file=str(model / "vocab.txt"))
            tok.save_pretrained(model)
            torch.manual_seed(17)
            config = BertConfig(vocab_size=len(tok), hidden_size=384, num_hidden_layers=1,
                                num_attention_heads=6, intermediate_size=32)
            BertModel(config).save_pretrained(model, safe_serialization=True)
            folder = root / DATASETS[0]
            folder.mkdir()
            for i in range(1, 6):
                rows = [{"body": ("please contact us" if j % 2 else "security team") + f" message {i} {j}",
                         "label": "phishing" if j % 2 else "legitimate"} for j in range(8)]
                (folder / f"{DATASETS[0]}_fold_{i}.json").write_text(json.dumps(rows), encoding="utf8")
            out = root / "out"
            with redirect_stdout(StringIO()):
                main(["cv", "--data", str(root), "--model", str(model), "--output", str(out),
                      "--epochs", "1", "--transitions", "1012", "--threads", "1"])
            scores, tested = [], set()
            for fold in range(1, 6):
                d = out / f"fold_{fold}"
                arm = d / "grouped_hard_mutation"
                self.assertEqual(read_json(d / "split.json")["counts"], {"detector": 24, "rl": 8, "test": 8})
                self.assertEqual(read_json(d / "reference_training.json")["n_train"], 24)
                roles = {r["id"]: r["role"] for r in read_jsonl(d / "roles.jsonl")}
                selections = read_jsonl(arm / "selection.jsonl")
                self.assertTrue(selections)
                for row in selections:
                    self.assertIn(row["role"], ("detector", "rl"))
                    self.assertEqual(roles[row["parent_id"]], row["role"])
                    self.assertGreaterEqual(row["reference_bce"], 0)
                d_added = sum(r["role"] == "detector" for r in selections)
                self.assertEqual(read_json(arm / "classifier_training.json")["n_train"], 24 + d_added)
                q = read_json(arm / "q_training.json")
                self.assertEqual(q["n_rl_train"], 8 + len(selections) - d_added)
                self.assertEqual(q["updates"], 3)
                self.assertEqual(q["replay_capacity"], 50000)
                self.assertEqual(q["replay_batch_size"], 64)
                self.assertEqual(q["settings"]["learning_rate"], .001)
                self.assertEqual(q["exploration_transitions"], 60000)
                predictions = read_jsonl(arm / "test_predictions.jsonl")
                ids = {r["id"] for r in predictions}
                self.assertEqual(ids, {k for k, v in roles.items() if v == "test"})
                self.assertTrue(tested.isdisjoint(ids))
                tested.update(ids)
                scores.append(read_json(arm / "test.json")["metrics"]["rl"]["macro_f1"])
            self.assertEqual(len(tested), 40)
            result = read_json(out / "summary.json")["arms"]["grouped_hard_mutation"]["rl"]["macro_f1"]
            self.assertEqual(result["fold_values"], scores)
            self.assertAlmostEqual(result["mean"], float(np.mean(scores)))
            self.assertAlmostEqual(result["sample_std"], float(np.std(scores, ddof=1)))
