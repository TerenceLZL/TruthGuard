import tempfile
import unittest
from pathlib import Path

from phishing_chain.behavior_augmentation import TRAIN_OPERATORS, mutate_surface, select_variants
from phishing_chain.cli import parser
from phishing_chain.common import write_json
from phishing_chain.data import DATASETS, load_folds, partition
from phishing_chain.evidence import VOCAB, extract
from phishing_chain.models import ChainClassifier, TextClassifier
from phishing_chain.training import exploration_rate


class ProtocolTests(unittest.TestCase):
    def test_table_one_names_and_representative_matches_in_order(self):
        cases = [
            ("urgency", "within 2.5 days"), ("account_threat", "access temporarily disabled"),
            ("security_alert", "unusual sign-in"), ("service_expiry_quota", "subscription has expired"),
            ("identity_claim", "ledger support team"), ("verify_identity", "verify your email address"),
            ("credential_request", "please log in"), ("one_time_code", "verification code"),
            ("link_instruction", "press the button"), ("web_address", "www.example.invalid"),
            ("download_instruction", "download the software"), ("financial_offer", "business partnership"),
            ("payment_request", "send $1,234.56"), ("bank_transfer", "wire transfer"),
            ("invoice", "billing address"), ("reward", "you have won"), ("refund", "money-back guarantee"),
            ("delivery", "your package"), ("personal_information", "phone number"),
            ("reply_request", "get back to me"), ("secrecy", "keep this confidential"),
            ("meeting", "conference calls"), ("document", "complete this form"), ("unsubscribe", "opt-out")]
        self.assertEqual([name for name, _, _ in VOCAB], [name for name, _ in cases])
        for name, body in cases:
            with self.subTest(name=name):
                self.assertIn(name, [r["type"] for r in extract(body)])
        self.assertNotIn("verify_identity", [r["type"] for r in extract("verify your email  address")])
        self.assertIn("verify_identity", [r["type"] for r in extract("verify  your email address")])

    def test_split_keeps_source_bytes_and_all_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / DATASETS[0]
            for i in range(1, 6):
                rows = [{"body": "  Ａ\tB\n", "label": "phishing" if j % 2 else "legitimate"} for j in range(8)]
                write_json(folder / f"{DATASETS[0]}_fold_{i}.json", rows)
            folds = load_folds(tmp, DATASETS[0])
            roles = set()
            for i in range(1, 6):
                train, test = partition(folds, i, 42)
                self.assertEqual((sum(r["role"] == "detector" for r in train),
                                  sum(r["role"] == "rl" for r in train), len(test)), (24, 8, 8))
                self.assertTrue(all(r["body"] == "  Ａ\tB\n" for r in train + test))
                self.assertEqual(len({r["id"] for r in train + test}), 40)
                self.assertEqual({r["fold"] for r in test}, {i})
                roles.update(r["id"] for r in test)
            self.assertEqual(len(roles), 40)

    def test_fenced_blocks_headers_and_quoted_lines(self):
        row = {"id": "x", "label": 1, "role": "rl", "group_id": "x"}
        protected = ("List-Unsubscribe: please contact us\nProject-Field: please contact us\nSubject: please contact us\n  please contact us\n> please contact us\n"
                     "~~~txt\nplease contact us\n~~~\n" + chr(96) * 3 + "\nplease contact us\n" + chr(96) * 3)
        for op in TRAIN_OPERATORS:
            self.assertIsNone(mutate_surface(dict(row, body=protected), op))
            body = protected + "\nplease contact us"
            v = mutate_surface(dict(row, body=body), op)
            self.assertGreater(v["mutation"]["start"], len(protected))
            self.assertEqual(v["body"][:len(protected)], protected)
        self.assertEqual(select_variants([], 0, [0], 42).tolist(), [])

    def test_joint_selection_is_round_robin_of_highest_remaining_per_class(self):
        rows, losses = [], []
        for label in [0, 1]:
            for target, loss in [(0, 5), (0, 100), (0, 90), (1, 4), (1, 3)]:
                rows.append({"role": "rl", "label": label, "target_type": target, "group_id": str(len(rows))})
                losses.append(loss)
        selected = select_variants(rows, 8, [0, 1], 42, grouped=True, scores=losses)
        for start in (0, 4):
            subset = selected[start:start + 4]
            self.assertEqual(sorted(losses[i] for i in subset), [3, 4, 90, 100])
            self.assertEqual({rows[i]["target_type"] for i in subset[:2]}, {0, 1})

    def test_encoder_classifier_and_q_defaults(self):
        args = parser().parse_args(["cv"])
        self.assertEqual((args.q_lr, args.batch_size, args.exploration_transitions), (.001, 64, 60000))
        self.assertEqual((exploration_rate(0), exploration_rate(60000), exploration_rate(90000)), (1., .05, .05))
        self.assertAlmostEqual(exploration_rate(30000), .525)
        self.assertGreater(exploration_rate(30000), exploration_rate(30001))
        f, text = ChainClassifier(), TextClassifier()
        self.assertEqual((f.cell.hidden_size, f.head[0].out_features, f.head[2].p), (128, 256, .1))
        self.assertEqual((text.net[0].in_features, text.net[0].out_features), (384, 256))
