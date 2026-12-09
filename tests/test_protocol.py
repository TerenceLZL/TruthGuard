import tempfile
import unittest
from pathlib import Path

from phishing_chain.cli import parser
from phishing_chain.common import write_json
from phishing_chain.data import DATASETS, load_folds, partition
from phishing_chain.evidence import VOCAB, extract
from phishing_chain.models import ChainClassifier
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
                train_size = sum(len(fold) for j, fold in enumerate(folds, 1) if j != i)
                policy_size = train_size // 4
                self.assertEqual((sum(r["role"] == "detector" for r in train),
                                  sum(r["role"] == "rl" for r in train), len(test)),
                                 (train_size - policy_size, policy_size, len(folds[i - 1])))
                self.assertTrue(all(r["body"] == "  Ａ\tB\n" for r in train + test))
                self.assertEqual(len({r["id"] for r in train + test}), sum(map(len, folds)))
                self.assertEqual({r["fold"] for r in test}, {i})
                roles.update(r["id"] for r in test)
            self.assertEqual(len(roles), sum(map(len, folds)))

    def test_encoder_classifier_and_q_defaults(self):
        args = parser().parse_args(["cv"])
        self.assertEqual((args.q_lr, args.batch_size, args.exploration_transitions), (.001, 64, 60000))
        self.assertEqual((exploration_rate(0), exploration_rate(60000), exploration_rate(90000)), (1., .05, .05))
        self.assertAlmostEqual(exploration_rate(30000), .525)
        self.assertGreater(exploration_rate(30000), exploration_rate(30001))
        f = ChainClassifier()
        self.assertEqual((f.cell.hidden_size, f.head[0].out_features, f.head[2].p), (128, 256, .1))
