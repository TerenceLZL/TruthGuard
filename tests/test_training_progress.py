"""Check that observation logging does not change the optimization trajectory."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from phishing_chain.common import seed_all
from phishing_chain.models import ChainClassifier
from phishing_chain.training import train_q, evaluate_policies, policy_settings, fit_classifier


class TinyCorpus:
    width, k = 4, 3

    def __init__(self):
        generator = torch.Generator().manual_seed(90)
        self.body = torch.randn(12, 4, generator=generator)
        self.evidence = torch.randn(12, 3, 10, generator=generator)
        self.available = torch.tensor([[1, 1, 0], [0, 0, 0], [1, 1, 1]] * 4, dtype=torch.bool)
        self.labels = torch.tensor([0, 1] * 6, dtype=torch.float)
        self.roles = np.array(["rl"] * 8 + ["test"] * 4)

    def ids(self, roles):
        return np.flatnonzero(np.isin(self.roles, list(roles)))

    def batch(self, ids, device):
        return tuple(x[ids].to(device) for x in (self.body, self.evidence, self.available, self.labels))


class ProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_logging_preserves_weights_and_actual_episode_return_accounting(self):
        c = TinyCorpus()
        seed_all(9)
        f = ChainClassifier(4, 3).eval()
        args = SimpleNamespace(device="cpu", seed=42, transitions=1080,
                               selection_budget=2, selection_cost=.04, target_sync_updates=2)
        seed_all(17)
        plain, plain_history = train_q(c, f, args)
        args.progress_interval = 100

        seed_all(17)
        logged, history = train_q(c, f, args)
        for key, value in plain.state_dict().items():
            torch.testing.assert_close(value, logged.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(plain_history["episodes"], history["episodes"])
        self.assertEqual(history["updates"], (args.transitions - 1000) // 4)
        self.assertEqual(history["progress"][0]["transitions"], 0)
        self.assertEqual(history["progress"][-1]["transitions"], args.transitions)
        numerator = sum(p["training_window_mean_return"] * p["completed_episodes_in_window"]
                        for p in history["progress"] if p["completed_episodes_in_window"])
        self.assertAlmostEqual(numerator / history["episodes"], history["mean_completed_episode_return"])

    def test_policy_ablations_and_configuration_validation(self):
        c = TinyCorpus()
        f = ChainClassifier(4, 3).eval()
        args = SimpleNamespace(device="cpu", seed=1, transitions=1016,
                               no_dueling=True, no_double=True, selection_cost=0.)
        q, history = train_q(c, f, args)
        self.assertFalse(q.dueling)
        self.assertFalse(history["settings"]["double_q"])
        args.selection_cost = -.1
        with self.assertRaises(ValueError):
            policy_settings(args)
        args.selection_cost = 0.
        args.target_sync_updates = 0
        with self.assertRaises(ValueError):
            policy_settings(args)

    def test_classifier_rejects_wrong_training_roles(self):
        corpus = TinyCorpus()
        for role in ("test", "rl"):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "assigned training pool"):
                fit_classifier(corpus, None, corpus.ids({role}), SimpleNamespace())

    def test_stop_denominator_and_selection_budget(self):
        c = TinyCorpus()
        f = ChainClassifier(4, 3).eval()
        ids = c.ids({"test"})
        budget = 1
        scores, _ = evaluate_policies(c, f, None, ids, torch.device("cpu"),
                                     policies=("empty", "random"), budget=budget, quiet=True)
        available = c.available[ids].sum(1).numpy()
        nonempty = available > 0
        for policy, selected in (("empty", np.zeros_like(available)), ("random", np.minimum(available, budget))):
            self.assertAlmostEqual(scores[policy]["immediate_stop_rate_nonempty"], (selected[nonempty] == 0).mean())
            self.assertAlmostEqual(scores[policy]["mean_selected_types"], selected.mean())


if __name__ == "__main__":
    unittest.main()
