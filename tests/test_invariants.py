import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from phishing_chain.evidence import VOCAB, extract
from phishing_chain.metrics import classification_metrics
from phishing_chain.models import ChainClassifier, double_dqn_target, legal_mask, terminal_reward
from phishing_chain.training import ChainEnvironment, sequences


class Invariants(unittest.TestCase):
    def test_unicode_and_original_offsets(self):
        body = "请核验：Click here to verify your account. Senha urgente."
        evidence = extract(body)
        self.assertTrue(evidence)
        for e in evidence:
            for s in e["spans"]:
                self.assertEqual(body[s["start"]:s["end"]], s["text"])

    def test_masks_and_stop(self):
        available = torch.tensor([[1, 0, 1], [0, 0, 0], [1, 1, 1]], dtype=torch.bool)
        selected = torch.tensor([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.bool)
        mask = legal_mask(available, selected, torch.tensor([1, 0, 6]), 6)
        self.assertEqual(mask.tolist(), [[False, False, True, True], [False, False, False, True], [False, False, False, True]])

    def test_double_target_selects_online_evaluates_target_and_masks_terminal(self):
        online = torch.tensor([[100., 3., 2.], [100., 3., 2.]])
        target = torch.tensor([[999., 7., 40.], [999., 7., 40.]])
        legal = torch.tensor([[False, True, True], [False, True, True]])
        result = double_dqn_target(online, target, legal, torch.tensor([.5, -1.]), torch.tensor([False, True]))
        torch.testing.assert_close(result, torch.tensor([7.5, -1.]))

    def test_terminal_reward_once_and_cost_only_for_selection(self):
        reward = terminal_reward(torch.tensor([.9, .1, .9, .1]), torch.tensor([1, 1, 1, 0]),
                                 torch.tensor([False, True, True, True]), torch.tensor([True, False, True, False]))
        torch.testing.assert_close(reward, torch.tensor([-.02, -1., .98, 1.]))

    def test_padding_and_empty_evidence_do_not_force_benign(self):
        torch.manual_seed(1)
        f = ChainClassifier(width=4, hidden=3).eval()
        body = torch.randn(2, 4)
        evidence = torch.randn(2, 5, 10)
        with torch.no_grad():
            p1 = f(body, evidence, torch.empty((2, 0), dtype=torch.long))
            p2 = f(body, evidence, torch.full((2, 5), -1))
        torch.testing.assert_close(p1, p2)
        seq = sequences(torch.zeros((2, 5), dtype=torch.bool), np.random.default_rng(42))
        self.assertEqual(tuple(seq.shape), (2, 0))

    def test_environment_rejects_repeat_and_matches_f_sequence(self):
        class Fake:
            k = 3
            def batch(self, ids, device):
                return self.b, self.e, self.a, self.y
        c = Fake()
        c.b, c.e = torch.randn(1, 4), torch.randn(1, 3, 10)
        c.a, c.y = torch.tensor([[1, 1, 0]], dtype=torch.bool), torch.tensor([1.])
        f = ChainClassifier(4, 3).eval()
        env = ChainEnvironment(c, f, [0], torch.device("cpu"), np.random.default_rng(42))
        env.step(torch.tensor([0]))
        with torch.no_grad():
            expected = f(c.b, c.e, torch.tensor([[0]])).sigmoid()
        torch.testing.assert_close(env.p, expected)
        with self.assertRaises(ValueError):
            env.step(torch.tensor([0]))
        _, _, _, done = env.step(torch.tensor([1]))
        self.assertTrue(done.item())

    def test_metrics_use_fixed_phishing_positive_class(self):
        labels = np.array([0, 0, 0, 0, 1, 1, 1], dtype=bool)
        predicted = np.array([False, False, False, True, False, False, True])
        # Include a positive at the decision boundary.
        probabilities = np.where(predicted, .5, np.nextafter(.5, 0.))
        m = classification_metrics(labels, probabilities)
        tp, tn = np.sum(labels & predicted), np.sum(~labels & ~predicted)
        fp, fn = np.sum(~labels & predicted), np.sum(labels & ~predicted)
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (tn, fp, fn, tp))
        self.assertEqual(m["fpr"], fp / (fp + tn))
        self.assertAlmostEqual(m["macro_precision"], np.mean([tn / (tn + fn), tp / (tp + fp)]))
        self.assertAlmostEqual(m["macro_recall"], np.mean([tn / (tn + fp), tp / (tp + fn)]))
        self.assertAlmostEqual(m["phishing_f1"], 2 * tp / (2 * tp + fp + fn))


if __name__ == "__main__":
    unittest.main()
