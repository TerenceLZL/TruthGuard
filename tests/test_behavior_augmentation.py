import unittest

import numpy as np
import torch

from phishing_chain.behavior_augmentation import canonical_surface, fit_behavior_groups, mutate_surface, select_variants
from phishing_chain.evidence import extract
from phishing_chain.surface_normalization import extract_normalized


class BehaviorAugmentationTests(unittest.TestCase):
    def row(self, role="detector", body="Please contact us and click here to read the weekly report."):
        return {"id": "email-1", "body": body, "role": role, "label": 1, "group_id": "group-1"}

    def test_surface_contract_and_grounded_offsets(self):
        original = self.row()
        variant = mutate_surface(original, "cue_nbsp")
        self.assertNotEqual(original["body"], variant["body"])
        self.assertEqual(canonical_surface(original["body"]), canonical_surface(variant["body"]))
        self.assertEqual(variant["parent_id"], original["id"])
        self.assertEqual(variant["group_id"], original["group_id"])
        for node in extract(variant["body"]):
            for span in node["spans"]:
                self.assertEqual(span["text"], variant["body"][span["start"]:span["end"]])

    def test_sealed_test_and_heldout_operators(self):
        for role, operator in (("test", "cue_tab"), ("test", "cue_nbsp"), ("detector", "cue_tab")):
            with self.assertRaises(ValueError):
                mutate_surface(self.row(role), operator)

    def test_quoted_lines_and_urls_are_not_mutated(self):
        self.assertIsNone(mutate_surface(self.row(body="> please click here\nhttps://example.invalid/a"), "cue_nbsp"))

    def test_sampling_blocks_test_rows_and_duplicate_parents(self):
        rows = [{**self.row(), "id": str(i), "group_id": str(i // 2), "label": i // 8,
                 "target_type": i % 4} for i in range(16)]
        chosen = select_variants(rows, 6, [0, 1, 0, 1], 42, grouped=True, scores=np.arange(16))
        self.assertEqual(len({rows[i]["group_id"] for i in chosen}), 6)
        self.assertEqual(sum(rows[i]["label"] for i in chosen), 3)
        rows[0]["role"] = "test"
        with self.assertRaises(ValueError):
            select_variants(rows, 6, [0, 1, 0, 1], 42)

    def test_group_fitting_ignores_held_out_features_and_labels(self):
        class TinyCorpus:
            width, k = 4, 24
            rows = [{"id": "train", "role": "detector", "label": 0},
                    {"id": "held-out", "role": "test", "label": 1}]
            spans = torch.randn(2, 24, 6, generator=torch.Generator().manual_seed(21))
            descriptions = torch.randn(24, 4, generator=torch.Generator().manual_seed(22))
            available = torch.ones(2, 24, dtype=torch.bool)

            def ids(self, roles):
                return np.array([i for i, r in enumerate(self.rows) if r["role"] in roles])

        corpus = TinyCorpus()
        before = fit_behavior_groups(corpus)
        corpus.spans[1] *= 1000
        corpus.rows[1]["label"] = 0
        after = fit_behavior_groups(corpus)
        self.assertEqual(before, after)

    def test_hard_feedback_preserves_class_budget(self):
        rows = [{**self.row(), "group_id": str(i), "label": i // 4, "target_type": i % 4}
                for i in range(8)]
        ids = select_variants(rows, 4, [0, 1, 0, 1], 42, scores=list(range(8)))
        self.assertEqual(set(ids.tolist()), {2, 3, 6, 7})

    def test_normalization_recovers_multiword_cues_with_original_offsets(self):
        body = "你好：security\u00a0  team says click\there for a weekly\n report."
        original = extract("你好：security team says click here for a weekly report.")
        normalized = extract_normalized(body)
        self.assertEqual([r["type_id"] for r in original], [r["type_id"] for r in normalized])
        for node in normalized:
            for span in node["spans"]:
                self.assertEqual(span["text"], body[span["start"]:span["end"]])
        self.assertEqual(extract_normalized(""), [])


if __name__ == "__main__":
    unittest.main()
