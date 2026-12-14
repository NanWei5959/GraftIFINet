from pathlib import Path
import sys
import unittest

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fungal_mil.mil import GatedMILClassifier, MILConfig, repeated_holdouts


class TestMIL(unittest.TestCase):
    def test_repeated_holdouts_patient_disjoint(self):
        groups = list(range(46)) + [0, 1, 2, 3]
        sup = pd.DataFrame({
            "case_id": [f"example-{i}" for i in range(len(groups))],
            "patient_group": groups, "label": [i % 2 for i in groups],
        })
        cfg = MILConfig()
        parts, audit = repeated_holdouts(sup, cfg)
        self.assertEqual(len(parts), cfg.rounds)
        for r, _, fit_mask, val_mask in parts:
            fit_pts = set(sup.loc[fit_mask, "patient_group"])
            val_pts = set(sup.loc[val_mask, "patient_group"])
            self.assertTrue(fit_pts.isdisjoint(val_pts), f"Leakage in round {r}")
        self.assertEqual(len(audit), len(sup) * cfg.rounds)

    def test_gated_mil_forward(self):
        cfg = MILConfig()
        model = GatedMILClassifier(512, True, cfg)
        x = torch.randn(4, 16, 512)
        z = torch.randn(4, 16, cfg.attention_components)
        logits, w = model(x, z)
        self.assertEqual(tuple(logits.shape), (4, 2))
        self.assertEqual(tuple(w.shape), (4, 16))
        self.assertTrue(torch.allclose(w.sum(dim=1), torch.ones(4), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
