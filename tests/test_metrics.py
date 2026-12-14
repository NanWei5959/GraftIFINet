from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fungal_mil.metrics import cluster_bootstrap, evaluate, metrics_at_threshold, oof_cutoff


class TestMetrics(unittest.TestCase):
    def test_metrics_and_cutoff(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        s = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
        cut, j = oof_cutoff(y, s)
        self.assertAlmostEqual(cut, 0.6)
        self.assertAlmostEqual(j, 1.0)
        m = metrics_at_threshold(y, s, cut)
        self.assertAlmostEqual(m["AUC"], 1.0)
        self.assertAlmostEqual(m["MCC"], 1.0)
        self.assertEqual((m["TN"], m["FP"], m["FN"], m["TP"]), (3, 0, 0, 3))

    def test_cluster_bootstrap_stratified(self):
        df = pd.DataFrame({
            "case_id": ["1", "2", "3", "4", "5"],
            "patient_group": ["P1", "P1", "P2", "P3", "P4"],
            "label": [0, 0, 0, 1, 1],
            "score": [0.1, 0.2, 0.3, 0.7, 0.9],
        })
        draws = cluster_bootstrap(df, np.random.default_rng(42), n_boot=50)
        self.assertEqual(len(draws), 50)
        res = evaluate(df, 0.5, draws)
        self.assertAlmostEqual(res["AUC"], 1.0)
        self.assertEqual(res["N_patients"], 4)


if __name__ == "__main__":
    unittest.main()
