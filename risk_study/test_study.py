"""Small offline invariance tests. Run with python -m unittest discover -s risk_study."""
import unittest

import numpy as np

from evaluate import TAU, auc, diagnostics, predict, scores, within_auc, within_pairs


class StudyTests(unittest.TestCase):
    def test_sar_and_disagreement(self):
        # All generations identical with perfect similarity and constant TokenSAR.
        t = np.full((1, 16), .4)
        data = dict(token=t, pe=t, lnpe=t, similarity=(1 - np.eye(16))[None])
        for k in (2, 4, 8, 16):
            output = scores(data, k)
            self.assertAlmostEqual(output["SAR"][0], .4 - np.log(1 + (k - 1) / TAU))
            self.assertEqual(output["D"][0], 0.)
        data["similarity"][:] = 0
        self.assertAlmostEqual(scores(data, 16)["SAR"][0], .4)
        self.assertEqual(scores(data, 16)["D"][0], 1.)

    def test_pair_weighted_auc_and_ties(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.1, .5, .5, .8])
        pairs = within_pairs(y, np.zeros(4))
        self.assertAlmostEqual(auc(y, p), .875)
        idx = np.array([0, 0, 1, 2, 2, 2, 3])
        self.assertAlmostEqual(within_auc(pairs, p, np.bincount(idx)), auc(y[idx], p[idx]))

    def test_label_isolation(self):
        rng = np.random.default_rng(123)
        x, y = rng.normal(size=(50, 2)), rng.integers(0, 2, size=50)
        folds, w = np.arange(50) % 5, np.ones(50)
        a, b = predict(x, x + 1, y, folds, w)
        y[folds == 0] = 1 - y[folds == 0]
        c, d = predict(x, x + 1, y, folds, w)
        for old, new in ((a, c), (b, d)):
            np.testing.assert_array_equal(old[folds == 0], new[folds == 0])

    def test_exact_expectations(self):
        # All draws at probability .5. Two independent scores with mean .3.
        y1, y2, a, b = np.indices((2, 2, 2, 2)).reshape(4, -1)
        out = diagnostics(np.c_[y1, y2], .1 + .4*a, .1 + .4*b)
        decomp = out["two_blocks"]
        self.assertAlmostEqual(decomp["variance"], .04)
        self.assertAlmostEqual(decomp["squared_bias"], .04)
        self.assertAlmostEqual(decomp["mean_risk_mse"], .08)
        self.assertAlmostEqual(out["risk_mse"], .08)
        self.assertAlmostEqual(out["brier"], .33)


if __name__ == "__main__":
    unittest.main()
