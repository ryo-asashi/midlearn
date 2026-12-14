# tests/test_core.py

import unittest
import numpy as np
import pandas as pd

import midlearn
from midlearn import (
    MIDRegressor,
    MIDExplainer,
    MIDImportance,
    MIDBreakdown,
    MIDConditional,
    color_theme,
)


class TestMidlearnNative(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        n = 300
        x1 = rng.uniform(-2.0, 2.0, size=n)
        x2 = rng.uniform(-2.0, 2.0, size=n)
        cat = rng.choice(["A", "B", "C", "D"], size=n, p=[0.4, 0.3, 0.2, 0.1])
        cat_eff = pd.Series(cat).map({"A": 0.5, "B": -0.3, "C": 0.1, "D": -0.3}).to_numpy()
        y = 1.5 + 2.0 * x1 - 0.8 * (x2 ** 2) + 1.2 * x1 * x2 + cat_eff + rng.normal(0, 0.05, size=n)
        self.X = pd.DataFrame({"x1": x1, "x2": x2, "cat": pd.Categorical(cat)})
        self.y = y

    def test_fit_predict_and_orthogonality_mode1_mode2(self):
        for mode in (1, 2):
            for method in ("cholesky", "qr", "svd"):
                reg = MIDRegressor(
                    params_main=10,
                    params_inter=10,
                    interactions=True,
                    centering="orthogonal",
                    mode=mode,
                    method=method,
                ).fit(self.X, self.y)
                preds = reg.predict(self.X)
                r2 = 1.0 - np.sum((self.y - preds) ** 2) / np.sum((self.y - np.mean(self.y)) ** 2)
                self.assertGreater(r2, 0.97, f"Low R2={r2} for mode={mode}, method={method}")

                # Check centering: each term has ~0 weighted mean
                fm = reg.fitted_matrix
                for col in fm.columns:
                    self.assertAlmostEqual(float(fm[col].mean()), 0.0, places=5)

                # Check sample-level orthogonality between interaction and parent main effects
                inter_vals = fm["x1:x2"].to_numpy()
                m1 = fm["x1"].to_numpy()
                m2 = fm["x2"].to_numpy()
                tol = 1e-10 if mode == 2 else 1e-5
                self.assertLess(abs(float(np.dot(inter_vals, m1) / len(inter_vals))), tol)
                self.assertLess(abs(float(np.dot(inter_vals, m2) / len(inter_vals))), tol)

    def test_step_function_and_lump(self):
        reg = MIDRegressor(
            params_main=3,
            kernel_type=0,
            split="uniform",
            lump="rank",
            penalty=0.1,
        ).fit(self.X, self.y)
        enc_cat = reg._encoder("cat", order=1)
        self.assertEqual(len(enc_cat.lvs), 3)
        self.assertIn("others", enc_cat.lvs)
        preds = reg.predict(self.X)
        self.assertEqual(preds.shape, (len(self.X),))

    def test_link_space_least_squares(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(-1.5, 1.5, size=200)
        X = pd.DataFrame({"x": x})
        eta = 0.3 + 1.4 * x
        p = 1.0 / (1.0 + np.exp(-eta))
        reg = MIDRegressor(params_main=10, link="logit").fit(X, p)
        p_hat = reg.predict(X)
        self.assertTrue(np.all((p_hat > 0) & (p_hat < 1)))
        self.assertLess(np.max(np.abs(p - p_hat)), 1e-2)
        self.assertIsInstance(reg.ratio, dict)
        self.assertIn("working", reg.ratio)
        self.assertIn("response", reg.ratio)

    def test_posthoc_objects_and_explainer(self):
        class DummyRegressor:
            def predict(self, X):
                return 2.0 * X["x1"].to_numpy() - X["x2"].to_numpy()

        exp = MIDExplainer(DummyRegressor(), params_main=8).fit(self.X[["x1", "x2"]])
        self.assertGreater(exp.fidelity_score(self.X[["x1", "x2"]]), 0.99)

        imp_term = exp.importance(by="term")
        imp_var = exp.importance(by="variable")
        self.assertEqual(list(imp_term.importance.columns), ["term", "order", "importance"])
        self.assertEqual(imp_var.importance.iloc[0]["term"], "x1")

        brk = exp.breakdown(row=3)
        self.assertAlmostEqual(
            brk.intercept + float(brk.breakdown["mid"].sum()),
            brk.prediction,
            places=7,
        )

        cond = exp.conditional("x1", n_points=10)
        self.assertEqual(len(cond.values), 10)
        self.assertEqual(len(cond.conditional), len(self.X) * 10)

    def test_color_theme(self):
        t = color_theme("midr_r@s")
        self.assertEqual(t.theme_type, "sequential")
        pal = t.palette(5)
        self.assertEqual(len(pal), 5)
        self.assertTrue(all(c.startswith("#") and len(c) == 7 for c in pal))
        ramp = t.ramp([0.0, 0.5, 1.0])
        self.assertEqual(len(ramp), 3)


if __name__ == "__main__":
    unittest.main()
