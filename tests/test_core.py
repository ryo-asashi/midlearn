# tests/test_core.py

import contextlib
import io
import unittest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import midlearn
from midlearn.link import LinkFunction as SubLinkFunction, get_link
from midlearn.encoding import make_encoder as sub_make_encoder
from midlearn import (
    MIDRegressor,
    MIDExplainer,
    MIDImportance,
    MIDBreakdown,
    MIDConditional,
    MIDSensitivity,
    MIDList,
    NumericEncoder,
    FactorEncoder,
    make_encoder,
    LinkFunction,
    colortheme,
    persp,
    set_option,
    get_option,
    config_context,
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

                fm = pd.DataFrame(reg.predict_terms(self.X), columns=reg.terms_)
                for col in fm.columns:
                    self.assertAlmostEqual(float(fm[col].mean()), 0.0, places=5)

                inter_vals = fm["x1:x2"].to_numpy()
                m1 = fm["x1"].to_numpy()
                m2 = fm["x2"].to_numpy()
                tol = 1e-10 if mode == 2 else 1e-5
                self.assertLess(abs(float(np.dot(inter_vals, m1) / len(inter_vals))), tol)
                self.assertLess(abs(float(np.dot(inter_vals, m2) / len(inter_vals))), tol)

    def test_step_function_and_lump(self):
        reg = MIDRegressor(
            params_main=3,
            basis="constant",
            split="uniform",
            lump="rank",
            penalty=0.1,
        ).fit(self.X, self.y)
        enc_cat = reg._encoder("cat", order=1)
        self.assertEqual(len(enc_cat.lvs), 3)
        self.assertIn("others", enc_cat.lvs)
        self.assertEqual(reg.predict(self.X).shape, (len(self.X),))
        me_x1 = reg.main_effects("x1")
        self.assertEqual(list(me_x1.columns), ["x1", "x1_levels", ".effect"])
        self.assertIsInstance(me_x1["x1"].dtype, pd.IntervalDtype)
        self.assertTrue(np.allclose(reg._effect("x1", me_x1), me_x1[".effect"].to_numpy()))
        ax_step = reg.plot("x1")
        self.assertIsNotNone(ax_step)
        plt.close("all")

    def test_link_space_and_log1p_and_custom_link(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(-1.5, 1.5, size=200)
        X = pd.DataFrame({"x": x})
        p = 1.0 / (1.0 + np.exp(-(0.3 + 1.4 * x)))
        reg = MIDRegressor(params_main=10, link="logit").fit(X, p)
        p_hat = reg.predict(X)
        self.assertLess(np.max(np.abs(p - p_hat)), 1e-2)
        self.assertIsInstance(reg.ratio, dict)

        y_exp = np.expm1(0.2 + 0.8 * np.abs(x))
        reg_1p = MIDRegressor(params_main=15, link="log1p").fit(X, y_exp)
        self.assertTrue(np.allclose(y_exp, reg_1p.predict(X), atol=0.1))

        self.assertIs(SubLinkFunction, LinkFunction)
        self.assertIs(sub_make_encoder, midlearn.make_encoder)
        self.assertEqual(get_link('logit').name, 'logit')
        custom = LinkFunction(
            name="double",
            forward=lambda a: 2.0 * np.asarray(a, dtype=float),
            inverse=lambda eta: 0.5 * np.asarray(eta, dtype=float),
        )
        reg_c = MIDRegressor(params_main=15, link=custom).fit(X, y_exp)
        self.assertTrue(np.allclose(y_exp, reg_c.predict(X), atol=0.1))

    def test_multioutput_solver(self):
        from midlearn._core import make_encoder, build_design_blocks, solve_system
        encs = {c: make_encoder(self.X[c], c, k=8) for c in ["x1", "x2"]}
        w = np.ones(len(self.X))
        blocks = build_design_blocks(["x1", "x2"], self.X, w, encs, {})
        Y2 = np.column_stack([self.y, -2.0 * self.y + 1.0])
        for mode in (1, 2):
            for method in ("cholesky", "qr", "svd"):
                res = solve_system(blocks, Y2, w, mode=mode, method=method)
                self.assertEqual(res.intercept.shape, (2,))
                self.assertEqual(res.coefs["x1"].shape, (encs["x1"].n_params, 2))

    def test_sensitivity_hofd_and_midlist_and_callable_explainer(self):
        fn = lambda df: 2.0 * df["x1"].to_numpy() - 0.5 * df["x2"].to_numpy() + 0.8 * df["x1"].to_numpy() * df["x2"].to_numpy()
        exp1 = MIDExplainer(fn, params_main=8, params_inter=8, interactions=True).fit(self.X[["x1", "x2"]])
        exp2 = MIDRegressor(params_main=8, penalty=1.0).fit(self.X[["x1", "x2"]].to_numpy(), self.y)
        self.assertIn("x1", exp1.summary())
        self.assertIn(".effect", exp1.main_effects("x1").columns)
        self.assertIn(".effect", exp1.interaction_effects("x1:x2").columns)
        self.assertEqual(exp2.feature_names_in_, ["x0", "x1"])

        sen = exp1.sensitivity(by="term")
        df_s = sen.sensitivity
        self.assertTrue(np.allclose(df_s["structural"] + df_s["correlative"], df_s["total"]))
        self.assertAlmostEqual(float(df_s["total"].sum()), 1.0, places=6)

        # MIDList & multi-row breakdown
        ml = MIDList({"exp1": exp1, "exp1_sub": exp1.subset(["x1", "x2"])})
        self.assertEqual(len(ml), 2)
        imps = ml.importance()
        self.assertIsInstance(imps, MIDList)
        brks = exp1.breakdown(rows=[0, 1, 2])
        self.assertIsInstance(brks, MIDList)
        self.assertEqual(len(brks), 3)

        # Matplotlib .plot() + 3D surface persp()
        ax1 = exp1.plot("x1")
        ax2 = exp1.plot("x1:x2", style="effect")
        ax3 = exp1.persp()
        self.assertFalse(hasattr(exp1, "effect"))
        ax_sub_cond = exp1.subset(["x1"]).conditional("x1", data=self.X[["x1", "x2"]]).plot()
        self.assertIsNotNone(ax_sub_cond)
        ax_ml_all = ml.plot()
        self.assertIsInstance(ax_ml_all, np.ndarray)
        ax4 = sen.plot()
        ax5 = ml.plot(terms="x1")
        ax6 = imps.plot()
        ax7 = brks.plot()
        for a in (ax1, ax2, ax3, ax4, ax5, ax6, ax7):
            self.assertIsNotNone(a)
        plt.close("all")

    def test_multi_term_plot_encoders_verbose_and_heatmap_sort(self):
        # 1. Custom encoders + verbose=1
        enc_x1 = make_encoder(self.X["x1"], "x1", k=5, split="uniform")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            reg = MIDRegressor(
                params_main=8,
                params_inter=6,
                interactions=True,
                encoders={"x1": enc_x1},
                verbose=1,
            ).fit(self.X, self.y)
        out = buf.getvalue()
        self.assertIn("[MIDRegressor]", out)
        enc_fitted = reg._encoder("x1", order=1)
        self.assertEqual(enc_fitted.n_params, enc_x1.n_params)
        self.assertEqual(enc_fitted.bounds, (float(enc_x1.knots[0]), float(enc_x1.knots[-1])))
        self.assertNotIn("x1_min", enc_fitted.frame.columns)
        self.assertNotIn("x1_max", enc_fitted.frame.columns)

        # 2. Default terms=None plots all main effects in multi-panel grid with shared limits
        axes_all = reg.plot()
        self.assertIsInstance(axes_all, np.ndarray)
        self.assertEqual(len(axes_all), 3)
        self.assertEqual(axes_all[0].get_ylabel(), "effect")
        self.assertEqual(axes_all[0].get_title(), "")
        self.assertEqual(axes_all[0].get_ylim(), axes_all[1].get_ylim())
        self.assertEqual(axes_all[0].get_ylim(), axes_all[2].get_ylim())

        # Independent limits when limits=None
        axes_indep = reg.plot(limits=None)
        self.assertNotEqual(axes_indep[0].get_ylim(), axes_indep[2].get_ylim())

        # 3D persp has no z-axis label
        ax_3d = persp(reg, "x1:x2")
        self.assertEqual(ax_3d.get_zlabel(), "")
        self.assertEqual(ax_3d.get_title(), "")

        # 3. Explicit terms list
        axes_sub = reg.plot(terms=["x1", "x2"])
        self.assertIsInstance(axes_sub, np.ndarray)
        self.assertEqual(len(axes_sub), 2)

        # 4. Heatmap importance axes sorted by descending total importance
        imp = reg.importance()
        self.assertEqual(imp.measure, "mae")
        ax_hm = imp.plot(style="heatmap")
        xtick_labels = [t.get_text() for t in ax_hm.get_xticklabels()]
        # Main-effect order in imp.importance (excluding interactions)
        main_imp = (
            imp.importance[imp.importance["order"] == 1]
            .sort_values("importance", ascending=False)["term"]
            .tolist()
        )
        self.assertEqual(xtick_labels, main_imp)
        plt.close("all")

    def test_colortheme_020_and_options(self):
        t1 = colortheme("azurerose_r@s?alpha=0.5")
        self.assertEqual(t1.theme_type, "sequential")
        pal = t1.palette(5)
        self.assertEqual(len(pal), 5)
        self.assertTrue(all(len(c) == 9 for c in pal))  # #RRGGBBAA
        self.assertIsNotNone(t1.to_cmap())

        t2 = colortheme("ukiyoe?palette.highlight=1,3")
        self.assertEqual(t2.palette(4)[0].upper(), "#1D3557")
        self.assertEqual(t2.palette(4)[1].upper(), "#7F7F7F")
        self.assertEqual(t2.palette(4)[2].upper(), "#C85A32")

        t_cmap_c = colortheme(plt.cm.viridis)
        self.assertEqual(t_cmap_c.theme_type, "sequential")
        self.assertEqual(len(t_cmap_c.palette(5)), 5)
        t_cmap_d = colortheme(plt.cm.tab10)
        self.assertEqual(t_cmap_d.theme_type, "qualitative")
        self.assertEqual(len(t_cmap_d.palette(4)), 4)

        t3 = colortheme("neon")
        self.assertEqual(t3.theme_type, "sequential")

        all_opts = get_option()
        self.assertEqual(set(all_opts.keys()), {"theme_sequential", "theme_diverging", "theme_qualitative"})
        with self.assertRaises(KeyError):
            get_option("centering")
        self.assertEqual(get_option("nonexistent", "fallback"), "fallback")
        with config_context(theme_sequential="kasane"):
            self.assertEqual(get_option("theme_sequential"), "kasane")
        self.assertEqual(get_option("theme_sequential"), "neon")


    def test_theoretical_iwasawa_otsuka_and_weight_invariance(self):
        from scipy.stats import norm
        # Iwasawa & Otsuka (2023) Ch. 5: 1st-order UR = 1/6, 2nd-order UR = 0
        z_grid = np.linspace(-6.0, 6.0, 40)
        x1 = np.repeat(z_grid, 40)
        z = np.tile(z_grid, 40)
        x2 = x1 ** 2 - z ** 2
        w = norm.pdf(x1) * norm.pdf(z)
        y = x1 * x2
        df_io = pd.DataFrame({"x1": x1, "x2": x2})

        m1 = MIDRegressor(params_main=40, interactions=False, mode=1).fit(df_io, y, sample_weight=w)
        m2 = MIDRegressor(params_main=40, params_inter=15, interactions=True, mode=1).fit(df_io, y, sample_weight=w)
        m3 = MIDRegressor(params_main=40, params_inter=15, interactions=True, mode=2, method="svd").fit(df_io, y, sample_weight=w)
        self.assertAlmostEqual(m1.ratio_, 1.0 / 6.0, places=3)
        self.assertLess(m2.ratio_, 1e-6)
        self.assertLess(m3.ratio_, 1e-8)

        # Weighted importance should match weighted MAE
        imp_io = m2.importance().importance.set_index("term")["importance"]
        self.assertGreater(imp_io["x1"], 0.5)
        self.assertLess(imp_io["x2"], 1e-6)

        # Reversed interaction x2:x1 and x1*x2 shortcut
        ax_rev = m2.plot("x2:x1")
        self.assertEqual(ax_rev.get_xlabel(), "x2")
        self.assertEqual(ax_rev.get_ylabel(), "x1")
        ie_rev = m2.interaction_effects("x2:x1")
        self.assertEqual(list(ie_rev.columns[:2]), ["x2", "x2_levels"])
        self.assertEqual(m2.subset("x1*x2").terms_, ["x1", "x2", "x1:x2"])
        self.assertEqual(m2.subset("x1 + x1:x2").terms_, ["x1", "x1:x2"])
        self.assertEqual(set(m2.coef("x1+x2").keys()), {"x1", "x2"})
        ax_star = m2.plot("x1*x2")
        ax_plus = m2.plot("x1+x2")
        ax_persp_star = m2.persp(terms=["x1*x2"])
        self.assertEqual(ax_star.get_xlabel(), "x1")
        self.assertEqual(ax_plus.get_xlabel(), "x1")
        self.assertEqual(ax_persp_star.get_xlabel(), "x1")

        # Waterfall starts at intercept from top bar and ends at prediction at bottom bar
        brk = m2.breakdown(row=0)
        ax_wf = brk.plot()
        top_patch = ax_wf.patches[-1]  # y_pos = len - 1 (top bar)
        bot_patch = ax_wf.patches[0]   # y_pos = 0 (bottom bar)
        self.assertAlmostEqual(top_patch.get_x(), brk.intercept, places=6)
        self.assertAlmostEqual(bot_patch.get_x() + bot_patch.get_width(), brk.prediction, places=6)

        # MIDConditional subsamples large datasets by default & has _repr_html_
        cond_io = m2.conditional("x1")
        self.assertEqual(len(cond_io.observed), 500)
        self.assertIn("<table", cond_io._repr_html_())
        plt.close("all")

        # Weight scale invariance (with and without penalty)
        for pen in (0.0, 10.0):
            r_1 = MIDRegressor(penalty=pen, mode=1).fit(self.X[["x1", "x2"]], self.y)
            r_big = MIDRegressor(penalty=pen, mode=1).fit(
                self.X[["x1", "x2"]], self.y, sample_weight=np.full(len(self.y), 1e6)
            )
            r_sml = MIDRegressor(penalty=pen, mode=1).fit(
                self.X[["x1", "x2"]], self.y, sample_weight=np.full(len(self.y), 1e-6)
            )
            self.assertAlmostEqual(r_1.ratio_, r_big.ratio_, places=7)
            self.assertAlmostEqual(r_1.ratio_, r_sml.ratio_, places=7)


    def test_laplacian_smoothing_intercept_colorscale_and_terms_getters(self):
        # 1. 1D Laplacian smoothing on unobserved middle knot
        x_obs = np.array([-2.0, -2.0, -1.0, -1.0, 1.0, 1.0, 2.0, 2.0])
        y_obs = 2.0 * x_obs + 5.0
        X_gap = pd.DataFrame({"x": x_obs})
        enc_gap = make_encoder(pd.Series([-2.0, -1.0, 0.0, 1.0, 2.0]), "x", k=5)
        reg_gap = MIDRegressor(encoders={"x": enc_gap}, penalty=0.0).fit(X_gap, y_obs)
        # Middle knot at x=0 was unobserved -> should be linearly interpolated (~0.0), not dropped
        eff_0 = float(reg_gap._effect("x", pd.DataFrame({"x": [0.0]}))[0])
        self.assertAlmostEqual(eff_0, 0.0, places=5)

        # Shift linear function to avoid 0 coincidence: f(x) = 2*x, with asymmetric support [-2,-1, 1, 3] -> at 0, interp of (-2, 2) = 0; test [-2, 0, 2, 4] missing 2
        x_obs2 = np.array([0.0, 0.0, 1.0, 1.0, 3.0, 3.0, 4.0, 4.0])
        y_obs2 = (x_obs2 - 2.0) ** 2  # at x=1 -> 1, at x=3 -> 1, at x=0,4 -> 4; mean is 2.5, so centered f(1)=-1.5, f(3)=-1.5
        enc_gap2 = make_encoder(pd.Series([0.0, 1.0, 2.0, 3.0, 4.0]), "x", k=5)
        reg_gap2 = MIDRegressor(encoders={"x": enc_gap2}, penalty=0.0).fit(pd.DataFrame({"x": x_obs2}), y_obs2)
        eff_2 = float(reg_gap2._effect("x", pd.DataFrame({"x": [2.0]}))[0])
        self.assertAlmostEqual(eff_2, -1.5, places=5)

        # 2. Interaction plot color norm symmetry when intercept=True vs False
        fn = lambda df: 10.0 + 2.0 * df["x1"].to_numpy() - 0.5 * df["x2"].to_numpy() + 0.8 * df["x1"].to_numpy() * df["x2"].to_numpy()
        exp = MIDExplainer(fn, params_main=8, params_inter=8, interactions=True).fit(self.X[["x1", "x2"]])
        ax_f = exp.plot(terms=["x1:x2"], main_effects=True, intercept=False)
        ax_t = exp.plot(terms=["x1:x2"], main_effects=True, intercept=True)
        norm_f = ax_f.collections[0].norm
        norm_t = ax_t.collections[0].norm
        self.assertAlmostEqual(norm_f.vcenter, 0.0, places=6)
        self.assertAlmostEqual(norm_t.vcenter, float(exp.intercept_), places=6)
        self.assertAlmostEqual(norm_f.vmax - norm_f.vcenter, norm_t.vmax - norm_t.vcenter, places=6)
        plt.close("all")

        # 3. main_effects(), interaction_effects(), coef() with terms=None / list / str
        me_all = exp.main_effects()
        self.assertIsInstance(me_all, dict)
        self.assertEqual(set(me_all.keys()), {"x1", "x2"})
        ie_all = exp.interaction_effects()
        self.assertIsInstance(ie_all, dict)
        self.assertEqual(set(ie_all.keys()), {"x1:x2"})
        c_sub = exp.coef(["x1", "x1:x2"])
        self.assertIsInstance(c_sub, dict)
        self.assertEqual(set(c_sub.keys()), {"x1", "x1:x2"})


    def test_colortheme_steps_diverging_boxplot_and_waterfall_connectors(self):
        from matplotlib.colors import Normalize, TwoSlopeNorm, to_hex

        # 1. Qualitative ukiyoe to_cmap() preserves exact 6 colors (no 8-color interpolation)
        t_uk = colortheme("ukiyoe")
        cm_uk = t_uk.to_cmap()
        self.assertEqual(cm_uk.N, 6)
        self.assertEqual([to_hex(c).upper() for c in cm_uk.colors], [c.upper() for c in t_uk.palette(6)])

        # 2. ukiyoe@seq & steps respect ramp.steps in both ramp() and to_cmap()
        t_uk_s = colortheme("ukiyoe@seq")
        self.assertEqual(t_uk_s.theme_type, "sequential")
        self.assertEqual(t_uk_s.to_cmap().N, 6)
        self.assertEqual(colortheme("steps").to_cmap().N, 11)
        self.assertEqual(colortheme("azurerose?ramp.steps=5").to_cmap().N, 5)

        # 3. Asymmetric diverging norm preserves vmin/vmax around vcenter; sequential uses Normalize
        fn_asym = lambda df: 3.0 * df["x1"].to_numpy() + 0.5 * (df["x2"].to_numpy() ** 2) + 0.2 * df["x1"].to_numpy() * df["x2"].to_numpy()
        df_asym = pd.DataFrame({
            "x1": np.linspace(-0.5, 2.5, 100),
            "x2": np.linspace(-1.0, 2.0, 100),
        })
        exp_asym = MIDExplainer(fn_asym, params_main=6, params_inter=6, interactions=True, method="svd").fit(df_asym)
        ax_div = exp_asym.plot("x1:x2", main_effects=True, theme="azurerose")
        norm_div = ax_div.collections[0].norm
        self.assertIsInstance(norm_div, TwoSlopeNorm)
        self.assertNotAlmostEqual(norm_div.vcenter - norm_div.vmin, norm_div.vmax - norm_div.vcenter, places=2)
        ax_seq = exp_asym.plot("x1:x2", main_effects=True, theme="ukiyoe@seq")
        norm_seq = ax_seq.collections[0].norm
        self.assertIsInstance(norm_seq, Normalize)
        self.assertNotIsInstance(norm_seq, TwoSlopeNorm)

        # 4. imp.plot(style="boxplot", theme=...) applies theme colors to boxes
        imp = exp_asym.importance()
        ax_bp = imp.plot(style="boxplot", theme="ukiyoe")
        self.assertEqual(len(ax_bp.patches), len(imp.importance))
        ord_pal = colortheme("ukiyoe").palette(2)
        ord_map = dict(zip(imp.importance["term"], imp.importance["order"]))
        sel_terms = imp.importance["term"].tolist()[::-1]
        expected_cols = [ord_pal[0 if ord_map[t] == 1 else 1].upper() for t in sel_terms]
        actual_cols = [to_hex(p.get_facecolor()).upper() for p in ax_bp.patches]
        self.assertEqual(actual_cols, expected_cols)

        # imp.plot(theme='azurerose') & boxplot(theme='azurerose') use importance norm (not middle white for middle bar)
        ax_bar_div = imp.plot(theme="azurerose")
        for patch in ax_bar_div.patches:
            self.assertNotEqual(to_hex(patch.get_facecolor()).upper(), "#F7F7F7")
        ax_bp_div = imp.plot(style="boxplot", theme="azurerose")
        for patch in ax_bp_div.patches:
            self.assertNotEqual(to_hex(patch.get_facecolor()).upper(), "#F7F7F7")

        # sensitivity(style='heatmap') and breakdown(rows=0) vs breakdown(rows=[0])
        ax_sen_hm = exp_asym.sensitivity().plot(style="heatmap", theme="azurerose")
        self.assertIsNotNone(ax_sen_hm.images[0])
        self.assertIsInstance(exp_asym.breakdown(rows=0), MIDBreakdown)
        self.assertIsInstance(exp_asym.breakdown(rows=[0]), MIDList)

        # 5. breakdown.plot() keeps only intercept axvline and draws connector vlines between bars
        brk = exp_asym.breakdown(row=0)
        ax_wf = brk.plot()
        # Only 1 full-height vertical line (intercept) in ax.lines
        self.assertEqual(len(ax_wf.lines), 1)
        self.assertAlmostEqual(float(ax_wf.lines[0].get_xdata()[0]), brk.intercept, places=6)
        # Connector vlines stored in collections (1 LineCollection with n_bars - 1 segments)
        self.assertGreaterEqual(len(ax_wf.collections), 1)
        self.assertEqual(len(ax_wf.collections[0].get_segments()), len(brk.breakdown) - 1)
        plt.close("all")

        # 6. heatmap with diverging theme keeps positive values >= 0.5 (middle=0)
        ax_hm_div = imp.plot(style="heatmap", theme="azurerose")
        hm_img = ax_hm_div.images[0]
        self.assertIsInstance(hm_img.norm, TwoSlopeNorm)
        self.assertEqual(hm_img.norm.vcenter, 0.0)
        self.assertGreaterEqual(float(np.min(hm_img.norm(hm_img.get_array()))), 0.5 - 1e-6)

        # 7. breakdown legend, solid default connectors, and customizable connectors
        ax_wf_ai = brk.plot(theme="ai")
        self.assertIsNotNone(ax_wf_ai.get_legend())
        cs_chk = np.cumsum(np.r_[brk.intercept, brk.breakdown["effect"].to_numpy()])
        xlim_lo, xlim_hi = ax_wf_ai.get_xlim()
        self.assertLess(xlim_lo, float(np.min(cs_chk)))
        self.assertGreater(xlim_hi, float(np.max(cs_chk)))
        segs = ax_wf_ai.collections[0].get_segments()
        self.assertAlmostEqual(float(segs[0][0, 1]), -0.325, places=6)
        self.assertAlmostEqual(float(segs[0][1, 1]), 1.325, places=6)
        ls_arr = ax_wf_ai.collections[0].get_linestyle()
        self.assertEqual(len(ls_arr), 1)
        ax_wf_custom = brk.plot(theme="ai", connectors={"linestyle": "--", "color": "#000000"})
        self.assertIsNotNone(ax_wf_custom.collections[0].get_linestyle()[0][1])
        ax_wf_noconn = brk.plot(theme="ai", connectors=False)
        self.assertEqual(len(ax_wf_noconn.collections), 0)

        # 8. Shared _prepare_conditional_data supports style='centered' for both backends
        from midlearn.plotting import _prepare_conditional_data
        cond = exp_asym.conditional("x1")
        obs_c, con_c, pd_c = _prepare_conditional_data(cond, style="centered", reference=0)
        ref_val = cond.values[0]
        self.assertTrue(np.allclose(con_c.loc[con_c["x1"] == ref_val, "yhat"].to_numpy(), 0.0))
        self.assertAlmostEqual(float(pd_c.loc[pd_c["x1"] == ref_val, "yhat"].iloc[0]), 0.0, places=6)
        plt.close("all")

        # 9. Legend position / visibility control
        ax_leg_none = brk.plot(legend="none")
        self.assertIsNone(ax_leg_none.get_legend())
        ax_leg_false = brk.plot(legend=False)
        self.assertIsNone(ax_leg_false.get_legend())
        ax_leg_tl = exp_asym.sensitivity().plot(legend="topleft")
        self.assertIsNotNone(ax_leg_tl.get_legend())
        self.assertEqual(ax_leg_tl.get_legend()._loc, 2)  # upper left
        ax_leg_bot = exp_asym.conditional("x1").plot(legend="bottom")
        self.assertIsNotNone(ax_leg_bot.get_legend())
        plt.close("all")

        # 10. Sensitivity correlation matrix & style='correlation'
        sen_asym = exp_asym.sensitivity()
        self.assertTrue(np.allclose(np.diag(sen_asym.correlation.to_numpy()), 1.0))
        ax_corr = sen_asym.plot(style="correlation")
        corr_img = ax_corr.images[0]
        self.assertIsInstance(corr_img.norm, TwoSlopeNorm)
        self.assertEqual((corr_img.norm.vmin, corr_img.norm.vcenter, corr_img.norm.vmax), (-1.0, 0.0, 1.0))
        plt.close("all")

    def test_multioutput_as_midlist_and_auto_dispatch(self):
        Y2 = np.column_stack([self.y, -1.5 * self.y + 0.5])
        reg = MIDRegressor(params_main=8, interactions=False).fit(self.X, Y2)
        self.assertEqual(reg.n_outputs_, 2)

        # as_midlist() returns MIDList of _MIDTargetView
        ml = reg.as_midlist(labels=["y1", "y2"])
        self.assertIsInstance(ml, MIDList)
        self.assertEqual(ml.keys(), ["y1", "y2"])
        self.assertEqual(ml[0].n_outputs_, 1)
        self.assertAlmostEqual(ml[0].intercept_, float(reg.intercept_[0]))
        self.assertAlmostEqual(ml[1].intercept_, float(reg.intercept_[1]))
        self.assertTrue(np.allclose(ml[0].predict(self.X), reg.predict(self.X)[:, 0]))
        self.assertTrue(np.allclose(ml[1].predict(self.X), reg.predict(self.X)[:, 1]))
        self.assertIn("target=0", ml[0].summary())

        # Auto-dispatch when target is None
        imps = reg.importance()
        self.assertIsInstance(imps, MIDList)
        self.assertEqual(len(imps), 2)
        self.assertIsInstance(imps[0], MIDImportance)

        brks = reg.breakdown(rows=0)
        self.assertIsInstance(brks, MIDList)
        self.assertEqual(len(brks), 2)
        self.assertIsInstance(brks[0], MIDBreakdown)

        cons = reg.conditional("x1", max_obs=30)
        self.assertIsInstance(cons, MIDList)
        self.assertEqual(len(cons), 2)
        self.assertIsInstance(cons[0], MIDConditional)

        sens = reg.sensitivity()
        self.assertIsInstance(sens, MIDList)
        self.assertEqual(len(sens), 2)
        self.assertIsInstance(sens[0], MIDSensitivity)

        # Explicit target returns single-target object
        imp1 = reg.importance(target=1)
        self.assertIsInstance(imp1, MIDImportance)
        brk1 = reg.breakdown(rows=0, target=1)
        self.assertIsInstance(brk1, MIDBreakdown)
        brk1_compat = MIDBreakdown(reg, rows=2, target=1)
        self.assertIsInstance(brk1_compat, MIDBreakdown)
        brk1_row_kw = MIDBreakdown(reg, row=2, target=1)
        self.assertTrue(np.allclose(brk1_compat.breakdown["effect"], brk1_row_kw.breakdown["effect"]))

        # Plotting auto-dispatched MIDLists & model MIDList
        ax_m = reg.plot()
        ax_i = imps.plot()
        ax_b = brks.plot()
        ax_c = cons.plot()
        ax_s = sens.plot()
        for a in (ax_m, ax_i, ax_b, ax_c, ax_s):
            self.assertIsNotNone(a)
        plt.close("all")

    def test_explainer_predict_fn_and_docstrings(self):
        # 1-arg predict_fn returning 2D multi-output
        class DummyModel:
            pass

        fn_1arg = lambda df: np.column_stack([df["x1"].to_numpy(), 2.0 * df["x2"].to_numpy()])
        exp = MIDExplainer(DummyModel(), predict_fn=fn_1arg, params_main=6).fit(self.X[["x1", "x2"]])
        self.assertEqual(exp.n_outputs_, 2)
        self.assertIsInstance(exp.importance(), MIDList)

        # 2-arg predict_fn
        fn_2arg = lambda est, df: df["x1"].to_numpy() + df["x2"].to_numpy()
        exp1 = MIDExplainer(DummyModel(), predict_fn=fn_2arg, params_main=6).fit(self.X[["x1", "x2"]])
        self.assertEqual(exp1.n_outputs_, 1)
        self.assertGreater(exp1.fidelity_score(self.X[["x1", "x2"]]), 0.95)

        # Verify docstrings exist on all public API items
        from midlearn import MIDShapley, plot_shapley, plot_effect, plot_importance, plot_breakdown, plot_conditional, plot_sensitivity, plot_midlist, reset_options
        for obj in (
            MIDRegressor, MIDExplainer, MIDImportance, MIDBreakdown, MIDConditional,
            MIDSensitivity, MIDList, MIDShapley, plot_effect, persp, plot_importance,
            plot_breakdown, plot_conditional, plot_sensitivity, plot_midlist, plot_shapley,
            LinkFunction, NumericEncoder, FactorEncoder, make_encoder,
            get_option, set_option, reset_options, config_context,
        ):
            self.assertTrue(bool(obj.__doc__ and len(obj.__doc__.strip()) > 20), f"Missing docstring on {obj}")


    def test_survival_time_dependent_and_continuous_colorbar(self):
        rng = np.random.default_rng(42)
        n = 300
        x1 = rng.uniform(-2.0, 2.0, size=n)
        x2 = rng.uniform(-2.0, 2.0, size=n)
        X = pd.DataFrame({"x1": x1, "x2": x2})
        times = list(range(10))
        S = np.column_stack([
            np.exp(-0.08 * t * np.exp((0.3 + 0.12 * t) * x1 - 0.4 * (x2 ** 2)))
            for t in times
        ])
        reg = MIDRegressor(params_main=8, params_inter=5, interactions=True).fit(X, S)
        ml = reg.as_midlist(labels=times)
        from midlearn.api import BaseEstimator, check_is_fitted
        self.assertIsInstance(ml[0], BaseEstimator)
        self.assertTrue(hasattr(ml[0], "fit"))
        self.assertIn("is_fitted_", vars(ml[0]))
        self.assertTrue(ml[0].__sklearn_is_fitted__())
        check_is_fitted(ml[0])

        imps = reg.importance()
        self.assertIsInstance(imps, MIDList)
        self.assertEqual(len(imps), 10)

        ax1 = reg.plot(colorbar=True)
        self.assertEqual(len(ax1), 2)
        self.assertEqual(len(ax1[0].figure.axes), 4)  # 2 panels + 2 colorbars

        ax2 = ml.plot()  # numeric labels >= 4 -> auto continuous colorbar
        self.assertEqual(len(ax2[0].figure.axes), 4)

        ax3 = ml.conditional("x1", max_obs=30).plot()
        self.assertEqual(len(ax3.figure.axes), 2)  # 1 panel + 1 colorbar

        # style='series' + intercept=True: x-axis=models (0..9), color=feature values
        ax_int = ml.plot(style="series", intercept=True)
        self.assertEqual(ax_int[0].get_xlabel(), "model")
        # Each line traces one feature grid point across all 10 time points
        first_line_x = ax_int[0].get_lines()[0].get_xdata()
        first_line_y = ax_int[0].get_lines()[0].get_ydata()
        self.assertEqual(len(first_line_x), 10)
        self.assertTrue(np.allclose(first_line_x, np.arange(10, dtype=float)))
        self.assertAlmostEqual(float(first_line_y[0]), float(reg.intercept_[0]), places=2)

        # DataFrame y automatically preserves column names as target_names_ in as_midlist()
        S_df = pd.DataFrame(S, columns=times)
        reg_df = MIDRegressor(params_main=8, interactions=False).fit(X, S_df)
        self.assertEqual(reg_df.target_names_, [str(t) for t in times])
        self.assertEqual(reg_df.as_midlist().keys(), [str(t) for t in times])
        ax_df_auto = reg_df.plot(style="series", intercept=True)
        self.assertEqual(len(ax_df_auto[0].figure.axes), 4)  # 2 panels + 2 feature colorbars

        # style='series' on MIDConditional: x-axis=models, color=feature values
        ax_cond_ser = ml.conditional("x1", max_obs=30).plot(style="series")
        self.assertEqual(ax_cond_ser.get_xlabel(), "model")
        self.assertEqual(len(ax_cond_ser.get_lines()[0].get_xdata()), 10)

        # style='series' on MIDImportance and MIDBreakdown -> trajectory lines
        ax_imp_ser = imps.plot(style="series")
        self.assertEqual(len(ax_imp_ser.get_lines()), 3)
        ax_brk_ser = reg.breakdown(rows=0).plot(style="series")
        self.assertGreaterEqual(len(ax_brk_ser.get_lines()), 3)

        # Continuous colorbar depends on numeric labels even when style='basic'
        ax_basic_num = ml.plot(style="basic")
        self.assertEqual(len(ax_basic_num[0].figure.axes), 4)  # 2 panels + 2 colorbars
        # colorbar=False forces discrete legend even with numeric labels
        ax_basic_disc = ml.plot(style="basic", colorbar=False)
        self.assertIsNotNone(ax_basic_disc[0].get_legend())

        # Categorical feature in MIDList (style='basic' -> grouped bars, style='series' -> lines per level)
        Y2_cat = np.column_stack([self.y, 0.5 * self.y + 1.0])
        reg_cat = MIDRegressor(params_main=6, interactions=False).fit(self.X, Y2_cat)
        ml_cat = reg_cat.as_midlist(labels=[0.0, 1.0])
        ax_cat_basic = ml_cat.plot(terms="cat", style="basic")
        self.assertGreater(len(ax_cat_basic.patches), 0)
        ax_cat_series = ml_cat.plot(terms="cat", style="series")
        self.assertEqual(len(ax_cat_series.get_lines()), len(reg_cat._encoder("cat", 1).lvs) + 1)
        self.assertIsNotNone(ax_cat_series.get_legend())
        plt.close("all")


    def test_surv_mid_explainer(self):
        from midlearn import SurvMIDExplainer

        # 1. scikit-survival style: unique_times_ + predict_survival_function -> list of callables
        class DummySksurv:
            unique_times_ = np.linspace(0.5, 10.0, 50)

            def predict_survival_function(self, X_in):
                x1v = X_in["x1"].to_numpy()
                x2v = X_in["x2"].to_numpy()
                return [
                    (lambda t, a=a, b=b: np.exp(-0.08 * np.asarray(t) * np.exp(0.3 * a - 0.3 * (b ** 2))))
                    for a, b in zip(x1v, x2v)
                ]

        X_sub = self.X[["x1", "x2"]].iloc[:120].copy()
        surv_exp = SurvMIDExplainer(DummySksurv(), n_times=8, params_main=6).fit(X_sub)
        self.assertEqual(surv_exp.n_outputs_, 8)
        self.assertEqual(len(surv_exp.times_), 8)
        self.assertGreater(surv_exp.fidelity_score(X_sub), 0.9)
        ax_s = surv_exp.plot(style="series", intercept=True)
        self.assertEqual(len(ax_s), 2)
        plt.close("all")

        # 2. lifelines style: predict_survival_function -> DataFrame(index=times, columns=obs)
        class DummyLifelines:
            def predict_survival_function(self, X_in):
                t_idx = np.linspace(0.0, 5.0, 11)
                x1v = X_in["x1"].to_numpy()
                mat = np.column_stack([np.exp(-0.1 * t_idx * np.exp(0.4 * a)) for a in x1v])
                return pd.DataFrame(mat, index=t_idx)

        ll_exp = SurvMIDExplainer(DummyLifelines(), times=[0, 1, 2, 3, 4], params_main=6).fit(X_sub)
        self.assertEqual(ll_exp.target_names_, ["0", "1", "2", "3", "4"])
        self.assertIsInstance(ll_exp.importance(), MIDList)

        # 3. 3-arg predict_fn(est, X, times)
        fn3 = lambda est, X_in, t_grid: np.column_stack([
            np.exp(-0.05 * t * np.exp(0.3 * X_in["x1"].to_numpy())) for t in t_grid
        ])
        fn_exp = SurvMIDExplainer(object(), times=[1, 2, 3], predict_fn=fn3, params_main=6).fit(X_sub)
        self.assertEqual(fn_exp.target_names_, ["1", "2", "3"])



    def test_lightweight_and_cmap_registration(self):
        import matplotlib as mpl
        from midlearn import register_colormaps

        # 1. fitted_matrix_ / fitted_values_ / residuals_ are not stored
        reg = MIDRegressor(params_main=6, interactions=False).fit(self.X, self.y)
        for attr in ("fitted_matrix_", "fitted_values_", "residuals_", "fitted_matrix", "fitted_values", "residuals"):
            self.assertFalse(hasattr(reg, attr), f"Unexpected attribute {attr}")
        self.assertIsNotNone(reg._train_X_)
        self.assertIsNotNone(reg.importance())

        # 2. store_train_data=False drops _train_X_ and weights_
        reg_lean = MIDRegressor(params_main=6, interactions=False, store_train_data=False).fit(self.X, self.y)
        self.assertIsNone(reg_lean._train_X_)
        self.assertIsNone(reg_lean.weights_)
        self.assertIn("Uninterpreted variation ratio:", reg_lean.summary())
        with self.assertRaises(ValueError):
            reg_lean.importance()
        with self.assertRaises(ValueError):
            reg_lean.breakdown(row=0)
        imp_with_data = reg_lean.importance(data=self.X)
        self.assertIsNotNone(imp_with_data)
        bd_with_data = reg_lean.breakdown(data=self.X, row=0)
        self.assertIsNotNone(bd_with_data)

        # 3. Auto-registered colormaps in matplotlib.colormaps
        for cmap_name in ("ukiyoe", "ukiyoe_r", "azurerose", "azurerose_r", "kasane", "ai", "shiki", "bluescale"):
            self.assertIn(cmap_name, mpl.colormaps)
        registered = register_colormaps(prefix="mid_", overwrite=True)
        self.assertIn("mid_ukiyoe", registered)
        self.assertIn("mid_ukiyoe", mpl.colormaps)

        # 4. plot_effect rejects style='surface'; persp() handles 3D surfaces
        reg_int = MIDRegressor(params_main=5, params_inter=5, interactions=True).fit(self.X[["x1", "x2"]], self.y)
        with self.assertRaises(ValueError):
            reg_int.plot("x1:x2", style="surface")
        ax_p = reg_int.persp("x1:x2")
        self.assertIsNotNone(ax_p)
        plt.close("all")

    def test_unseen_categories_and_nan_inf_filtering(self):
        import warnings

        # 1. Unseen category and NaN in FactorEncoder transform & predict
        reg = MIDRegressor(params_main=6, interactions=False).fit(self.X, self.y)
        enc_cat = reg._encoder("cat", order=1)
        tr = enc_cat.transform(pd.Series(["A", "UNSEEN", np.nan]))
        self.assertEqual(tr.iloc[0] if hasattr(tr, "iloc") else tr[0], "A")
        self.assertTrue(pd.isna(tr[1]))
        self.assertTrue(pd.isna(tr[2]))

        B_unseen = enc_cat.encode_matrix(pd.Series(["UNSEEN", np.nan]))
        self.assertTrue(np.allclose(B_unseen, 0.0))

        X_new = self.X.iloc[:3].copy()
        X_new["cat"] = pd.Series(["A", "UNSEEN", None], index=X_new.index)
        preds_new = reg.predict(X_new)
        self.assertTrue(np.all(np.isfinite(preds_new)))

        # 2. NaN / inf in y and sample_weight are filtered before fitting
        y_bad = self.y.copy()
        y_bad[0] = np.nan
        y_bad[1] = np.inf
        w_bad = np.ones(len(self.y), dtype=float)
        w_bad[2] = np.nan
        w_bad[3] = -1.0
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            reg_clean = MIDRegressor(params_main=6, interactions=False).fit(self.X, y_bad, sample_weight=w_bad)
            self.assertTrue(any("Dropped 4 observation(s)" in str(w.message) for w in rec))
        self.assertEqual(len(reg_clean._train_X_), len(self.X) - 4)
        self.assertTrue(np.isfinite(reg_clean.intercept_))

        with self.assertRaises(ValueError):
            MIDRegressor(params_main=6).fit(self.X.iloc[:2], np.array([np.nan, np.inf]))

    def test_conditional_theme_two_colors(self):
        from midlearn import colortheme

        reg = MIDRegressor(params_main=6, interactions=False).fit(self.X, self.y)
        cond = reg.conditional("x1")

        # Default (theme=None) keeps hardcoded colors
        ax_def = cond.plot(points=False)
        self.assertEqual(ax_def.lines[0].get_color(), "#2B5C8F")
        self.assertEqual(ax_def.lines[-1].get_color(), "#D64550")
        plt.close("all")

        # Explicit theme samples 2 colors from theme palette
        expected = colortheme("ukiyoe").palette(2)
        ax_th = cond.plot(theme="ukiyoe", points=False)
        self.assertEqual(ax_th.lines[0].get_color(), expected[0])
        self.assertEqual(ax_th.lines[-1].get_color(), expected[1])
        plt.close("all")

        # Explicit color overrides ICE color while mean uses theme[1]
        ax_ov = cond.plot(theme="ukiyoe", color="#112233", points=False)
        self.assertEqual(ax_ov.lines[0].get_color(), "#112233")
        self.assertEqual(ax_ov.lines[-1].get_color(), expected[1])
        plt.close("all")

    def test_bar_plot_color_override(self):
        import matplotlib.colors as mcolors

        reg = MIDRegressor(params_main=6, interactions=False).fit(self.X, self.y)

        ax_brk = reg.breakdown(row=0).plot(color="blue")
        self.assertEqual(mcolors.to_hex(ax_brk.patches[0].get_facecolor()), "#0000ff")

        ax_imp = reg.importance().plot(color="blue")
        self.assertEqual(mcolors.to_hex(ax_imp.patches[0].get_facecolor()), "#0000ff")

        ax_sens = reg.sensitivity().plot(color="black")
        self.assertEqual(mcolors.to_hex(ax_sens.patches[0].get_facecolor()), "#000000")

        ax_sens2 = reg.sensitivity().plot(color=("red", "green"))
        self.assertEqual(mcolors.to_hex(ax_sens2.patches[0].get_facecolor()), "#ff0000")
        self.assertEqual(mcolors.to_hex(ax_sens2.patches[-1].get_facecolor()), "#008000")

        # Negative correlative component extends left from 0 (matching plotnine stack)
        sens_obj = reg.sensitivity()
        sens_obj.sensitivity.loc[sens_obj.sensitivity.index[0], "structural"] = 0.6
        sens_obj.sensitivity.loc[sens_obj.sensitivity.index[0], "correlative"] = -0.2
        ax_neg = sens_obj.plot()
        n_rows = len(sens_obj.sensitivity)
        # First row in sensitivity is plotted last (top bar)
        corr_patch = ax_neg.patches[2 * n_rows - 1]
        self.assertAlmostEqual(corr_patch.get_x(), 0.0, places=6)
        self.assertAlmostEqual(corr_patch.get_width(), -0.2, places=6)
        plt.close("all")

if __name__ == "__main__":
    unittest.main()
