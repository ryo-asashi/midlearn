# src/midlearn/api.py

from __future__ import annotations
from typing import Literal, Any, Sequence
import warnings

import numpy as np
import pandas as pd

try:
    from sklearn.base import BaseEstimator, RegressorMixin, MetaEstimatorMixin, is_classifier
    from sklearn.utils.validation import check_is_fitted
    from sklearn.metrics import r2_score
except ImportError:  # pragma: no cover
    class BaseEstimator:
        def get_params(self, deep: bool = True) -> dict:
            import inspect
            sig = inspect.signature(self.__init__)
            return {k: getattr(self, k) for k in sig.parameters if k != "self"}

        def set_params(self, **params):
            for k, v in params.items():
                setattr(self, k, v)
            return self

    class RegressorMixin:
        pass

    class MetaEstimatorMixin:
        pass

    def is_classifier(estimator) -> bool:
        return getattr(estimator, "_estimator_type", None) == "classifier"

    def check_is_fitted(estimator, attributes=None) -> None:
        if not getattr(estimator, "is_fitted_", False):
            raise RuntimeError(f"This {type(estimator).__name__} instance is not fitted yet.")

    def r2_score(
        y_true,
        y_pred,
        sample_weight=None,
        multioutput: str = "uniform_average",
    ) -> float | np.ndarray:
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
        if y_t.ndim == 1:
            w = np.ones(len(y_t), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
            y_mean = np.average(y_t, weights=w)
            ss_res = float(np.sum(w * (y_t - y_p) ** 2))
            ss_tot = float(np.sum(w * (y_t - y_mean) ** 2))
            return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        w = np.ones(y_t.shape[0], dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w2 = w[:, None] if w.ndim == 1 else w
        y_mean = np.average(y_t, axis=0, weights=w if w.ndim == 1 else None)
        ss_res_vec = np.sum(w2 * (y_t - y_p) ** 2, axis=0)
        ss_tot_vec = np.sum(w2 * (y_t - y_mean) ** 2, axis=0)
        if multioutput == "variance_weighted":
            denom = float(np.sum(ss_tot_vec))
            return float(1.0 - np.sum(ss_res_vec) / denom) if denom > 0 else 0.0
        r2_vec = np.ones(y_t.shape[1], dtype=float)
        nz = ss_tot_vec > 0
        r2_vec[nz] = 1.0 - ss_res_vec[nz] / ss_tot_vec[nz]
        if multioutput == "raw_values":
            return r2_vec
        if multioutput == "uniform_average":
            return float(np.mean(r2_vec))
        raise ValueError(f"Unsupported multioutput={multioutput!r}.")

from ._core import (
    LinkFunction,
    get_link,
    make_encoder,
    resolve_encoder_spec,
    resolve_terms,
    build_term_matrix,
    build_design_blocks,
    solve_system,
    NumericEncoder,
    FactorEncoder,
)


def _safe_is_classifier(estimator: Any) -> bool:
    try:
        return bool(is_classifier(estimator))
    except (AttributeError, TypeError):
        return getattr(estimator, "_estimator_type", None) == "classifier"


def _to_dataframe(X, feature_names: list[str] | None = None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    cols = feature_names if feature_names is not None else [f"x{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


class MIDRegressor(BaseEstimator, RegressorMixin):
    """Maximum Interpretation Decomposition (MID) regressor.

    Parameters
    ----------
    params_main : int or None, default=None
        Maximum number of knots or levels for main effects.
    params_inter : int or None, default=None
        Maximum number of knots or levels for two-way interactions.
    penalty : float, default=0.0
        Smoothing regularization penalty (lambda).
    link : str, LinkFunction, or None, default=None
        Link function name (``'identity'``, ``'logit'``, ``'probit'``, ``'log'``,
        ``'log1p'``, ``'sqrt'``, ``'inverse'``) or a custom :class:`LinkFunction`.
    basis : {'linear', 'constant'} or tuple of str, default='linear'
        Basis function for numeric features: ``'linear'`` for piecewise linear,
        ``'constant'`` for step function.
    model_terms : list of str, str, or None, default=None
        Explicit term labels or formula expression to include in the model.
    interactions : bool, default=False
        Whether to automatically include all pairwise two-way interactions.
    split : {'quantile', 'uniform'}, default='quantile'
        Knot/bin splitting strategy for numeric features.
    centering : {'orthogonal', 'nodal'}, default='orthogonal'
        Centering constraint strategy for interactions.
    lump : {'none', 'rank', 'order', 'auto'}, default='none'
        Level lumping strategy for high-cardinality categorical features.
    mode : int, default=1
        Constraint handling mode: ``1`` for penalty method, ``2`` for nullspace reduction.
    method : {'cholesky', 'svd', 'qr'}, default='cholesky'
        Linear solver method. ``'cholesky'`` (default) solves the normal
        equations via block-wise accumulation for speed and raises a
        ``ValueError`` without falling back if the matrix is not positive
        definite; in that case retry with ``method='svd'`` (minimum-norm
        solution) or ``method='qr'`` (column-pivoted QR).
    encoders : dict or None, default=None
        Optional mapping from feature names to :class:`NumericEncoder` /
        :class:`FactorEncoder` instances or 1D sequences of knots/breaks
        (numeric) or levels (categorical). Top-level entries apply to both
        main effects and interactions; nested dicts under ``'main_effects'``
        or ``'interactions'`` override encoders for those roles respectively.
    feature_names : list of str or None, default=None
        Feature names to assign when ``X`` is a NumPy array without column names.
    store_train_data : bool, default=True
        Whether to retain the training design DataFrame ``X`` and sample weights
        so post-hoc methods (e.g., ``importance()``, ``conditional()``) can be
        called with ``data=None``. Set to ``False`` for minimal memory footprint
        and strict scikit-learn serialization behavior.
    fit_intercept : bool, default=False
        Follows R ``midr``'s ``fit.intercept`` convention (differs from
        ``sklearn.linear_model``). When ``False`` (default), the intercept is
        fixed to the weighted mean of the target (on the link scale) and the
        least-squares problem is solved on the centered residual without an
        intercept column. When ``True``, the intercept column is included in
        the design matrix and estimated jointly.
    verbose : int, default=0
        Verbosity level (scikit-learn style: ``0`` silent, ``>=1`` progress messages).
    """

    def __init__(
        self,
        params_main: int | None = None,
        params_inter: int | None = None,
        penalty: float = 0.0,
        link: str | LinkFunction | None = None,
        basis: Literal["linear", "constant"] | tuple[Literal["linear", "constant"], Literal["linear", "constant"]] = "linear",
        model_terms: list[str] | str | None = None,
        interactions: bool = False,
        split: Literal["quantile", "uniform"] = "quantile",
        centering: Literal["orthogonal", "nodal"] = "orthogonal",
        lump: Literal["none", "rank", "order", "auto"] = "none",
        mode: int = 1,
        method: Literal["cholesky", "svd", "qr"] = "cholesky",
        fit_intercept: bool = False,
        encoders: dict[str, Any] | None = None,
        feature_names: list[str] | None = None,
        store_train_data: bool = True,
        verbose: int = 0,
    ):
        self.params_main = params_main
        self.params_inter = params_inter
        self.penalty = penalty
        self.link = link
        self.basis = basis
        self.model_terms = model_terms
        self.interactions = interactions
        self.split = split
        self.centering = centering
        self.lump = lump
        self.mode = mode
        self.method = method
        self.fit_intercept = fit_intercept
        self.encoders = encoders
        self.feature_names = feature_names
        self.store_train_data = store_train_data
        self.verbose = verbose

    def _parse_basis(self) -> tuple[Literal["linear", "constant"], Literal["linear", "constant"]]:
        valid = ("linear", "constant")
        if isinstance(self.basis, (tuple, list)):
            b0 = self.basis[0]
            b1 = self.basis[0] if len(self.basis) == 1 else self.basis[1]
        else:
            b0 = b1 = self.basis
        if b0 not in valid or b1 not in valid:
            raise ValueError(f"basis must be 'linear' or 'constant', got {self.basis!r}.")
        return b0, b1

    def fit(self, X, y, sample_weight=None) -> MIDRegressor:
        """Fit the MID model to predictors ``X`` and target ``y``."""
        X_df = _to_dataframe(X, feature_names=self.feature_names)
        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim == 2 and y_arr.shape[1] == 1:
            y_arr = y_arr.ravel()
        if len(X_df) != y_arr.shape[0]:
            raise ValueError(f"X has {len(X_df)} samples, but y has {y_arr.shape[0]}.")

        if sample_weight is None:
            w_arr = np.ones(len(X_df), dtype=float)
        else:
            w_arr = np.asarray(sample_weight, dtype=float).ravel()
            if len(w_arr) != len(X_df):
                raise ValueError("sample_weight length must match y.")

        y_valid = np.isfinite(y_arr) if y_arr.ndim == 1 else np.all(np.isfinite(y_arr), axis=1)
        w_valid = np.isfinite(w_arr) & (w_arr >= 0.0)
        valid_mask = y_valid & w_valid
        if not np.all(valid_mask):
            if not np.any(valid_mask):
                raise ValueError("No valid finite observations remain after filtering NaN/inf in y or sample_weight.")
            n_drop = int(np.sum(~valid_mask))
            import warnings
            warnings.warn(
                f"Dropped {n_drop} observation(s) with non-finite y or invalid sample_weight.",
                UserWarning,
                stacklevel=2,
            )
            X_df = X_df.iloc[valid_mask].reset_index(drop=True)
            y_arr = y_arr[valid_mask]
            w_arr = w_arr[valid_mask]

        split_eff = self.split if self.split is not None else "quantile"
        centering_eff = self.centering if self.centering is not None else "orthogonal"

        self.n_features_in_ = X_df.shape[1]
        self.feature_names_in_ = list(X_df.columns)
        self.n_outputs_ = 1 if y_arr.ndim == 1 else y_arr.shape[1]
        if isinstance(y, pd.DataFrame):
            self.target_names_ = [str(c) for c in y.columns]
        elif isinstance(y, pd.Series) and y.name is not None:
            self.target_names_ = [str(y.name)]
        else:
            self.target_names_ = [f"target_{j}" for j in range(self.n_outputs_)]
        self.link_ = get_link(self.link)
        self.terms_ = resolve_terms(
            self.feature_names_in_,
            model_terms=self.model_terms,
            interactions=self.interactions,
        )

        if self.verbose >= 1:
            print(
                f"[{self.__class__.__name__}] Fitting {len(self.terms_)} terms on "
                f"{len(X_df)} samples (centering='{centering_eff}', mode={self.mode}, method='{self.method}')..."
            )

        b_main, b_inter = self._parse_basis()
        used_main = {t for t in self.terms_ if ":" not in t}
        used_inter = {tag for t in self.terms_ if ":" in t for tag in t.split(":")}
        raw_enc = self.encoders or {}
        nested_main = raw_enc["main_effects"] if isinstance(raw_enc.get("main_effects"), dict) else {}
        nested_inter = raw_enc["interactions"] if isinstance(raw_enc.get("interactions"), dict) else {}
        shared_enc = {
            k: v
            for k, v in raw_enc.items()
            if not (k in ("main_effects", "interactions") and isinstance(v, dict))
        }

        self.main_encoders_: dict[str, NumericEncoder | FactorEncoder] = {}
        self.inter_encoders_: dict[str, NumericEncoder | FactorEncoder] = {}

        for col in self.feature_names_in_:
            if col in used_main or col in used_inter:
                if col in nested_main:
                    self.main_encoders_[col] = resolve_encoder_spec(nested_main[col], X_df[col], name=col, basis=b_main)
                elif col in shared_enc:
                    self.main_encoders_[col] = resolve_encoder_spec(shared_enc[col], X_df[col], name=col, basis=b_main)
                else:
                    self.main_encoders_[col] = make_encoder(
                        X_df[col],
                        name=col,
                        k=self.params_main,
                        basis=b_main,
                        split=split_eff,
                        lump=self.lump,
                        weights=w_arr,
                    )
            if col in used_inter:
                if col in nested_inter:
                    self.inter_encoders_[col] = resolve_encoder_spec(nested_inter[col], X_df[col], name=col, basis=b_inter)
                elif col in shared_enc:
                    self.inter_encoders_[col] = resolve_encoder_spec(shared_enc[col], X_df[col], name=col, basis=b_inter)
                else:
                    self.inter_encoders_[col] = make_encoder(
                        X_df[col],
                        name=col,
                        k=self.params_inter if self.params_inter is not None else 10,
                        basis=b_inter,
                        split=split_eff,
                        lump=self.lump,
                        weights=w_arr,
                    )

        blocks = build_design_blocks(
            terms=self.terms_,
            X_df=X_df,
            weights=w_arr,
            main_encoders=self.main_encoders_,
            inter_encoders=self.inter_encoders_,
            centering=centering_eff,
        )

        y_work = self.link_.forward(y_arr)
        sol = solve_system(
            blocks=blocks,
            y=y_work,
            weights=w_arr,
            penalty=self.penalty,
            mode=self.mode,
            method=self.method,
            fit_intercept=self.fit_intercept,
        )

        self.intercept_ = sol.intercept
        self.coefs_ = sol.coefs
        self.method_used_ = sol.method_used
        self.weights_ = w_arr if self.store_train_data else None
        self._train_X_ = X_df if self.store_train_data else None

        if self.n_outputs_ == 1:
            term_sum = sum((b.X @ self.coefs_[b.term] for b in blocks), np.zeros(len(X_df), dtype=float))
            eta_hat = self.intercept_ + term_sum
        else:
            term_sum = sum((b.X @ self.coefs_[b.term] for b in blocks), np.zeros_like(y_work))
            eta_hat = self.intercept_[None, :] + term_sum

        fitted_vals = self.link_.inverse(eta_hat)

        def _compute_ratios(y_true_arr, y_pred_arr):
            if self.n_outputs_ > 1:
                w_mean = np.average(y_true_arr, axis=0, weights=w_arr)
                ss_tot_vec = np.sum(w_arr[:, None] * (y_true_arr - w_mean) ** 2, axis=0)
                ss_res_vec = np.sum(w_arr[:, None] * (y_true_arr - y_pred_arr) ** 2, axis=0)
                ss_tot = float(np.sum(ss_tot_vec))
                ss_res = float(np.sum(ss_res_vec))
                ratio_all = ss_res / ss_tot if ss_tot > 0 else 0.0
                ratio_vec = np.divide(ss_res_vec, ss_tot_vec, out=np.zeros_like(ss_res_vec, dtype=float), where=ss_tot_vec > 0)
                return ratio_all, ratio_vec
            w_mean = np.average(y_true_arr, axis=0, weights=w_arr)
            ss_tot = float(np.sum(w_arr * (y_true_arr - w_mean) ** 2))
            ss_res = float(np.sum(w_arr * (y_true_arr - y_pred_arr) ** 2))
            ratio_all = ss_res / ss_tot if ss_tot > 0 else 0.0
            return ratio_all, np.array([ratio_all], dtype=float)

        ratio_work, ratio_work_vec = _compute_ratios(y_work, eta_hat)

        if self.link_.name == "identity":
            self.ratio_ = ratio_work
            self.ratio_per_target_ = ratio_work_vec
        else:
            ratio_resp, ratio_resp_vec = _compute_ratios(y_arr, fitted_vals)
            self.ratio_ = {"working": ratio_work, "response": ratio_resp}
            self.ratio_per_target_ = {"working": ratio_work_vec, "response": ratio_resp_vec}

        if self.verbose >= 1:
            r_msg = f"{ratio_work:.4f}" if isinstance(self.ratio_, float) else f"working={ratio_work:.4f}"
            print(f"[{self.__class__.__name__}] Done (uninterpreted_variation_ratio={r_msg}).")

        self.is_fitted_ = True
        return self

    def _validate_X(self, X) -> pd.DataFrame:
        check_is_fitted(self)
        X_df = _to_dataframe(X, feature_names=self.feature_names_in_)
        missing = set(self.feature_names_in_) - set(X_df.columns)
        if missing:
            raise ValueError(f"The following columns are missing: {sorted(missing)}")
        return X_df[self.feature_names_in_]

    def _predict_internal(
        self,
        X,
        output_type: Literal["response", "link", "terms"] = "response",
        terms: list[str] | None = None,
        target: int | None = None,
    ) -> np.ndarray:
        X_df = self._validate_X(X)
        selected = self.terms_ if terms is None else list(terms)

        if self.n_outputs_ == 1:
            term_preds = np.column_stack([
                build_term_matrix(t, X_df, self.main_encoders_, self.inter_encoders_) @ self.coefs_[t]
                for t in selected
            ]) if selected else np.zeros((len(X_df), 0), dtype=float)
            if output_type == "terms":
                return term_preds
            eta = self.intercept_ + term_preds.sum(axis=1)
        else:
            if target is not None:
                term_preds = np.column_stack([
                    build_term_matrix(t, X_df, self.main_encoders_, self.inter_encoders_) @ self.coefs_[t][:, target]
                    for t in selected
                ]) if selected else np.zeros((len(X_df), 0), dtype=float)
                if output_type == "terms":
                    return term_preds
                eta = self.intercept_[target] + term_preds.sum(axis=1)
            else:
                eta = np.broadcast_to(self.intercept_[None, :], (len(X_df), self.n_outputs_)).copy()
                for t in selected:
                    eta += build_term_matrix(t, X_df, self.main_encoders_, self.inter_encoders_) @ self.coefs_[t]
                if output_type == "terms":
                    return np.stack([
                        build_term_matrix(t, X_df, self.main_encoders_, self.inter_encoders_) @ self.coefs_[t]
                        for t in selected
                    ], axis=-1) if selected else np.zeros((len(X_df), self.n_outputs_, 0), dtype=float)

        if output_type == "link":
            return eta
        if output_type == "response":
            return self.link_.inverse(eta)
        raise ValueError(f"Invalid output_type '{output_type}'.")

    def predict(self, X) -> np.ndarray:
        """Predict target values for new data ``X``."""
        return self._predict_internal(X, output_type="response")

    def predict_terms(self, X, terms: list[str] | None = None, target: int | None = None) -> np.ndarray:
        """Predict the contribution of each term in link space for new data ``X``."""
        return self._predict_internal(X, output_type="terms", terms=terms, target=target)

    def _canonical_term(self, term: str) -> str:
        if term in self.coefs_:
            return term
        if ":" in term:
            a, b = term.split(":", 1)
            rev = f"{b}:{a}"
            if rev in self.coefs_:
                return rev
        raise ValueError(f"Term '{term}' is not in the fitted model.")

    def _expand_terms_spec(self, terms: str | list[str]) -> list[str]:
        raw_items = [terms] if isinstance(terms, str) else list(terms)
        items = [part.strip() for it in raw_items for part in str(it).split("+") if part.strip()]
        out: list[str] = []
        seen: set[str] = set()
        for item in items:
            if "*" in item:
                tags = [s.strip() for s in item.split("*") if s.strip()]
                for t in tags:
                    if t in self.coefs_ and t not in seen:
                        out.append(t)
                        seen.add(t)
                for i in range(len(tags)):
                    for j in range(i + 1, len(tags)):
                        cand1 = f"{tags[i]}:{tags[j]}"
                        cand2 = f"{tags[j]}:{tags[i]}"
                        if cand1 in self.coefs_ and cand1 not in seen:
                            out.append(cand1)
                            seen.add(cand1)
                        elif cand2 in self.coefs_ and cand2 not in seen:
                            out.append(cand2)
                            seen.add(cand2)
            else:
                if item not in seen:
                    out.append(item)
                    seen.add(item)
        return out

    def _effect(
        self,
        term: str,
        x: np.ndarray | pd.DataFrame | pd.Series,
        y: np.ndarray | pd.Series | None = None,
        target: int | None = None,
    ) -> np.ndarray:
        """Evaluate a single MID component function for new data."""
        check_is_fitted(self)
        canon = self._canonical_term(term)
        tags = term.split(":")
        if isinstance(x, pd.DataFrame):
            X_eval = x
        elif len(tags) == 1:
            X_eval = pd.DataFrame({tags[0]: x})
        else:
            if y is None:
                raise ValueError("Argument 'y' is required when 'x' is 1D for a 2-way interaction term.")
            X_eval = pd.DataFrame({tags[0]: x, tags[1]: y})
        B = build_term_matrix(canon, X_eval, self.main_encoders_, self.inter_encoders_)
        coef = self.coefs_[canon]
        if self.n_outputs_ > 1 and target is not None:
            coef = coef[:, target]
        return B @ coef

    def coef(
        self, terms: str | list[str] | None = None
    ) -> dict[str, np.ndarray] | np.ndarray:
        """Extract fitted coefficients for specified terms or all terms."""
        check_is_fitted(self)
        if terms is None:
            return {k: v.copy() for k, v in self.coefs_.items()}
        if isinstance(terms, str) and "*" not in terms and "+" not in terms:
            return self.coefs_[self._canonical_term(terms)].copy()
        expanded = self._expand_terms_spec(terms)
        return {t: self.coefs_[self._canonical_term(t)].copy() for t in expanded}

    def subset(self, terms: str | list[str]) -> MIDRegressor:
        """Return a shallow copy restricted to a subset of fitted terms."""
        check_is_fitted(self)
        import copy
        expanded = {self._canonical_term(t) for t in self._expand_terms_spec(terms)}
        sub = copy.copy(self)
        sub.terms_ = [t for t in self.terms_ if t in expanded]
        sub.coefs_ = {t: self.coefs_[t] for t in sub.terms_}
        return sub

    def _reframe(self, data: pd.DataFrame) -> pd.DataFrame:
        X_df = self._validate_X(data).copy()
        for col, enc in self.main_encoders_.items():
            if isinstance(enc, FactorEncoder):
                X_df[col] = enc.transform(X_df[col], lumped=True)
        return X_df

    def _encoder(self, tag: str, order: int = 1) -> NumericEncoder | FactorEncoder:
        check_is_fitted(self)
        return self.main_encoders_[tag] if order == 1 else self.inter_encoders_[tag]

    def terms(self, main_effects: bool = True, interactions: bool = True) -> list[str]:
        """Return fitted term labels filtered by order."""
        check_is_fitted(self)
        out = []
        for t in self.terms_:
            is_inter = ":" in t
            if (not is_inter and main_effects) or (is_inter and interactions):
                out.append(t)
        return out

    def _single_main_effect(self, term: str, target: int | None = None) -> pd.DataFrame:
        enc = self.main_encoders_[term]
        df = enc.frame.copy()
        eff = self._effect(term, df, target=target)
        if eff.ndim == 1:
            df[".effect"] = eff
        else:
            for j in range(eff.shape[1]):
                df[f".effect_{j}"] = eff[:, j]
        return df

    def main_effects(
        self,
        terms: str | list[str] | None = None,
        target: int | None = None,
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """Extract evaluated main-effect tables for specified terms or all main effects."""
        check_is_fitted(self)
        if terms is None:
            t_list = self.terms(main_effects=True, interactions=False)
            return {t: self._single_main_effect(t, target=target) for t in t_list}
        if isinstance(terms, str) and "*" not in terms and "+" not in terms:
            return self._single_main_effect(terms, target=target)
        t_list = [t for t in self._expand_terms_spec(terms) if ":" not in t]
        return {t: self._single_main_effect(t, target=target) for t in t_list}

    def _single_interaction_effect(self, term: str, target: int | None = None) -> pd.DataFrame:
        xtag, ytag = term.split(":")
        xfrm = self.inter_encoders_[xtag].frame
        yfrm = self.inter_encoders_[ytag].frame
        xidx = np.tile(np.arange(len(xfrm)), len(yfrm))
        yidx = np.repeat(np.arange(len(yfrm)), len(xfrm))
        df = pd.concat(
            [xfrm.iloc[xidx].reset_index(drop=True), yfrm.iloc[yidx].reset_index(drop=True)],
            axis=1,
        )
        eff = self._effect(term, df, target=target)
        if eff.ndim == 1:
            df[".effect"] = eff
        else:
            for j in range(eff.shape[1]):
                df[f".effect_{j}"] = eff[:, j]
        return df

    def interaction_effects(
        self,
        terms: str | list[str] | None = None,
        target: int | None = None,
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """Extract evaluated two-way interaction grids for specified terms or all interactions."""
        check_is_fitted(self)
        if terms is None:
            t_list = self.terms(main_effects=False, interactions=True)
            return {t: self._single_interaction_effect(t, target=target) for t in t_list}
        if isinstance(terms, str) and "*" not in terms and "+" not in terms:
            return self._single_interaction_effect(terms, target=target)
        t_list = [t for t in self._expand_terms_spec(terms) if ":" in t]
        return {t: self._single_interaction_effect(t, target=target) for t in t_list}

    def summary(self, max_terms: int = 10) -> str:
        """Return a concise text summary of the fitted MID model."""
        check_is_fitted(self)
        r = self.ratio_
        ratio_str = f"{r:.4f}" if isinstance(r, float) else f"working={r['working']:.4f}, response={r['response']:.4f}"
        n_main = len(self.terms(main_effects=True, interactions=False))
        n_inter = len(self.terms(main_effects=False, interactions=True))
        lines = [
            f"MIDRegressor(link='{self.link_.name}', terms={len(self.terms_)} [main={n_main}, inter={n_inter}])",
            f"  Uninterpreted variation ratio: {ratio_str}",
        ]
        if self.n_outputs_ == 1:
            lines.append(f"  Intercept: {self.intercept_:.4g}")
            if self._train_X_ is not None:
                imp = self.importance().importance.head(max_terms)
                lines.append("  Top terms (RMSE importance):")
                for _, row in imp.iterrows():
                    lines.append(f"    {row['term']}: {row['importance']:.4g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        if not getattr(self, "is_fitted_", False):
            return super().__repr__()
        return (
            f"MIDRegressor(link='{self.link_.name}', n_terms={len(self.terms_)}, "
            f"n_outputs={self.n_outputs_})"
        )

    def _repr_html_(self) -> str:
        if not getattr(self, "is_fitted_", False):
            return f"<pre>{self.__repr__()}</pre>"
        r = self.ratio_
        ratio_str = f"{r:.4f}" if isinstance(r, float) else f"working={r['working']:.4f}, response={r['response']:.4f}"
        header = (
            f"<div><strong>MIDRegressor</strong> "
            f"(link=<code>{self.link_.name}</code>, ratio=<code>{ratio_str}</code>)</div>"
        )
        if self.n_outputs_ == 1 and self._train_X_ is not None:
            imp_html = self.importance().importance.head(10).to_html(index=False)
            return header + imp_html
        return header

    @property
    def intercept(self):
        check_is_fitted(self)
        return self.intercept_

    @property
    def weights(self) -> np.ndarray:
        check_is_fitted(self)
        return self.weights_



    @property
    def ratio(self):
        check_is_fitted(self)
        return self.ratio_

    def as_midlist(self, labels: list[str] | None = None) -> MIDList:
        """Convert a fitted (single- or multi-output) model into a :class:`MIDList` of target views.

        Parameters
        ----------
        labels : list of str or None, default=None
            Optional labels for each target output. Defaults to
            ``['target_0', 'target_1', ...]``.

        Returns
        -------
        MIDList
            Collection of single-target :class:`_MIDTargetView` objects.
        """
        check_is_fitted(self)
        if labels is None:
            t_names = getattr(self, "target_names_", None)
            if t_names is not None and len(t_names) == self.n_outputs_:
                labels = list(t_names)
            else:
                labels = [f"target_{j}" for j in range(self.n_outputs_)]
        return MIDList([_MIDTargetView(self, j) for j in range(self.n_outputs_)], labels=labels)

    def importance(
        self, data: pd.DataFrame | None = None, target: int | None = None, **kwargs
    ) -> MIDImportance | MIDList:
        """Compute term or variable importance (:class:`MIDImportance` or :class:`MIDList`)."""
        check_is_fitted(self)
        if self.n_outputs_ > 1 and target is None:
            return self.as_midlist().importance(data=data, **kwargs)
        t_idx = 0 if target is None else int(target)
        return MIDImportance(estimator=self, data=data, target=t_idx, **kwargs)

    def breakdown(
        self,
        data: pd.DataFrame | None = None,
        rows: int | list[int] | np.ndarray = 0,
        target: int | None = None,
        **kwargs,
    ) -> MIDBreakdown | MIDList:
        """Compute local prediction breakdown(s) (:class:`MIDBreakdown` or :class:`MIDList`)."""
        check_is_fitted(self)
        if "row" in kwargs:
            rows = kwargs.pop("row")
        if self.n_outputs_ > 1 and target is None:
            return self.as_midlist().breakdown(data=data, rows=rows, **kwargs)
        t_idx = 0 if target is None else int(target)
        if isinstance(rows, (int, np.integer)):
            return MIDBreakdown(estimator=self, data=data, rows=int(rows), target=t_idx, **kwargs)
        by = kwargs.pop("by", "term")
        items = [MIDBreakdown(estimator=self, data=data, rows=int(r), by=by, target=t_idx) for r in rows]
        return MIDList(items, labels=[f"row_{r}" for r in rows])

    def conditional(
        self, variable: str, target: int | None = None, **kwargs
    ) -> MIDConditional | MIDList:
        """Compute Individual Conditional Expectations (:class:`MIDConditional` or :class:`MIDList`)."""
        check_is_fitted(self)
        if self.n_outputs_ > 1 and target is None:
            return self.as_midlist().conditional(variable=variable, **kwargs)
        t_idx = 0 if target is None else int(target)
        return MIDConditional(estimator=self, variable=variable, target=t_idx, **kwargs)

    def sensitivity(
        self, data: pd.DataFrame | None = None, target: int | None = None, **kwargs
    ) -> MIDSensitivity | MIDList:
        """Compute HOFD generalized sensitivity indices (:class:`MIDSensitivity` or :class:`MIDList`)."""
        check_is_fitted(self)
        if self.n_outputs_ > 1 and target is None:
            return self.as_midlist().sensitivity(data=data, **kwargs)
        t_idx = 0 if target is None else int(target)
        return MIDSensitivity(estimator=self, data=data, target=t_idx, **kwargs)

    def shapley(self, data: pd.DataFrame):
        """Compute MID-derived Shapley values (:class:`MIDShapley`)."""
        from . import shapley
        return shapley.MIDShapley(estimator=self, data=data)

    def plot(
        self,
        terms: str | list[str] | None = None,
        limits: tuple[float, float] | Literal["auto"] | None = "auto",
        target: int | None = None,
        **kwargs,
    ):
        """Plot MID component functions with Matplotlib."""
        check_is_fitted(self)
        if self.n_outputs_ > 1 and target is None:
            return self.as_midlist().plot(terms=terms, limits=limits, **kwargs)
        from . import plotting
        return plotting.plot_effect(self, terms=terms, limits=limits, target=target, **kwargs)

    def persp(
        self,
        terms: str | list[str] | None = None,
        limits: tuple[float, float] | Literal["auto"] | None = "auto",
        **kwargs,
    ):
        """Plot 3D perspective surfaces of two-way interaction terms."""
        from . import plotting
        return plotting.persp(self, terms=terms, limits=limits, **kwargs)

    def plotnine(
        self,
        terms: str | list[str] | None = None,
        limits: tuple[float, float] | Literal["auto"] | None = "auto",
        target: int | None = None,
        **kwargs,
    ):
        """Plot MID component functions with plotnine."""
        check_is_fitted(self)
        if self.n_outputs_ > 1 and target is None:
            return self.as_midlist().plotnine(terms=terms, limits=limits, **kwargs)
        from . import plotting
        return plotting.plotnine_effect(self, terms=terms, limits=limits, target=target, **kwargs)


class _MIDTargetView(BaseEstimator):
    """Lightweight single-target view of a fitted (multi-output) MIDRegressor."""

    def __init__(self, base: MIDRegressor, target: int):
        check_is_fitted(base)
        if target < 0 or target >= base.n_outputs_:
            raise IndexError(f"target={target} out of range for n_outputs_={base.n_outputs_}.")
        self.base = base
        self.target = int(target)
        self.is_fitted_ = True

    def fit(self, X=None, y=None):
        raise TypeError("_MIDTargetView is a read-only view; call fit() on the parent MIDRegressor.")

    def __sklearn_is_fitted__(self) -> bool:
        return bool(getattr(self.base, "is_fitted_", True))

    @property
    def n_outputs_(self) -> int:
        return 1

    @property
    def link_(self):
        return self.base.link_

    @property
    def feature_names_in_(self) -> list[str]:
        return self.base.feature_names_in_

    @property
    def n_features_in_(self) -> int:
        return self.base.n_features_in_

    @property
    def main_encoders_(self):
        return self.base.main_encoders_

    @property
    def inter_encoders_(self):
        return self.base.inter_encoders_

    @property
    def terms_(self) -> list[str]:
        return self.base.terms_

    @property
    def _train_X_(self) -> pd.DataFrame:
        return self.base._train_X_

    @property
    def weights_(self) -> np.ndarray:
        return self.base.weights_

    @property
    def weights(self) -> np.ndarray:
        return self.base.weights_

    @property
    def intercept_(self) -> float:
        if self.base.n_outputs_ == 1:
            return float(self.base.intercept_)
        return float(self.base.intercept_[self.target])

    @property
    def intercept(self) -> float:
        return self.intercept_

    @property
    def coefs_(self) -> dict[str, np.ndarray]:
        out = {}
        for t, c in self.base.coefs_.items():
            out[t] = c[:, self.target].copy() if c.ndim == 2 else c.copy()
        return out

    @property
    def ratio_(self):
        rpt = getattr(self.base, "ratio_per_target_", None)
        if isinstance(rpt, dict):
            return {k: float(v[self.target]) for k, v in rpt.items()}
        if isinstance(rpt, np.ndarray) and rpt.ndim >= 1:
            return float(rpt[self.target])
        r = self.base.ratio_
        if isinstance(r, dict):
            return {
                k: (float(v[self.target]) if isinstance(v, np.ndarray) and v.ndim >= 1 else v)
                for k, v in r.items()
            }
        if isinstance(r, np.ndarray) and r.ndim >= 1:
            return float(r[self.target])
        return r

    @property
    def ratio(self):
        return self.ratio_

    def _validate_X(self, X) -> pd.DataFrame:
        return self.base._validate_X(X)

    def _reframe(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.base._reframe(data)

    def _encoder(self, tag: str, order: int = 1) -> NumericEncoder | FactorEncoder:
        return self.base._encoder(tag, order=order)

    def _canonical_term(self, term: str) -> str:
        return self.base._canonical_term(term)

    def _expand_terms_spec(self, terms) -> list[str]:
        return self.base._expand_terms_spec(terms)

    def terms(self, main_effects: bool = True, interactions: bool = True) -> list[str]:
        return self.base.terms(main_effects=main_effects, interactions=interactions)

    def _effect(self, term: str, x, y=None, target: int | None = None) -> np.ndarray:
        return self.base._effect(term, x, y=y, target=self.target)

    def _predict_internal(
        self,
        X,
        output_type: Literal["response", "link", "terms"] = "response",
        terms: str | list[str] | None = None,
        target: int | None = None,
    ) -> np.ndarray:
        return self.base._predict_internal(
            X, output_type=output_type, terms=terms, target=self.target
        )

    def predict(
        self,
        X,
        output_type: Literal["response", "link", "terms"] = "response",
        terms: str | list[str] | None = None,
    ) -> np.ndarray:
        return self._predict_internal(X, output_type=output_type, terms=terms)

    def predict_terms(self, X, terms: str | list[str] | None = None) -> np.ndarray:
        return self._predict_internal(X, output_type="terms", terms=terms)

    def coef(self, terms: str | list[str] | None = None) -> dict[str, np.ndarray] | np.ndarray:
        if terms is None:
            return self.coefs_
        if isinstance(terms, str) and "*" not in terms and "+" not in terms:
            return self.coefs_[self._canonical_term(terms)].copy()
        expanded = self._expand_terms_spec(terms)
        return {t: self.coefs_[self._canonical_term(t)].copy() for t in expanded}

    def subset(self, terms: str | list[str]) -> _MIDTargetView:
        return _MIDTargetView(self.base.subset(terms), self.target)

    def main_effects(self, terms: str | list[str] | None = None) -> pd.DataFrame | dict[str, pd.DataFrame]:
        return self.base.main_effects(terms=terms, target=self.target)

    def interaction_effects(self, terms: str | list[str] | None = None) -> pd.DataFrame | dict[str, pd.DataFrame]:
        return self.base.interaction_effects(terms=terms, target=self.target)

    def importance(self, data: pd.DataFrame | None = None, **kwargs) -> MIDImportance:
        kwargs.pop("target", None)
        return MIDImportance(estimator=self, data=data, target=0, **kwargs)

    def breakdown(
        self,
        data: pd.DataFrame | None = None,
        rows: int | list[int] | np.ndarray = 0,
        **kwargs,
    ) -> MIDBreakdown | MIDList:
        kwargs.pop("target", None)
        if "row" in kwargs:
            rows = kwargs.pop("row")
        if isinstance(rows, (int, np.integer)):
            return MIDBreakdown(estimator=self, data=data, rows=int(rows), target=0, **kwargs)
        by = kwargs.pop("by", "term")
        items = [MIDBreakdown(estimator=self, data=data, rows=int(r), by=by, target=0) for r in rows]
        return MIDList(items, labels=[f"row_{r}" for r in rows])

    def conditional(self, variable: str, **kwargs) -> MIDConditional:
        kwargs.pop("target", None)
        return MIDConditional(estimator=self, variable=variable, target=0, **kwargs)

    def sensitivity(self, data: pd.DataFrame | None = None, **kwargs) -> MIDSensitivity:
        kwargs.pop("target", None)
        return MIDSensitivity(estimator=self, data=data, target=0, **kwargs)

    def shapley(self, data: pd.DataFrame):
        from . import shapley
        return shapley.MIDShapley(estimator=self, data=data)

    def summary(self, max_terms: int = 10) -> str:
        n_main = len(self.terms(main_effects=True, interactions=False))
        n_inter = len(self.terms(main_effects=False, interactions=True))
        r = self.ratio_
        ratio_str = f"{r:.4f}" if isinstance(r, float) else f"working={r['working']:.4f}, response={r['response']:.4f}"
        lines = [
            f"_MIDTargetView(target={self.target}, link='{self.link_.name}', terms={len(self.terms_)} [main={n_main}, inter={n_inter}])",
            f"  Uninterpreted variation ratio: {ratio_str}",
            f"  Intercept: {self.intercept_:.4g}",
        ]
        imp = self.importance().importance.head(max_terms)
        lines.append("  Top terms (RMSE importance):")
        for _, row in imp.iterrows():
            lines.append(f"    {row['term']}: {row['importance']:.4g}")
        return "\n".join(lines)

    def plot(
        self,
        terms: str | list[str] | None = None,
        limits: tuple[float, float] | Literal["auto"] | None = "auto",
        **kwargs,
    ):
        from . import plotting
        return plotting.plot_effect(self, terms=terms, limits=limits, **kwargs)

    def persp(
        self,
        terms: str | list[str] | None = None,
        limits: tuple[float, float] | Literal["auto"] | None = "auto",
        **kwargs,
    ):
        from . import plotting
        return plotting.persp(self, terms=terms, limits=limits, **kwargs)

    def plotnine(
        self,
        terms: str | list[str] | None = None,
        limits: tuple[float, float] | Literal["auto"] | None = "auto",
        **kwargs,
    ):
        from . import plotting
        return plotting.plotnine_effect(self, terms=terms, limits=limits, **kwargs)

    def __repr__(self) -> str:
        return f"_MIDTargetView(target={self.target}, n_terms={len(self.terms_)})"


class MIDExplainer(MIDRegressor, MetaEstimatorMixin):
    """Surrogate Maximum Interpretation Decomposition explainer.

    Parameters
    ----------
    estimator : estimator or callable
        Fitted black-box model (scikit-learn compatible or plain ``Callable``).
    target_classes : str, list of str, or None, default=None
        Target class label(s) when explaining a classifier.
    predict_fn : callable or None, default=None
        Custom prediction function overriding ``estimator.predict`` /
        ``estimator.predict_proba``. Accepts either ``predict_fn(estimator, X)``
        or ``predict_fn(X)`` and returns a 1D or 2D array of target values.
    params_main, params_inter, penalty, link, basis, model_terms, interactions, split, centering, lump, mode, method, encoders, feature_names, verbose
        Passed to :class:`MIDRegressor`.
    """

    def __init__(
        self,
        estimator: Any,
        target_classes: str | list[str] | None = None,
        predict_fn: Callable[..., Any] | None = None,
        params_main: int | None = None,
        params_inter: int | None = None,
        penalty: float = 0.0,
        link: str | LinkFunction | None = None,
        basis: Literal["linear", "constant"] | tuple[Literal["linear", "constant"], Literal["linear", "constant"]] = "linear",
        model_terms: list[str] | str | None = None,
        interactions: bool = False,
        split: Literal["quantile", "uniform"] | None = None,
        centering: Literal["orthogonal", "nodal"] | None = None,
        lump: Literal["none", "rank", "order", "auto"] = "none",
        mode: int = 1,
        method: Literal["cholesky", "svd", "qr"] = "cholesky",
        fit_intercept: bool = False,
        encoders: dict[str, NumericEncoder | FactorEncoder] | None = None,
        feature_names: list[str] | None = None,
        store_train_data: bool = True,
        verbose: int = 0,
    ):
        self.estimator = estimator
        self.target_classes = target_classes
        self.predict_fn = predict_fn
        if target_classes is not None and not callable(estimator) and not _safe_is_classifier(estimator):
            warnings.warn(
                "'target_classes' is specified but will be ignored because the estimator is not a classifier.",
                UserWarning,
            )
        super().__init__(
            params_main=params_main,
            params_inter=params_inter,
            penalty=penalty,
            link=link,
            basis=basis,
            model_terms=model_terms,
            interactions=interactions,
            split=split,
            centering=centering,
            lump=lump,
            mode=mode,
            method=method,
            fit_intercept=fit_intercept,
            encoders=encoders,
            feature_names=feature_names,
            store_train_data=store_train_data,
            verbose=verbose,
        )

    def _predict_y_estimator(self, X) -> np.ndarray:
        if self.predict_fn is not None:
            import inspect
            sig = inspect.signature(self.predict_fn)
            pos_params = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if has_varargs or len(pos_params) >= 2:
                res = self.predict_fn(self.estimator, X)
            else:
                res = self.predict_fn(X)
            return res if isinstance(res, pd.DataFrame) else np.asarray(res, dtype=float)
        if callable(self.estimator) and not hasattr(self.estimator, "predict") and not hasattr(self.estimator, "predict_proba") and not hasattr(self.estimator, "predict_survival_function"):
            res = self.estimator(X)
            return res if isinstance(res, pd.DataFrame) else np.asarray(res, dtype=float)
        if _safe_is_classifier(self.estimator):
            if not hasattr(self.estimator, "predict_proba"):
                raise TypeError("The provided estimator must have a 'predict_proba' method.")
            probas = self.estimator.predict_proba(X)
            if self.target_classes is not None:
                if not hasattr(self.estimator, "classes_"):
                    raise TypeError("Estimator must have a 'classes_' attribute to use 'target_classes'.")
                class_labels = np.asarray(self.estimator.classes_)
                targets = self.target_classes if isinstance(self.target_classes, list) else [self.target_classes]
                target_indices = np.where(np.isin(class_labels, targets))[0]
                if len(target_indices) != len(set(targets)):
                    raise ValueError("The 'target_classes' were not appropriately found in the estimator's classes.")
                return probas[:, target_indices].sum(axis=1)
            return 1.0 - probas[:, 0]
        if not hasattr(self.estimator, "predict"):
            raise TypeError("The provided estimator must be callable or have a 'predict' method.")
        return np.asarray(self.estimator.predict(X), dtype=float)

    def fit(self, X, y=None, sample_weight=None) -> MIDExplainer:
        """Fit the surrogate MID model to predictions from ``estimator``."""
        if y is None:
            if self.verbose >= 1:
                print(f"[{self.__class__.__name__}] Generating target predictions from estimator...")
            y = self._predict_y_estimator(X)
        if self.link == "auto":
            self.link = "logit" if (_safe_is_classifier(self.estimator) and self.predict_fn is None) else "identity"
        super().fit(X=X, y=y, sample_weight=sample_weight)
        self.estimator_ = self.estimator
        return self

    def fidelity_score(
        self,
        X,
        y=None,
        sample_weight=None,
        multioutput: str = "variance_weighted",
    ) -> float | np.ndarray:
        """Compute R-squared fidelity between the black-box estimator and surrogate."""
        check_is_fitted(self)
        if y is None:
            y = self._predict_y_estimator(X)
        return r2_score(
            y_true=y,
            y_pred=self.predict(X),
            sample_weight=sample_weight,
            multioutput=multioutput,
        )


class SurvMIDExplainer(MIDExplainer):
    """Surrogate MID explainer for survival analysis models.

    Wraps black-box survival models (such as ``scikit-survival`` estimators
    exposing ``predict_survival_function``, ``lifelines`` models returning
    a survival ``DataFrame``, or custom survival prediction callables) by
    evaluating survival probabilities on a time grid ``times`` and fitting a
    multi-output MID surrogate.

    Parameters
    ----------
    estimator : estimator or callable
        Fitted survival model (e.g., ``scikit-survival`` or ``lifelines``
        estimator) or a callable returning survival probabilities.
    times : sequence of float or None, default=None
        Time points at which to evaluate survival probabilities. When ``None``,
        inferred automatically from ``estimator.unique_times_`` or the survival
        function domain and subsampled to at most ``n_times`` points.
    n_times : int, default=20
        Maximum number of time points to sample when ``times`` is ``None``.
    predict_fn : callable or None, default=None
        Optional custom survival prediction function. Supports signatures
        ``predict_fn(estimator, X, times)``, ``predict_fn(estimator, X)``,
        or ``predict_fn(X)``.
    params_main, params_inter, penalty, link, basis, model_terms, interactions, split, centering, lump, mode, method, encoders, feature_names, verbose
        Passed to :class:`MIDExplainer` / :class:`MIDRegressor`.
    """

    def __init__(
        self,
        estimator: Any,
        times: Sequence[float] | np.ndarray | None = None,
        n_times: int = 20,
        predict_fn: Callable[..., Any] | None = None,
        params_main: int | None = None,
        params_inter: int | None = None,
        penalty: float = 0.0,
        link: str | LinkFunction | None = None,
        basis: Literal["linear", "constant"] | tuple[Literal["linear", "constant"], Literal["linear", "constant"]] = "linear",
        model_terms: list[str] | str | None = None,
        interactions: bool = False,
        split: Literal["quantile", "uniform"] | None = None,
        centering: Literal["orthogonal", "nodal"] | None = None,
        lump: Literal["none", "rank", "order", "auto"] = "none",
        mode: int = 1,
        method: Literal["cholesky", "svd", "qr"] = "cholesky",
        fit_intercept: bool = False,
        encoders: dict[str, NumericEncoder | FactorEncoder] | None = None,
        feature_names: list[str] | None = None,
        store_train_data: bool = True,
        verbose: int = 0,
    ):
        self.times = times
        self.n_times = int(n_times)
        super().__init__(
            estimator=estimator,
            target_classes=None,
            predict_fn=predict_fn,
            params_main=params_main,
            params_inter=params_inter,
            penalty=penalty,
            link=link,
            basis=basis,
            model_terms=model_terms,
            interactions=interactions,
            split=split,
            centering=centering,
            lump=lump,
            mode=mode,
            method=method,
            fit_intercept=fit_intercept,
            encoders=encoders,
            feature_names=feature_names,
            store_train_data=store_train_data,
            verbose=verbose,
        )

    def _subsample_times(self, raw_times: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_times, dtype=float)
        if len(arr) > self.n_times:
            idx = np.linspace(0, len(arr) - 1, self.n_times, dtype=int)
            arr = arr[idx]
        return arr

    def _resolve_times(self, surv_funcs: Any = None) -> np.ndarray:
        if hasattr(self, "times_") and self.times_ is not None:
            return self.times_
        if self.times is not None:
            return np.asarray(list(self.times), dtype=float)
        if isinstance(surv_funcs, pd.DataFrame):
            return self._subsample_times(surv_funcs.index.to_numpy(dtype=float))
        if hasattr(self.estimator, "unique_times_"):
            return self._subsample_times(self.estimator.unique_times_)
        if surv_funcs is not None and len(surv_funcs) > 0 and hasattr(surv_funcs[0], "x"):
            return self._subsample_times(surv_funcs[0].x)
        raise ValueError(
            "Could not infer evaluation 'times'. Please pass 'times' explicitly to SurvMIDExplainer."
        )

    def _predict_y_estimator(self, X) -> pd.DataFrame | np.ndarray:
        if self.predict_fn is not None:
            import inspect
            sig = inspect.signature(self.predict_fn)
            pos_params = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if has_varargs or len(pos_params) >= 3:
                t_grid = self._resolve_times()
                self.times_ = t_grid
                res = self.predict_fn(self.estimator, X, t_grid)
            elif len(pos_params) == 2:
                res = self.predict_fn(self.estimator, X)
            else:
                res = self.predict_fn(X)
            if isinstance(res, pd.DataFrame):
                if not hasattr(self, "times_") or self.times_ is None:
                    try:
                        self.times_ = np.asarray([float(c) for c in res.columns], dtype=float)
                    except (TypeError, ValueError):
                        self.times_ = None
                return res
            arr = np.asarray(res, dtype=float)
            if arr.ndim == 2 and self.times is not None:
                t_grid = np.asarray(list(self.times), dtype=float)
                self.times_ = t_grid
                return pd.DataFrame(arr, columns=list(self.times))
            return arr

        if hasattr(self.estimator, "predict_survival_function"):
            surv_funcs = self.estimator.predict_survival_function(X)
            t_grid = self._resolve_times(surv_funcs)
            self.times_ = t_grid
            cols = list(self.times) if self.times is not None else list(t_grid)
            if isinstance(surv_funcs, pd.DataFrame):
                src_t = surv_funcs.index.to_numpy(dtype=float)
                S = np.column_stack([
                    np.interp(t_grid, src_t, surv_funcs[col].to_numpy(dtype=float))
                    for col in surv_funcs.columns
                ]).T
                return pd.DataFrame(S, columns=cols)
            S = np.vstack([np.asarray(fn(t_grid), dtype=float) for fn in surv_funcs])
            return pd.DataFrame(S, columns=cols)

        res = super()._predict_y_estimator(X)
        if not isinstance(res, pd.DataFrame) and res.ndim == 2 and self.times is not None:
            self.times_ = np.asarray(list(self.times), dtype=float)
            return pd.DataFrame(res, columns=list(self.times))
        return res

    def fit(self, X, y=None, sample_weight=None) -> SurvMIDExplainer:
        """Fit the surrogate MID model to survival probabilities from ``estimator``."""
        if y is None:
            if self.verbose >= 1:
                print(f"[{self.__class__.__name__}] Evaluating survival probabilities from estimator...")
            y = self._predict_y_estimator(X)
        if self.link == "auto":
            self.link = "identity"
        MIDRegressor.fit(self, X=X, y=y, sample_weight=sample_weight)
        self.estimator_ = self.estimator
        return self


class MIDImportance:
    """Term and Variable Importance.

    Parameters
    ----------
    estimator : MIDRegressor or MIDExplainer
        Fitted MID model.
    data : pandas.DataFrame or None, default=None
        Evaluation data. Uses training data if ``None``.
    measure : {'mae', 'rmse', 'variance'}, default='mae'
        Importance aggregation metric.
    by : {'term', 'variable'}, default='term'
        Aggregate by model term or by individual variable.
    target : int, default=0
        Target output index for multi-output models.
    """

    def __init__(
        self,
        estimator: MIDRegressor | MIDExplainer,
        data: pd.DataFrame | None = None,
        measure: Literal["mae", "rmse", "variance"] = "mae",
        by: Literal["term", "variable"] = "term",
        target: int = 0,
        weights: np.ndarray | None = None,
    ):
        check_is_fitted(estimator)
        if data is None:
            if estimator._train_X_ is None:
                raise ValueError("`data` must be provided when the estimator was fitted with `store_train_data=False`.")
            eval_df = estimator._train_X_
        else:
            eval_df = estimator._validate_X(data)
        if weights is not None:
            w = np.asarray(weights, dtype=float)
        elif data is None and estimator.weights_ is not None:
            w = np.asarray(estimator.weights_, dtype=float)
        else:
            w = np.ones(len(eval_df), dtype=float)
        w_sum = float(np.sum(w))
        if w_sum <= 0:
            raise ValueError("Sum of weights must be positive.")
        w = w / w_sum
        terms = estimator.terms()
        preds = pd.DataFrame(
            estimator._predict_internal(eval_df, output_type="terms", terms=terms, target=target),
            columns=terms,
            index=eval_df.index,
        )

        if by == "variable":
            xvars = list(dict.fromkeys(tag for t in terms for tag in t.split(":")))
            var_preds = pd.DataFrame(0.0, index=preds.index, columns=xvars)
            for t in terms:
                tags = t.split(":")
                for tag in tags:
                    var_preds[tag] += preds[t] / len(tags)
            preds_eval = var_preds
            orders = [1] * len(xvars)
        else:
            preds_eval = preds
            orders = [len(t.split(":")) for t in terms]

        scores = []
        for col in preds_eval.columns:
            vals = preds_eval[col].to_numpy(dtype=float)
            if measure == "rmse":
                score = float(np.sqrt(np.sum(w * (vals ** 2))))
            elif measure == "mae":
                score = float(np.sum(w * np.abs(vals)))
            elif measure == "variance":
                mu = float(np.sum(w * vals))
                score = float(np.sum(w * ((vals - mu) ** 2)))
            else:
                raise ValueError(f"Unsupported measure '{measure}'.")
            scores.append(score)

        self.importance = pd.DataFrame({
            "term": list(preds_eval.columns),
            "order": orders,
            "importance": scores,
        }).sort_values("importance", ascending=False, ignore_index=True)
        self.predictions = preds_eval
        self.measure = measure

    def terms(self) -> list[str]:
        return self.importance["term"].tolist()

    def _repr_html_(self) -> str:
        return self.importance.to_html(index=False)

    def plot(self, *args, **kwargs):
        from . import plotting
        return plotting.plot_importance(self, *args, **kwargs)

    def plotnine(self, *args, **kwargs):
        from . import plotting
        return plotting.plotnine_importance(self, *args, **kwargs)


class MIDBreakdown:
    """Prediction Breakdowns.

    Parameters
    ----------
    estimator : MIDRegressor or MIDExplainer
        Fitted MID model.
    data : pandas.DataFrame or None, default=None
        Evaluation data. Uses training data if ``None``.
    rows : int or None, default=None
        0-based row index to explain. Defaults to ``0``.
    by : {'term', 'variable'}, default='term'
        Decompose by model term or by individual variable.
    target : int, default=0
        Target output index for multi-output models.
    """

    def __init__(
        self,
        estimator: MIDRegressor | MIDExplainer,
        data: pd.DataFrame | None = None,
        rows: int | None = None,
        by: Literal["term", "variable"] = "term",
        target: int = 0,
        **kwargs,
    ):
        if rows is None and "row" in kwargs:
            rows = kwargs.pop("row")
        if kwargs:
            raise TypeError(f"Unexpected keyword argument(s): {', '.join(kwargs.keys())}")
        check_is_fitted(estimator)
        if data is None:
            if estimator._train_X_ is None:
                raise ValueError("`data` must be provided when the estimator was fitted with `store_train_data=False`.")
            src = estimator._train_X_
        else:
            src = estimator._validate_X(data)
        row_idx = 0 if rows is None else int(rows)
        one_row = src.iloc[[row_idx]].copy()

        terms = estimator.terms()
        contribs = estimator._predict_internal(one_row, output_type="terms", terms=terms, target=target)[0]

        if by == "variable":
            xvars = list(dict.fromkeys(tag for t in terms for tag in t.split(":")))
            agg = {v: 0.0 for v in xvars}
            for t, val in zip(terms, contribs):
                tags = t.split(":")
                for tag in tags:
                    agg[tag] += float(val) / len(tags)
            brk_df = pd.DataFrame({
                "term": list(agg.keys()),
                "effect": list(agg.values()),
                "order": [1] * len(agg),
            })
        else:
            brk_df = pd.DataFrame({
                "term": terms,
                "effect": contribs.astype(float),
                "order": [t.count(":") + 1 for t in terms],
            })

        brk_df = brk_df.reindex(brk_df["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)

        self.breakdown = brk_df
        self.data = one_row
        self.intercept = float(estimator.intercept_) if estimator.n_outputs_ == 1 else float(estimator.intercept_[target])
        eta = self.intercept + float(contribs.sum())
        self.prediction = float(estimator.link_.inverse(np.array([eta]))[0])

    def terms(self) -> list[str]:
        return self.breakdown["term"].tolist()

    def _repr_html_(self) -> str:
        return (
            f"<div><strong>MIDBreakdown</strong> "
            f"(intercept=<code>{self.intercept:.4g}</code>, prediction=<code>{self.prediction:.4g}</code>)</div>"
            + self.breakdown.to_html(index=False)
        )

    def plot(self, *args, **kwargs):
        from . import plotting
        return plotting.plot_breakdown(self, *args, **kwargs)

    def plotnine(self, *args, **kwargs):
        from . import plotting
        return plotting.plotnine_breakdown(self, *args, **kwargs)


class MIDConditional:
    """Conditional Expectations.

    Parameters
    ----------
    estimator : MIDRegressor or MIDExplainer
        Fitted MID model.
    variable : str
        Feature name for ICE evaluation.
    pred_type : {'response', 'link'}, default='response'
        Prediction scale.
    data : pandas.DataFrame or None, default=None
        Evaluation data. Uses training data if ``None``.
    n_points : int, default=25
        Number of grid points for numeric features.
    keep_effects : bool, default=False
        Whether to store term-level ICE contributions.
    max_obs : int or None, default=500
        Maximum number of observations to evaluate ICE curves on.
        When exceeded, observations are subsampled for speed and readability.
    target : int, default=0
        Target output index for multi-output models.
    """

    def __init__(
        self,
        estimator: MIDRegressor | MIDExplainer,
        variable: str,
        pred_type: Literal["response", "link"] = "response",
        data: pd.DataFrame | None = None,
        n_points: int = 25,
        keep_effects: bool = False,
        max_obs: int | None = 500,
        target: int = 0,
    ):
        check_is_fitted(estimator)
        if variable not in estimator.feature_names_in_:
            raise ValueError(f"Variable '{variable}' not found in fitted features.")
        if data is None:
            if estimator._train_X_ is None:
                raise ValueError("`data` must be provided when the estimator was fitted with `store_train_data=False`.")
            obs_src = estimator._train_X_.copy()
        else:
            obs_src = estimator._validate_X(data).copy()
        obs_src = obs_src.reset_index(drop=True)
        if max_obs is not None and len(obs_src) > max_obs:
            idx_sub = np.linspace(0, len(obs_src) - 1, int(max_obs), dtype=int)
            obs_src = obs_src.iloc[idx_sub].reset_index(drop=True)
        obs_src[".id"] = np.arange(len(obs_src))

        enc = estimator.main_encoders_.get(variable) or estimator.inter_encoders_.get(variable)
        if isinstance(enc, NumericEncoder):
            col_vals = obs_src[variable].to_numpy(dtype=float)
            uniq = np.unique(col_vals[~np.isnan(col_vals)])
            if len(uniq) <= n_points:
                values = uniq
            else:
                values = np.unique(np.quantile(col_vals[~np.isnan(col_vals)], np.linspace(0.0, 1.0, n_points)))
        elif isinstance(enc, FactorEncoder):
            values = np.array(enc.lvs, dtype=object)
        else:
            values = np.unique(obs_src[variable])

        obs_yhat = estimator._predict_internal(obs_src[estimator.feature_names_in_], output_type=pred_type, target=target)
        obs_df = obs_src.copy()
        obs_df["yhat"] = obs_yhat

        repeated = obs_src.loc[np.repeat(obs_src.index.to_numpy(), len(values))].reset_index(drop=True)
        repeated[variable] = np.tile(values, len(obs_src))
        con_yhat = estimator._predict_internal(repeated[estimator.feature_names_in_], output_type=pred_type, target=target)

        con_df = pd.DataFrame({
            ".id": repeated[".id"],
            variable: repeated[variable],
            "yhat": con_yhat,
        })

        self.observed_effects = None
        self.conditional_effects = None
        if keep_effects:
            rel_terms = [t for t in estimator.terms() if variable in t.split(":")]
            if rel_terms:
                obs_eff = estimator._predict_internal(
                    obs_src[estimator.feature_names_in_], output_type="terms", terms=rel_terms, target=target
                )
                con_eff = estimator._predict_internal(
                    repeated[estimator.feature_names_in_], output_type="terms", terms=rel_terms, target=target
                )
                self.observed_effects = pd.DataFrame(obs_eff, columns=rel_terms)
                self.conditional_effects = pd.DataFrame(con_eff, columns=rel_terms)

        self.variable = variable
        self.observed = obs_df
        self.conditional = con_df
        self.values = values

    def terms(self) -> list[str]:
        return list(self.observed_effects.columns) if self.observed_effects is not None else []

    def __repr__(self) -> str:
        return f"MIDConditional(variable={self.variable!r}, n_obs={len(self.observed)}, n_points={len(self.values)})"

    def _repr_html_(self) -> str:
        return self.conditional.head(20).to_html(index=False)

    def plot(self, *args, **kwargs):
        from . import plotting
        return plotting.plot_conditional(self, *args, **kwargs)

    def plotnine(self, *args, **kwargs):
        from . import plotting
        return plotting.plotnine_conditional(self, *args, **kwargs)


class MIDSensitivity:
    """Sensitivity Indices.

    Computes HOFD generalized sensitivity indices (``S = SU + SC``).

    Parameters
    ----------
    estimator : MIDRegressor or MIDExplainer
        Fitted MID model.
    data : pandas.DataFrame or None, default=None
        Evaluation data. Uses training data if ``None``.
    by : {'term', 'variable'}, default='term'
        Aggregate by model term or by individual variable.
    target : int, default=0
        Target output index for multi-output models.
    """

    def __init__(
        self,
        estimator: MIDRegressor | MIDExplainer,
        data: pd.DataFrame | None = None,
        by: Literal["term", "variable"] = "term",
        target: int = 0,
        weights: np.ndarray | None = None,
    ):
        check_is_fitted(estimator)
        if data is None:
            if estimator._train_X_ is None:
                raise ValueError("`data` must be provided when the estimator was fitted with `store_train_data=False`.")
            eval_df = estimator._train_X_
        else:
            eval_df = estimator._validate_X(data)
        if weights is not None:
            w = np.asarray(weights, dtype=float)
        elif data is None and estimator.weights_ is not None:
            w = np.asarray(estimator.weights_, dtype=float)
        else:
            w = np.ones(len(eval_df), dtype=float)
        w_sum = float(np.sum(w))
        if w_sum <= 0:
            raise ValueError("Sum of weights must be positive.")
        w = w / w_sum

        terms = estimator.terms()
        F = estimator._predict_internal(eval_df, output_type="terms", terms=terms, target=target)
        df_F = pd.DataFrame(F, columns=terms, index=eval_df.index)

        if by == "variable":
            xvars = list(dict.fromkeys(tag for t in terms for tag in t.split(":")))
            var_F = pd.DataFrame(0.0, index=df_F.index, columns=xvars)
            for t in terms:
                tags = t.split(":")
                for tag in tags:
                    var_F[tag] += df_F[t] / len(tags)
            df_eval = var_F
            orders = [1] * len(xvars)
        else:
            df_eval = df_F
            orders = [len(t.split(":")) for t in terms]

        M = df_eval.to_numpy(dtype=float)
        means = w @ M
        M_c = M - means[None, :]
        eta_c = M_c.sum(axis=1)
        total_var = float(np.sum(w * (eta_c ** 2)))

        cov = (M_c * w[:, None]).T @ M_c
        if total_var <= 0:
            su = np.zeros(M_c.shape[1], dtype=float)
            sc = np.zeros(M_c.shape[1], dtype=float)
            s = np.zeros(M_c.shape[1], dtype=float)
        else:
            var_k = np.diag(cov)
            cov_total_k = cov.sum(axis=1)
            su = var_k / total_var
            sc = (cov_total_k - var_k) / total_var
            s = cov_total_k / total_var

        sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
        denom = np.outer(sd, sd)
        corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
        np.fill_diagonal(corr, np.where(sd > 0, 1.0, 0.0))
        cols_eval = list(df_eval.columns)
        corr_df = pd.DataFrame(corr, index=cols_eval, columns=cols_eval)

        self.sensitivity = pd.DataFrame({
            "term": cols_eval,
            "order": orders,
            "structural": su,
            "correlative": sc,
            "total": s,
        }).sort_values("total", ascending=False, ignore_index=True)
        term_order = self.sensitivity["term"].tolist()
        self.correlation = corr_df.loc[term_order, term_order]
        self.total_variance = total_var

    def terms(self) -> list[str]:
        return self.sensitivity["term"].tolist()

    def _repr_html_(self) -> str:
        return self.sensitivity.to_html(index=False)

    def plot(self, *args, **kwargs):
        from . import plotting
        return plotting.plot_sensitivity(self, *args, **kwargs)

    def plotnine(self, *args, **kwargs):
        from . import plotting
        return plotting.plotnine_sensitivity(self, *args, **kwargs)


class MIDList(Sequence):
    """Collection container for multiple MID objects.

    Parameters
    ----------
    items : sequence or dict
        MID models or post-hoc evaluation objects to bundle.
    labels : list of str or None, default=None
        Optional labels when ``items`` is a sequence.
    """

    def __init__(self, items: Sequence[Any] | dict[str, Any], labels: list[str] | None = None):
        if isinstance(items, dict):
            self.labels = [str(k) for k in items.keys()]
            self.items = list(items.values())
        else:
            self.items = list(items)
            if labels is not None:
                if len(labels) != len(self.items):
                    raise ValueError("Length of 'labels' must match number of items.")
                self.labels = [str(l) for l in labels]
            else:
                self.labels = [f"model_{i}" for i in range(len(self.items))]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key):
        if isinstance(key, str):
            idx = self.labels.index(key)
            return self.items[idx]
        if isinstance(key, slice):
            return MIDList(self.items[key], labels=self.labels[key])
        if isinstance(key, (list, np.ndarray)):
            return MIDList([self.items[i] for i in key], labels=[self.labels[i] for i in key])
        return self.items[key]

    def __iter__(self):
        return iter(self.items)

    def keys(self) -> list[str]:
        return list(self.labels)

    def predict(self, X) -> dict[str, np.ndarray]:
        return {lbl: item.predict(X) for lbl, item in zip(self.labels, self.items)}

    def importance(self, **kwargs) -> MIDList:
        return MIDList([item.importance(**kwargs) for item in self.items], labels=self.labels)

    def breakdown(self, **kwargs) -> MIDList:
        return MIDList([item.breakdown(**kwargs) for item in self.items], labels=self.labels)

    def conditional(self, variable: str, **kwargs) -> MIDList:
        return MIDList([item.conditional(variable, **kwargs) for item in self.items], labels=self.labels)

    def sensitivity(self, **kwargs) -> MIDList:
        return MIDList([item.sensitivity(**kwargs) for item in self.items], labels=self.labels)

    def summary(self) -> str:
        return "\n".join(
            f"[{lbl}] {item.summary()}" if hasattr(item, "summary") else f"[{lbl}] {repr(item)}"
            for lbl, item in zip(self.labels, self.items)
        )

    def __repr__(self) -> str:
        inner_type = type(self.items[0]).__name__ if self.items else "empty"
        return f"MIDList(n={len(self.items)}, type='{inner_type}', labels={self.labels})"

    def plot(self, *args, **kwargs):
        from . import plotting
        return plotting.plot_midlist(self, *args, **kwargs)

    def plotnine(self, *args, **kwargs):
        from . import plotting
        return plotting.plotnine_midlist(self, *args, **kwargs)
