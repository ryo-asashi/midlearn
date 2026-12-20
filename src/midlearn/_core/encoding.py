# src/midlearn/_core/encoding.py

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal
import numpy as np
import pandas as pd


def _dedup_sorted(vals: np.ndarray, tol: float) -> np.ndarray:
    if len(vals) <= 1:
        return vals
    kept = [float(vals[0])]
    for v in vals[1:]:
        if float(v) - kept[-1] > tol:
            kept.append(float(v))
    if len(kept) > 1:
        kept[-1] = float(vals[-1])
    return np.asarray(kept, dtype=float)


def _is_numeric_series(s: pd.Series) -> bool:
    return (
        pd.api.types.is_numeric_dtype(s)
        and not pd.api.types.is_bool_dtype(s)
        and not isinstance(s.dtype, pd.CategoricalDtype)
    )


@dataclass
class NumericEncoder:
    """Encoder for numeric features using piecewise-linear or step-constant bases.

    Parameters
    ----------
    name : str
        Feature name.
    basis : {'linear', 'constant'}
        Basis function type (``'linear'`` for piecewise-linear interpolation
        between knots; ``'constant'`` for step-function binning).
    knots : numpy.ndarray
        Knot locations (for ``'linear'``) or bin midpoints (for ``'constant'``).
    breaks : numpy.ndarray
        Bin edge breakpoints for ``'constant'``, or knot locations for ``'linear'``.
    frame : pandas.DataFrame
        Reference evaluation grid with the feature column and level indices.
    """

    name: str
    basis: Literal["linear", "constant"]
    knots: np.ndarray  # knots (linear) or bin midpoints (constant)
    breaks: np.ndarray  # bin edges for constant; same as knots for linear
    frame: pd.DataFrame
    type: str = field(init=False)

    def __post_init__(self) -> None:
        if self.basis not in ("linear", "constant"):
            raise ValueError(f"basis must be 'linear' or 'constant', got {self.basis!r}.")
        self.type = self.basis

    @property
    def n_params(self) -> int:
        return len(self.knots)

    @property
    def bounds(self) -> tuple[float, float]:
        if self.basis == "linear":
            return (float(self.knots[0]), float(self.knots[-1]))
        return (float(self.breaks[0]), float(self.breaks[-1]))

    def transform(self, x: pd.Series | np.ndarray, lumped: bool = True) -> np.ndarray:
        return np.asarray(x, dtype=float)

    def encode_matrix(self, x: pd.Series | pd.IntervalIndex | np.ndarray) -> np.ndarray:
        if isinstance(x, pd.IntervalIndex):
            arr = x.mid.to_numpy(dtype=float)
        elif isinstance(x, pd.Series) and isinstance(x.dtype, pd.IntervalDtype):
            arr = x.array.mid.to_numpy(dtype=float)
        else:
            arr = np.asarray(x, dtype=float)
        n = len(arr)
        m = self.n_params
        B = np.zeros((n, m), dtype=float)
        valid = ~np.isnan(arr)
        if not np.any(valid):
            return B
        arr_v = arr[valid]
        rows = np.flatnonzero(valid)

        if m == 1:
            B[rows, 0] = 1.0
            return B

        if self.basis == "linear":
            idx = np.clip(np.searchsorted(self.knots, arr_v, side="right") - 1, 0, m - 2)
            t0 = self.knots[idx]
            t1 = self.knots[idx + 1]
            denom = np.where(t1 > t0, t1 - t0, 1.0)
            w1 = np.clip((arr_v - t0) / denom, 0.0, 1.0)
            w0 = 1.0 - w1
            B[rows, idx] = w0
            B[rows, idx + 1] += w1
        else:
            # Step function: m bins defined by breaks of length m + 1
            inner_breaks = self.breaks[1:-1]
            idx = np.clip(np.searchsorted(inner_breaks, arr_v, side="right"), 0, m - 1)
            B[rows, idx] = 1.0
        return B


@dataclass
class FactorEncoder:
    """Encoder for categorical, string, and boolean features.

    Parameters
    ----------
    name : str
        Feature name.
    olvs : list of str
        Original factor levels observed in the training data.
    lvs : list of str
        Encoded factor levels after optional lumping.
    mapping : dict of {str: str}
        Mapping from original levels (``olvs``) to encoded levels (``lvs``).
    ordered : bool
        Whether the categorical feature is ordered.
    frame : pandas.DataFrame
        Reference evaluation grid with the categorical levels and indices.
    """

    name: str
    olvs: list[str]
    lvs: list[str]
    mapping: dict[str, str]
    ordered: bool
    frame: pd.DataFrame
    type: str = "factor"

    @property
    def n_params(self) -> int:
        return len(self.lvs)

    def transform(self, x: pd.Series | np.ndarray, lumped: bool = True) -> pd.Categorical:
        s_raw = pd.Series(x)
        is_na = s_raw.isna().to_numpy()
        s = s_raw.astype(str)
        if lumped:
            mapped = [
                np.nan if na else self.mapping.get(v, np.nan)
                for v, na in zip(s, is_na)
            ]
            return pd.Categorical(mapped, categories=self.lvs, ordered=self.ordered)
        vals = [np.nan if na else v for v, na in zip(s, is_na)]
        return pd.Categorical(vals, categories=self.olvs, ordered=self.ordered)

    def encode_matrix(self, x: pd.Series | np.ndarray) -> np.ndarray:
        s_raw = pd.Series(x)
        is_na = s_raw.isna().to_numpy()
        s = s_raw.astype(str)
        n = len(s)
        m = self.n_params
        lv_to_idx = {lv: i for i, lv in enumerate(self.lvs)}
        B = np.zeros((n, m), dtype=float)
        for i, (val, na) in enumerate(zip(s, is_na)):
            if na:
                continue
            mapped = self.mapping.get(val)
            if mapped is not None and mapped in lv_to_idx:
                B[i, lv_to_idx[mapped]] = 1.0
        return B


def make_encoder(
    x: pd.Series,
    name: str,
    k: int | None = None,
    basis: Literal["linear", "constant"] = "linear",
    split: Literal["quantile", "uniform"] = "quantile",
    lump: Literal["none", "rank", "order", "auto"] = "none",
    others: str = "others",
    sep: str = ">",
    weights: np.ndarray | None = None,
) -> NumericEncoder | FactorEncoder:
    """Create a :class:`NumericEncoder` or :class:`FactorEncoder` from a data series.

    Parameters
    ----------
    x : pandas.Series
        Input feature column.
    name : str
        Feature name.
    k : int or None, default=None
        Maximum number of knots, bins, or factor levels. Defaults to 25 for
        linear numeric bases and 10 for constant numeric bases.
    basis : {'linear', 'constant'}, default='linear'
        Basis function type for numeric features.
    split : {'quantile', 'uniform'}, default='quantile'
        Knot or breakpoint placement strategy for numeric features.
    lump : {'none', 'rank', 'order', 'auto'}, default='none'
        Level-lumping strategy for categorical features when ``len(levels) > k``.
    others : str, default='others'
        Label for lumped infrequent levels when ``lump='rank'``.
    sep : str, default='>'
        Separator used to join merged adjacent levels when ``lump='order'``.
    weights : numpy.ndarray or None, default=None
        Optional observation weights used for weighted quantiles or level counts.

    Returns
    -------
    NumericEncoder or FactorEncoder
        Configured feature encoder.
    """
    if _is_numeric_series(x):
        arr = np.asarray(x, dtype=float)
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            raise ValueError(f"Feature '{name}' contains no finite values.")
        raw_uniq = np.unique(valid)
        span = max(1.0, float(raw_uniq[-1] - raw_uniq[0]))
        uniq = _dedup_sorted(raw_uniq, tol=1e-10 * span)
        xmin, xmax = float(uniq[0]), float(uniq[-1])

        if basis == "linear":
            k_eff = 25 if k is None else max(2, int(k))
            if len(uniq) <= k_eff:
                knots = uniq
            elif split == "quantile":
                knots = _dedup_sorted(np.unique(np.quantile(valid, np.linspace(0.0, 1.0, k_eff))), tol=1e-10 * span)
            else:
                knots = np.linspace(xmin, xmax, k_eff)
            breaks = knots
            frame = pd.DataFrame({
                name: knots,
                f"{name}_levels": np.arange(1, len(knots) + 1),
            })
            return NumericEncoder(
                name=name,
                basis="linear",
                knots=knots,
                breaks=breaks,
                frame=frame,
            )
        else:
            k_eff = 10 if k is None else max(1, int(k))
            if len(uniq) <= k_eff:
                if len(uniq) == 1:
                    breaks = np.array([xmin - 0.5, xmax + 0.5])
                else:
                    mids = 0.5 * (uniq[:-1] + uniq[1:])
                    breaks = np.concatenate([[xmin - 1e-9], mids, [xmax + 1e-9]])
                knots = uniq
            else:
                if split == "quantile":
                    breaks = _dedup_sorted(np.unique(np.quantile(valid, np.linspace(0.0, 1.0, k_eff + 1))), tol=1e-10 * span)
                else:
                    breaks = np.linspace(xmin, xmax, k_eff + 1)
                if len(breaks) < 2:
                    breaks = np.array([xmin - 0.5, xmax + 0.5])
                knots = 0.5 * (breaks[:-1] + breaks[1:])
            frame = pd.DataFrame({
                name: pd.IntervalIndex.from_breaks(breaks, closed="right"),
                f"{name}_levels": np.arange(1, len(knots) + 1),
            })
            return NumericEncoder(
                name=name,
                basis="constant",
                knots=knots,
                breaks=breaks,
                frame=frame,
            )

    # Categorical / boolean / string
    if isinstance(x.dtype, pd.CategoricalDtype):
        ordered = bool(x.cat.ordered)
        olvs = [str(c) for c in x.cat.categories]
    elif pd.api.types.is_bool_dtype(x):
        ordered = False
        olvs = ["False", "True"]
    else:
        ordered = False
        olvs = list(dict.fromkeys(x.dropna().astype(str).tolist()))

    is_na = x.isna().to_numpy()
    s_str = x.astype(str)
    w = np.ones(len(s_str), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    counts: dict[str, float] = {lv: 0.0 for lv in olvs}
    for val, wi, na in zip(s_str, w, is_na):
        if not na and val in counts:
            counts[val] += float(wi)

    lump_mode = lump
    if lump_mode == "auto":
        lump_mode = "order" if ordered else "rank"

    lvs = list(olvs)
    mapping = {lv: lv for lv in olvs}

    if k is not None and k >= 1 and len(olvs) > k and lump_mode != "none":
        if lump_mode == "rank":
            ranked = sorted(olvs, key=lambda lv: (-counts[lv], olvs.index(lv)))
            keep = ranked[: max(1, k - 1)]
            keep_set = set(keep)
            lvs = [lv for lv in olvs if lv in keep_set] + [others]
            mapping = {lv: (lv if lv in keep_set else others) for lv in olvs}
        elif lump_mode == "order":
            groups: list[list[str]] = [[lv] for lv in olvs]
            grp_counts: list[float] = [counts[lv] for lv in olvs]
            while len(groups) > k:
                pair_sums = [grp_counts[i] + grp_counts[i + 1] for i in range(len(groups) - 1)]
                idx = int(np.argmin(pair_sums))
                merged = groups[idx] + groups[idx + 1]
                groups[idx : idx + 2] = [merged]
                grp_counts[idx : idx + 2] = [pair_sums[idx]]
            lvs = []
            mapping = {}
            for g in groups:
                label = g[0] if len(g) == 1 else f"{g[0]}{sep}{g[-1]}"
                lvs.append(label)
                for lv in g:
                    mapping[lv] = label

    frame = pd.DataFrame({
        name: pd.Categorical(lvs, categories=lvs, ordered=ordered),
        f"{name}_levels": np.arange(1, len(lvs) + 1),
    })
    return FactorEncoder(
        name=name,
        olvs=olvs,
        lvs=lvs,
        mapping=mapping,
        ordered=ordered,
        frame=frame,
    )


def resolve_encoder_spec(
    spec,
    x: pd.Series,
    name: str,
    basis: Literal["linear", "constant"] = "linear",
) -> NumericEncoder | FactorEncoder:
    """Resolve an encoder object or 1D sequence of knots/breaks/levels into an encoder."""
    if isinstance(spec, (NumericEncoder, FactorEncoder)):
        return spec

    if _is_numeric_series(x):
        arr = np.asarray(spec, dtype=float).ravel()
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            raise ValueError(f"Encoder specification for feature '{name}' contains no finite values.")
        uniq = np.unique(valid)
        if basis == "linear":
            knots = uniq.astype(float)
            breaks = knots
            frame = pd.DataFrame({
                name: knots,
                f"{name}_levels": np.arange(1, len(knots) + 1),
            })
            return NumericEncoder(name=name, basis="linear", knots=knots, breaks=breaks, frame=frame)
        # constant (step) basis: spec supplies bin edge breakpoints
        if len(uniq) < 2:
            breaks = np.array([float(uniq[0]) - 0.5, float(uniq[0]) + 0.5], dtype=float)
        else:
            breaks = uniq.astype(float)
        knots = 0.5 * (breaks[:-1] + breaks[1:])
        frame = pd.DataFrame({
            name: pd.IntervalIndex.from_breaks(breaks, closed="right"),
            f"{name}_levels": np.arange(1, len(knots) + 1),
        })
        return NumericEncoder(name=name, basis="constant", knots=knots, breaks=breaks, frame=frame)

    # Categorical / string / boolean
    lvs = list(dict.fromkeys(str(v) for v in spec))
    if len(lvs) == 0:
        raise ValueError(f"Encoder specification for categorical feature '{name}' is empty.")
    mapping = {lv: lv for lv in lvs}
    frame = pd.DataFrame({
        name: pd.Categorical(lvs, categories=lvs, ordered=False),
        f"{name}_levels": np.arange(1, len(lvs) + 1),
    })
    return FactorEncoder(
        name=name,
        olvs=list(lvs),
        lvs=lvs,
        mapping=mapping,
        ordered=False,
        frame=frame,
    )
