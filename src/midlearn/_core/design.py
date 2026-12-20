# src/midlearn/_core/design.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import numpy as np

from .encoding import NumericEncoder, FactorEncoder

Encoder = NumericEncoder | FactorEncoder


def _row_kronecker(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Row-wise Kronecker (Khatri-Rao) product of (n, m1) and (n, m2) -> (n, m1 * m2)."""
    return (A[:, :, None] * B[:, None, :]).reshape(A.shape[0], A.shape[1] * B.shape[1])


def _weighted_diff_penalty_1d(
    delt: np.ndarray,
    is_smooth: bool,
    penalize_edges: bool = False,
    nil: float = 1e-7,
) -> np.ndarray:
    """Build midr-compatible density-weighted 1D smoothing penalty P = R^T R."""
    m = len(delt)
    if m <= 1 or not is_smooth:
        return np.zeros((m, m), dtype=float)
    obs = delt > nil
    min_neighbors = 1 if penalize_edges else 2
    rows = []
    for j in range(m):
        if not obs[j]:
            continue
        nbrs = [nb for nb in (j - 1, j + 1) if 0 <= nb < m and obs[nb]]
        if len(nbrs) < min_neighbors:
            continue
        scale = float(np.sqrt(delt[j]))
        row = np.zeros(m, dtype=float)
        row[j] = len(nbrs) * scale
        for nb in nbrs:
            row[nb] = -scale
        rows.append(row)
    if not rows:
        return np.zeros((m, m), dtype=float)
    R = np.vstack(rows)
    return R.T @ R


def _weighted_diff_penalty_2d(
    delt: np.ndarray,
    m1: int,
    m2: int,
    s1: bool,
    s2: bool,
    penalize_edges: bool = False,
    nil: float = 1e-7,
) -> np.ndarray:
    """Build midr-compatible density-weighted 2D smoothing penalty P = R^T R."""
    p = m1 * m2
    if not (s1 or s2) or p == 0:
        return np.zeros((p, p), dtype=float)
    obs = delt > nil
    min_neighbors = 1 if penalize_edges else 2
    rows = []
    for a in range(m1):
        for b in range(m2):
            idx = a * m2 + b
            if not obs[idx]:
                continue
            scale = float(np.sqrt(delt[idx]))
            if s1:
                nbrs1 = [na * m2 + b for na in (a - 1, a + 1) if 0 <= na < m1 and obs[na * m2 + b]]
                if len(nbrs1) >= min_neighbors:
                    row = np.zeros(p, dtype=float)
                    row[idx] = len(nbrs1) * scale
                    for nb in nbrs1:
                        row[nb] = -scale
                    rows.append(row)
            if s2:
                nbrs2 = [a * m2 + nb for nb in (b - 1, b + 1) if 0 <= nb < m2 and obs[a * m2 + nb]]
                if len(nbrs2) >= min_neighbors:
                    row = np.zeros(p, dtype=float)
                    row[idx] = len(nbrs2) * scale
                    for nb in nbrs2:
                        row[nb] = -scale
                    rows.append(row)
    if not rows:
        return np.zeros((p, p), dtype=float)
    R = np.vstack(rows)
    return R.T @ R


@dataclass
class DesignBlock:
    term: str
    X: np.ndarray
    C: np.ndarray  # centering constraint matrix (r, p_block)
    P: np.ndarray  # smoothing penalty matrix (p_block, p_block)
    grid_shape: tuple[int, ...] = ()
    smooth_axes: tuple[bool, ...] = ()


def build_term_matrix(
    term: str,
    X_df,
    main_encoders: dict[str, Encoder],
    inter_encoders: dict[str, Encoder],
) -> np.ndarray:
    tags = term.split(":")
    if len(tags) == 1:
        enc = main_encoders[tags[0]]
        return enc.encode_matrix(X_df[tags[0]])
    enc1 = inter_encoders[tags[0]]
    enc2 = inter_encoders[tags[1]]
    B1 = enc1.encode_matrix(X_df[tags[0]])
    B2 = enc2.encode_matrix(X_df[tags[1]])
    return _row_kronecker(B1, B2)


def build_design_blocks(
    terms: list[str],
    X_df,
    weights: np.ndarray,
    main_encoders: dict[str, Encoder],
    inter_encoders: dict[str, Encoder],
    centering: Literal["orthogonal", "nodal"] = "orthogonal",
    penalize_edges: bool = False,
    nil: float = 1e-7,
) -> list[DesignBlock]:
    w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        raise ValueError("Sum of sample weights must be positive.")

    blocks: list[DesignBlock] = []
    for term in terms:
        tags = term.split(":")
        if len(tags) == 1:
            enc = main_encoders[tags[0]]
            B = enc.encode_matrix(X_df[tags[0]])
            # Weighted mean-zero constraint: w^T B beta = 0
            c = (B.T @ w) / w_sum
            C = c.reshape(1, -1)
            is_smooth = isinstance(enc, NumericEncoder) or (
                isinstance(enc, FactorEncoder) and enc.ordered
            )
            w_norm = w / float(np.mean(w))
            delt = B.T @ w_norm
            P = _weighted_diff_penalty_1d(delt, is_smooth, penalize_edges=penalize_edges, nil=nil)
            blocks.append(DesignBlock(term=term, X=B, C=C, P=P, grid_shape=(enc.n_params,), smooth_axes=(is_smooth,)))
        else:
            enc1 = inter_encoders[tags[0]]
            enc2 = inter_encoders[tags[1]]
            B1 = enc1.encode_matrix(X_df[tags[0]])
            B2 = enc2.encode_matrix(X_df[tags[1]])
            B12 = _row_kronecker(B1, B2)
            m1, m2 = enc1.n_params, enc2.n_params

            if centering == "orthogonal":
                # Sample-level orthogonality to parent main-effect basis spaces (and intercept):
                # B1^T diag(w) B12 beta12 = 0 and B2^T diag(w) B12 beta12 = 0
                wB12 = B12 * w[:, None]
                C1 = (B1.T @ wB12) / w_sum
                C2 = (B2.T @ wB12) / w_sum
                C = np.vstack([C1, C2])
            elif centering == "nodal":
                # Nodal slice marginal constraints
                W12 = (B1.T @ (B2 * w[:, None])) / w_sum  # (m1, m2)
                rows_c = []
                for a in range(m1):
                    row = np.zeros((m1, m2), dtype=float)
                    row[a, :] = W12[a, :]
                    rows_c.append(row.ravel())
                for b in range(m2):
                    row = np.zeros((m1, m2), dtype=float)
                    row[:, b] = W12[:, b]
                    rows_c.append(row.ravel())
                C = np.vstack(rows_c)
            else:
                raise ValueError(f"Unsupported centering '{centering}'. Use 'orthogonal' or 'nodal'.")

            s1 = isinstance(enc1, NumericEncoder) or (isinstance(enc1, FactorEncoder) and enc1.ordered)
            s2 = isinstance(enc2, NumericEncoder) or (isinstance(enc2, FactorEncoder) and enc2.ordered)
            w_norm = w / float(np.mean(w))
            delt = B12.T @ w_norm
            P = _weighted_diff_penalty_2d(delt, m1, m2, s1, s2, penalize_edges=penalize_edges, nil=nil)
            blocks.append(DesignBlock(term=term, X=B12, C=C, P=P, grid_shape=(m1, m2), smooth_axes=(s1, s2)))

    return blocks
