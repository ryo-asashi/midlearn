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


def _diff_penalty_1d(m: int, is_numeric_or_ordered: bool) -> np.ndarray:
    """Build 1D smoothing penalty matrix P = D^T D of shape (m, m)."""
    if m <= 1 or not is_numeric_or_ordered:
        return np.zeros((m, m), dtype=float)
    if m == 2:
        D = np.array([[-1.0, 1.0]], dtype=float)
    else:
        D = np.diff(np.eye(m, dtype=float), n=2, axis=0)
    return D.T @ D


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
            P = _diff_penalty_1d(enc.n_params, is_smooth)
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
            P1 = _diff_penalty_1d(m1, s1)
            P2 = _diff_penalty_1d(m2, s2)
            P = np.kron(P1, np.eye(m2)) + np.kron(np.eye(m1), P2)
            blocks.append(DesignBlock(term=term, X=B12, C=C, P=P, grid_shape=(m1, m2), smooth_axes=(s1, s2)))

    return blocks
