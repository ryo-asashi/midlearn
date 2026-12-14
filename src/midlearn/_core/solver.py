# src/midlearn/_core/solver.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy import linalg

from .design import DesignBlock


@dataclass
class SolverResult:
    intercept: float | np.ndarray
    coefs: dict[str, np.ndarray]


def _null_space_basis(C: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return orthonormal basis Z for ker(C) such that C @ Z = 0."""
    if C.size == 0:
        return np.eye(C.shape[1], dtype=float)
    _, s, Vt = linalg.svd(C, full_matrices=True)
    rank = int(np.sum(s > max(tol, tol * s[0] if len(s) else 0.0)))
    return Vt[rank:].T


def _solve_normal_or_ls(
    X: np.ndarray,
    y_2d: np.ndarray,
    weights: np.ndarray,
    P: np.ndarray,
    C: np.ndarray | None,
    penalty: float,
    centering_penalty: float,
    method: Literal["auto", "cholesky", "qr", "svd"],
) -> np.ndarray:
    n, d = y_2d.shape
    w = np.asarray(weights, dtype=float)
    w_mean = float(np.mean(w))
    w_norm = w / w_mean if w_mean > 0 else w

    if method in ("auto", "cholesky"):
        Xw = X * w_norm[:, None]
        A = X.T @ Xw
        if penalty > 0 and P.size > 0:
            A = A + penalty * P
        if C is not None and C.size > 0:
            A = A + (centering_penalty * n) * (C.T @ C)
        rhs = Xw.T @ y_2d
        try:
            c_fac, lower = linalg.cho_factor(A, check_finite=False)
            return linalg.cho_solve((c_fac, lower), rhs, check_finite=False)
        except linalg.LinAlgError:
            if method == "cholesky":
                pass

    # QR or SVD via stacked least squares
    sqrt_w = np.sqrt(w_norm)
    X_stack = [X * sqrt_w[:, None]]
    y_stack = [y_2d * sqrt_w[:, None]]

    if penalty > 0 and P.size > 0:
        eigvals, eigvecs = linalg.eigh(P)
        pos = eigvals > 1e-12
        if np.any(pos):
            R_P = (eigvecs[:, pos] * np.sqrt(penalty * eigvals[pos])).T
            X_stack.append(R_P)
            y_stack.append(np.zeros((R_P.shape[0], d), dtype=float))

    if C is not None and C.size > 0:
        X_stack.append(np.sqrt(centering_penalty * n) * C)
        y_stack.append(np.zeros((C.shape[0], d), dtype=float))

    X_aug = np.vstack(X_stack)
    y_aug = np.vstack(y_stack)
    driver = "gelsy" if method == "qr" else "gelsd"
    coef, _, _, _ = linalg.lstsq(X_aug, y_aug, lapack_driver=driver, check_finite=False)
    return coef


def _graph_laplacian_1d(m: int) -> np.ndarray:
    L = np.zeros((m, m), dtype=float)
    if m <= 1:
        return L
    idx = np.arange(m - 1)
    L[idx, idx + 1] = -1.0
    L[idx + 1, idx] = -1.0
    np.fill_diagonal(L, -np.sum(L, axis=1))
    return L


def _laplacian_smooth_unobserved(
    blocks: list[DesignBlock],
    coefs: dict[str, np.ndarray],
    weights: np.ndarray,
    tol: float = 1e-12,
) -> None:
    """Interpolate unobserved knots/cells via discrete graph Laplacian (Dirichlet BVP)."""
    w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return

    for b in blocks:
        beta = coefs[b.term]
        was_1d = beta.ndim == 1
        beta_2d = beta[:, None] if was_1d else beta
        col_w = b.X.T @ w
        obs = col_w > (tol * w_sum)
        if np.all(obs) or not np.any(obs):
            continue

        shape = b.grid_shape
        smooth = b.smooth_axes
        if len(shape) == 1:
            if not smooth[0]:
                continue
            L = _graph_laplacian_1d(shape[0])
        elif len(shape) == 2:
            m1, m2 = shape
            s1, s2 = smooth
            if not (s1 or s2):
                continue
            L1 = _graph_laplacian_1d(m1) if s1 else np.zeros((m1, m1), dtype=float)
            L2 = _graph_laplacian_1d(m2) if s2 else np.zeros((m2, m2), dtype=float)
            L = np.kron(L1, np.eye(m2)) + np.kron(np.eye(m1), L2)
        else:
            continue

        # Solve connected components containing at least one observed node
        p = L.shape[0]
        visited = np.zeros(p, dtype=bool)
        for start in range(p):
            if visited[start]:
                continue
            comp = []
            stack = [start]
            visited[start] = True
            while stack:
                node = stack.pop()
                comp.append(node)
                nbrs = np.flatnonzero(L[node] < 0)
                for nb in nbrs:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(int(nb))
            comp_arr = np.asarray(comp, dtype=int)
            c_obs = comp_arr[obs[comp_arr]]
            c_unobs = comp_arr[~obs[comp_arr]]
            if len(c_obs) == 0 or len(c_unobs) == 0:
                continue
            L_uu = L[np.ix_(c_unobs, c_unobs)]
            L_uo = L[np.ix_(c_unobs, c_obs)]
            try:
                beta_2d[c_unobs, :] = linalg.solve(L_uu, -L_uo @ beta_2d[c_obs, :], assume_a="pos")
            except linalg.LinAlgError:
                pass

        coefs[b.term] = beta_2d[:, 0].copy() if was_1d else beta_2d


def solve_system(
    blocks: list[DesignBlock],
    y: np.ndarray,
    weights: np.ndarray,
    penalty: float = 0.0,
    mode: int = 1,
    method: Literal["auto", "cholesky", "qr", "svd"] = "auto",
    centering_penalty: float = 1e6,
    nil: float = 1e-7,
) -> SolverResult:
    y_arr = np.asarray(y, dtype=float)
    is_1d = y_arr.ndim == 1
    y_2d = y_arr[:, None] if is_1d else y_arr
    if y_2d.ndim != 2:
        raise ValueError(f"Expected 1D or 2D y, got shape {y_arr.shape}.")

    n = y_2d.shape[0]
    ones = np.ones((n, 1), dtype=float)

    if mode == 1:
        X_parts = [ones] + [b.X for b in blocks]
        X_full = np.hstack(X_parts)
        p_total = X_full.shape[1]

        P_full = np.zeros((p_total, p_total), dtype=float)
        C_rows = []
        offset = 1
        for b in blocks:
            m = b.X.shape[1]
            P_full[offset : offset + m, offset : offset + m] = b.P
            if b.C.size > 0:
                C_block = np.zeros((b.C.shape[0], p_total), dtype=float)
                C_block[:, offset : offset + m] = b.C
                C_rows.append(C_block)
            offset += m

        C_full = np.vstack(C_rows) if C_rows else None
        beta = _solve_normal_or_ls(
            X=X_full,
            y_2d=y_2d,
            weights=weights,
            P=P_full,
            C=C_full,
            penalty=penalty,
            centering_penalty=centering_penalty,
            method=method,
        )
        beta = np.where(np.abs(beta) < nil, 0.0, beta)
        intercept: float | np.ndarray = float(beta[0, 0]) if is_1d else beta[0, :].copy()
        coefs: dict[str, np.ndarray] = {}
        offset = 1
        for b in blocks:
            m = b.X.shape[1]
            coefs[b.term] = beta[offset : offset + m, 0].copy() if is_1d else beta[offset : offset + m, :].copy()
            offset += m
        _laplacian_smooth_unobserved(blocks, coefs, weights)
        return SolverResult(intercept=intercept, coefs=coefs)

    elif mode == 2:
        Z_list: list[np.ndarray] = []
        X_red_parts = [ones]
        P_red_blocks: list[np.ndarray] = []
        for b in blocks:
            Z = _null_space_basis(b.C)
            Z_list.append(Z)
            if Z.shape[1] > 0:
                X_red_parts.append(b.X @ Z)
                P_red_blocks.append(Z.T @ b.P @ Z)
            else:
                P_red_blocks.append(np.zeros((0, 0), dtype=float))

        X_red = np.hstack(X_red_parts)
        p_red = X_red.shape[1]
        P_red = np.zeros((p_red, p_red), dtype=float)
        offset = 1
        for P_b in P_red_blocks:
            r = P_b.shape[0]
            if r > 0:
                P_red[offset : offset + r, offset : offset + r] = P_b
                offset += r

        theta = _solve_normal_or_ls(
            X=X_red,
            y_2d=y_2d,
            weights=weights,
            P=P_red,
            C=None,
            penalty=penalty,
            centering_penalty=0.0,
            method=method,
        )
        theta = np.where(np.abs(theta) < nil, 0.0, theta)
        intercept = float(theta[0, 0]) if is_1d else theta[0, :].copy()
        coefs = {}
        offset = 1
        for b, Z in zip(blocks, Z_list):
            r = Z.shape[1]
            if r > 0:
                beta_b = Z @ theta[offset : offset + r, :]
                beta_b = np.where(np.abs(beta_b) < nil, 0.0, beta_b)
                coefs[b.term] = beta_b[:, 0].copy() if is_1d else beta_b
                offset += r
            else:
                coefs[b.term] = np.zeros(b.X.shape[1], dtype=float) if is_1d else np.zeros((b.X.shape[1], y_2d.shape[1]), dtype=float)
        _laplacian_smooth_unobserved(blocks, coefs, weights)
        return SolverResult(intercept=intercept, coefs=coefs)

    else:
        raise ValueError(f"Unsupported mode '{mode}'. Use 1 (penalty) or 2 (nullspace reduction).")
