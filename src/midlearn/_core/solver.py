# src/midlearn/_core/solver.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy import linalg

from .design import DesignBlock

SolverMethod = Literal["cholesky", "svd", "qr"]


@dataclass
class SolverResult:
    intercept: float | np.ndarray
    coefs: dict[str, np.ndarray]
    method_used: str = ""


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
    R: np.ndarray | None,
    C: np.ndarray | None,
    penalty: float,
    centering_penalty: float,
    method: SolverMethod,
    nil: float = 1e-7,
    prune_unobserved: bool = True,
    has_intercept_col: bool = True,
) -> tuple[np.ndarray, str]:
    if method not in ("cholesky", "svd", "qr"):
        raise ValueError(f"Unsupported method={method!r}. Use 'cholesky', 'svd', or 'qr'.")

    n, d = y_2d.shape
    p = X.shape[1]
    w = np.asarray(weights, dtype=float)
    w_mean = float(np.mean(w))
    w_norm = w / w_mean if w_mean > 0 else w

    if prune_unobserved:
        col_w = X.T @ w_norm
        active = col_w > nil
        if has_intercept_col and p > 0:
            active[0] = True  # always keep intercept column
    else:
        active = np.ones(p, dtype=bool)
    if not np.any(active):
        return np.zeros((p, d), dtype=float), method
    all_active = bool(np.all(active))

    if all_active:
        X_a, R_a, C_a = X, R, C
    else:
        idx_a = np.flatnonzero(active)
        X_a = X[:, idx_a]
        R_a = R[:, idx_a] if (R is not None and R.size > 0) else R
        C_a = C[:, idx_a] if (C is not None and C.size > 0) else C

    def _expand(coef_a: np.ndarray) -> np.ndarray:
        if all_active:
            return coef_a
        full = np.zeros((p, d), dtype=float)
        full[idx_a, :] = coef_a
        return full

    if method == "cholesky":
        Xw = X_a * w_norm[:, None]
        A = X_a.T @ Xw
        if penalty > 0 and R_a is not None and R_a.size > 0:
            A = A + penalty * (R_a.T @ R_a)
        if C_a is not None and C_a.size > 0:
            A = A + (centering_penalty * (n * n)) * (C_a.T @ C_a)
        rhs = Xw.T @ y_2d
        try:
            c_fac, lower = linalg.cho_factor(A, check_finite=False)
            coef_a = linalg.cho_solve((c_fac, lower), rhs, check_finite=False)
            return _expand(coef_a), "cholesky"
        except linalg.LinAlgError as exc:
            raise ValueError(
                "Cholesky factorization failed because the normal-equations matrix "
                "is not positive definite (e.g., collinearity, unsmoothed categorical terms, "
                "or conditioning limits with large n and centering_penalty). "
                "Please retry with penalty > 0 (to keep fast Cholesky), or switch to method='svd' or method='qr'."
            ) from exc

    # Stacked least squares for 'qr' (gelsy) and 'svd' (gelsd) — no eigh needed.
    sqrt_w = np.sqrt(w_norm)
    X_stack = [X_a * sqrt_w[:, None]]
    y_stack = [y_2d * sqrt_w[:, None]]

    if penalty > 0 and R_a is not None and R_a.size > 0:
        X_stack.append(np.sqrt(penalty) * R_a)
        y_stack.append(np.zeros((R_a.shape[0], d), dtype=float))

    if C_a is not None and C_a.size > 0:
        X_stack.append((np.sqrt(centering_penalty) * n) * C_a)
        y_stack.append(np.zeros((C_a.shape[0], d), dtype=float))

    X_aug = np.vstack(X_stack)
    y_aug = np.vstack(y_stack)
    if method == "svd":
        driver = "gelsd"
        cond = None
    else:
        driver = "gelsy"
        cond = 1e-14
    coef_a, _, _, _ = linalg.lstsq(X_aug, y_aug, cond=cond, lapack_driver=driver, check_finite=False)
    return _expand(coef_a), method



def _solve_cholesky_blockwise(
    X: np.ndarray,
    y_2d: np.ndarray,
    weights: np.ndarray,
    R_blocks: list[tuple[int, np.ndarray]],
    C_blocks: list[tuple[int, np.ndarray]],
    penalty: float,
    centering_penalty: float,
    nil: float = 1e-7,
    prune_unobserved: bool = True,
    has_intercept_col: bool = True,
) -> tuple[np.ndarray, str]:
    """Solve normal equations via Cholesky without zero-padding R or C across blocks."""
    n, d = y_2d.shape
    p = X.shape[1]
    w = np.asarray(weights, dtype=float)
    w_mean = float(np.mean(w))
    w_norm = w / w_mean if w_mean > 0 else w

    if prune_unobserved:
        col_w = X.T @ w_norm
        active = col_w > nil
        if has_intercept_col and p > 0:
            active[0] = True
    else:
        active = np.ones(p, dtype=bool)
    if not np.any(active):
        return np.zeros((p, d), dtype=float), "cholesky"

    all_active = bool(np.all(active))
    if all_active:
        X_a = X
    else:
        idx_a = np.flatnonzero(active)
        X_a = X[:, idx_a]
        col_map = np.full(p, -1, dtype=int)
        col_map[idx_a] = np.arange(len(idx_a), dtype=int)

    Xw = X_a * w_norm[:, None]
    A = X_a.T @ Xw
    rhs = Xw.T @ y_2d

    def _add_block_gram(block_list: list[tuple[int, np.ndarray]], scale: float) -> None:
        if scale <= 0.0:
            return
        for off, M in block_list:
            m = M.shape[1]
            if all_active:
                A[off : off + m, off : off + m] += scale * (M.T @ M)
            else:
                local_mask = active[off : off + m]
                if not np.any(local_mask):
                    continue
                if np.all(local_mask):
                    dst = col_map[off : off + m]
                    G = scale * (M.T @ M)
                    A[np.ix_(dst, dst)] += G
                else:
                    loc_idx = np.flatnonzero(local_mask)
                    M_a = M[:, loc_idx]
                    dst = col_map[off + loc_idx]
                    G = scale * (M_a.T @ M_a)
                    A[np.ix_(dst, dst)] += G

    if penalty > 0.0 and R_blocks:
        _add_block_gram(R_blocks, penalty)
    if centering_penalty > 0.0 and C_blocks:
        _add_block_gram(C_blocks, centering_penalty * (n * n))

    try:
        c_fac, lower = linalg.cho_factor(A, check_finite=False)
        coef_a = linalg.cho_solve((c_fac, lower), rhs, check_finite=False)
    except linalg.LinAlgError as exc:
        raise ValueError(
            "Cholesky factorization failed because the normal-equations matrix "
            "is not positive definite (e.g., collinearity, unsmoothed categorical terms, "
            "or conditioning limits with large n and centering_penalty). "
            "Please retry with penalty > 0 (to keep fast Cholesky), or switch to method='svd' or method='qr'."
        ) from exc

    if all_active:
        return coef_a, "cholesky"
    full = np.zeros((p, d), dtype=float)
    full[idx_a, :] = coef_a
    return full, "cholesky"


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
    nil: float = 1e-7,
) -> None:
    """Interpolate unobserved knots/cells via discrete graph Laplacian (Dirichlet BVP)."""
    w = np.asarray(weights, dtype=float)
    w_mean = float(np.mean(w))
    if w_mean <= 0:
        return
    w_norm = w / w_mean

    for b in blocks:
        beta = coefs[b.term]
        was_1d = beta.ndim == 1
        beta_2d = beta[:, None] if was_1d else beta
        col_w = b.X.T @ w_norm
        obs = col_w > nil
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
    method: SolverMethod = "cholesky",
    centering_penalty: float = 1e6,
    nil: float = 1e-7,
    fit_intercept: bool = False,
) -> SolverResult:
    y_arr = np.asarray(y, dtype=float)
    is_1d = y_arr.ndim == 1
    y_2d = y_arr[:, None] if is_1d else y_arr
    if y_2d.ndim != 2:
        raise ValueError(f"Expected 1D or 2D y, got shape {y_arr.shape}.")

    if method not in ("cholesky", "svd", "qr"):
        raise ValueError(f"Unsupported method={method!r}. Use 'cholesky', 'svd', or 'qr'.")
    resolved_method: SolverMethod = method

    n = y_2d.shape[0]
    w_arr = np.asarray(weights, dtype=float)
    if fit_intercept:
        ones = np.ones((n, 1), dtype=float)
        y_rhs = y_2d
        intercept_fixed = None
        base_offset = 1
    else:
        w_sum = float(np.sum(w_arr))
        if w_sum <= 0:
            raise ValueError("Sum of sample weights must be positive.")
        intercept_arr = (w_arr @ y_2d) / w_sum
        y_rhs = y_2d - intercept_arr[None, :]
        intercept_fixed = float(intercept_arr[0]) if is_1d else intercept_arr.copy()
        base_offset = 0

    if mode == 1:
        X_parts = ([ones] if fit_intercept else []) + [b.X for b in blocks]
        if not X_parts:
            return SolverResult(
                intercept=0.0 if intercept_fixed is None else intercept_fixed,
                coefs={},
                method_used=resolved_method,
            )
        X_full = np.hstack(X_parts)
        p_total = X_full.shape[1]

        if resolved_method == "cholesky":
            R_blocks: list[tuple[int, np.ndarray]] = []
            C_blocks: list[tuple[int, np.ndarray]] = []
            offset = base_offset
            for b in blocks:
                m = b.X.shape[1]
                if b.R.size > 0:
                    R_blocks.append((offset, b.R))
                if b.C.size > 0:
                    C_blocks.append((offset, b.C))
                offset += m
            beta, used = _solve_cholesky_blockwise(
                X=X_full,
                y_2d=y_rhs,
                weights=w_arr,
                R_blocks=R_blocks,
                C_blocks=C_blocks,
                penalty=penalty,
                centering_penalty=centering_penalty,
                nil=nil,
                prune_unobserved=True,
                has_intercept_col=fit_intercept,
            )
        else:
            R_rows = []
            C_rows = []
            offset = base_offset
            for b in blocks:
                m = b.X.shape[1]
                if b.R.size > 0:
                    R_block = np.zeros((b.R.shape[0], p_total), dtype=float)
                    R_block[:, offset : offset + m] = b.R
                    R_rows.append(R_block)
                if b.C.size > 0:
                    C_block = np.zeros((b.C.shape[0], p_total), dtype=float)
                    C_block[:, offset : offset + m] = b.C
                    C_rows.append(C_block)
                offset += m

            R_full = np.vstack(R_rows) if R_rows else None
            C_full = np.vstack(C_rows) if C_rows else None
            beta, used = _solve_normal_or_ls(
                X=X_full,
                y_2d=y_rhs,
                weights=w_arr,
                R=R_full,
                C=C_full,
                penalty=penalty,
                centering_penalty=centering_penalty,
                method=resolved_method,
                nil=nil,
                prune_unobserved=True,
                has_intercept_col=fit_intercept,
            )
        beta = np.where(np.abs(beta) < nil, 0.0, beta)
        if fit_intercept:
            intercept: float | np.ndarray = float(beta[0, 0]) if is_1d else beta[0, :].copy()
        else:
            intercept = intercept_fixed  # type: ignore[assignment]
        coefs: dict[str, np.ndarray] = {}
        offset = base_offset
        for b in blocks:
            m = b.X.shape[1]
            coefs[b.term] = beta[offset : offset + m, 0].copy() if is_1d else beta[offset : offset + m, :].copy()
            offset += m
        _laplacian_smooth_unobserved(blocks, coefs, w_arr, nil=nil)
        return SolverResult(intercept=intercept, coefs=coefs, method_used=used)

    elif mode == 2:
        Z_list: list[np.ndarray] = []
        X_red_parts = [ones] if fit_intercept else []
        R_red_blocks: list[tuple[int, np.ndarray]] = []
        offset = base_offset
        for b in blocks:
            Z = _null_space_basis(b.C)
            Z_list.append(Z)
            r = Z.shape[1]
            if r > 0:
                X_red_parts.append(b.X @ Z)
                if b.R.size > 0:
                    R_red_blocks.append((offset, b.R @ Z))
                offset += r

        if not X_red_parts:
            return SolverResult(
                intercept=0.0 if intercept_fixed is None else intercept_fixed,
                coefs={b.term: (np.zeros(b.X.shape[1], dtype=float) if is_1d else np.zeros((b.X.shape[1], y_2d.shape[1]), dtype=float)) for b in blocks},
                method_used=resolved_method,
            )
        X_red = np.hstack(X_red_parts)
        p_red = X_red.shape[1]
        if resolved_method == "cholesky":
            theta, used = _solve_cholesky_blockwise(
                X=X_red,
                y_2d=y_rhs,
                weights=w_arr,
                R_blocks=R_red_blocks,
                C_blocks=[],
                penalty=penalty,
                centering_penalty=0.0,
                nil=nil,
                prune_unobserved=False,
                has_intercept_col=fit_intercept,
            )
        else:
            R_rows = []
            for off, R_b in R_red_blocks:
                R_pad = np.zeros((R_b.shape[0], p_red), dtype=float)
                R_pad[:, off : off + R_b.shape[1]] = R_b
                R_rows.append(R_pad)
            R_red = np.vstack(R_rows) if R_rows else None

            theta, used = _solve_normal_or_ls(
                X=X_red,
                y_2d=y_rhs,
                weights=w_arr,
                R=R_red,
                C=None,
                penalty=penalty,
                centering_penalty=0.0,
                method=resolved_method,
                nil=nil,
                prune_unobserved=False,
                has_intercept_col=fit_intercept,
            )
        theta = np.where(np.abs(theta) < nil, 0.0, theta)
        if fit_intercept:
            intercept = float(theta[0, 0]) if is_1d else theta[0, :].copy()
        else:
            intercept = intercept_fixed  # type: ignore[assignment]
        coefs = {}
        offset = base_offset
        for b, Z in zip(blocks, Z_list):
            r = Z.shape[1]
            if r > 0:
                beta_b = Z @ theta[offset : offset + r, :]
                beta_b = np.where(np.abs(beta_b) < nil, 0.0, beta_b)
                coefs[b.term] = beta_b[:, 0].copy() if is_1d else beta_b
                offset += r
            else:
                coefs[b.term] = np.zeros(b.X.shape[1], dtype=float) if is_1d else np.zeros((b.X.shape[1], y_2d.shape[1]), dtype=float)
        _laplacian_smooth_unobserved(blocks, coefs, weights, nil=nil)
        return SolverResult(intercept=intercept, coefs=coefs, method_used=used)

    else:
        raise ValueError(f"Unsupported mode '{mode}'. Use 1 (penalty) or 2 (nullspace reduction).")
