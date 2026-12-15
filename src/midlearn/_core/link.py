# src/midlearn/_core/link.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy import special


@dataclass(frozen=True)
class LinkFunction:
    """Extended Parametric Link Function.

    Encapsulates a forward link transformation (response scale to working
    linear-predictor scale) and its inverse transformation.

    Parameters
    ----------
    name : str
        Human-readable name of the link function (e.g., ``'identity'``,
        ``'logit'``, ``'log'``).
    forward : callable
        Function mapping response values ``y`` to working scale ``eta``.
    inverse : callable
        Function mapping working linear-predictor values ``eta`` back to
        the response scale.
    """

    name: str
    forward: Callable[[np.ndarray], np.ndarray]
    inverse: Callable[[np.ndarray], np.ndarray]


_EPS = 1e-7


def _clip_prob(y: np.ndarray) -> np.ndarray:
    return np.clip(y, _EPS, 1.0 - _EPS)


def _clip_pos(y: np.ndarray) -> np.ndarray:
    return np.maximum(y, _EPS)


def get_link(link: str | LinkFunction | None) -> LinkFunction:
    if isinstance(link, LinkFunction):
        return link
    if link is None or link == "identity":
        return LinkFunction(
            name="identity",
            forward=lambda y: np.asarray(y, dtype=float),
            inverse=lambda eta: np.asarray(eta, dtype=float),
        )
    if link == "logit":
        return LinkFunction(
            name="logit",
            forward=lambda y: special.logit(_clip_prob(np.asarray(y, dtype=float))),
            inverse=lambda eta: special.expit(np.asarray(eta, dtype=float)),
        )
    if link == "probit":
        return LinkFunction(
            name="probit",
            forward=lambda y: special.ndtri(_clip_prob(np.asarray(y, dtype=float))),
            inverse=lambda eta: special.ndtr(np.asarray(eta, dtype=float)),
        )
    if link == "log":
        return LinkFunction(
            name="log",
            forward=lambda y: np.log(_clip_pos(np.asarray(y, dtype=float))),
            inverse=lambda eta: np.exp(np.asarray(eta, dtype=float)),
        )
    if link == "log1p":
        return LinkFunction(
            name="log1p",
            forward=lambda y: np.log1p(np.maximum(np.asarray(y, dtype=float), -1.0 + _EPS)),
            inverse=lambda eta: np.expm1(np.asarray(eta, dtype=float)),
        )
    if link == "sqrt":
        return LinkFunction(
            name="sqrt",
            forward=lambda y: np.sqrt(np.maximum(np.asarray(y, dtype=float), 0.0)),
            inverse=lambda eta: np.square(np.maximum(np.asarray(eta, dtype=float), 0.0)),
        )
    if link == "inverse":
        def _inv(arr: np.ndarray) -> np.ndarray:
            a = np.asarray(arr, dtype=float)
            sign = np.where(a >= 0, 1.0, -1.0)
            safe = np.where(np.abs(a) < _EPS, sign * _EPS, a)
            return 1.0 / safe
        return LinkFunction(
            name="inverse",
            forward=_inv,
            inverse=_inv,
        )
    raise ValueError(
        f"Unsupported link '{link}'. Supported links: "
        "'identity', 'logit', 'probit', 'log', 'log1p', 'sqrt', 'inverse', or a LinkFunction."
    )
