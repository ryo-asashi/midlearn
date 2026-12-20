# src/midlearn/_core/__init__.py

from .link import LinkFunction, get_link
from .encoding import NumericEncoder, FactorEncoder, make_encoder, resolve_encoder_spec
from .terms import resolve_terms
from .design import DesignBlock, build_term_matrix, build_design_blocks
from .solver import SolverResult, solve_system

__all__ = [
    "LinkFunction",
    "get_link",
    "NumericEncoder",
    "FactorEncoder",
    "make_encoder",
    "resolve_encoder_spec",
    "resolve_terms",
    "DesignBlock",
    "build_term_matrix",
    "build_design_blocks",
    "SolverResult",
    "solve_system",
]
