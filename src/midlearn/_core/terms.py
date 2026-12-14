# src/midlearn/_core/terms.py

from __future__ import annotations
import re


def resolve_terms(
    feature_names: list[str],
    model_terms: list[str] | str | None = None,
    interactions: bool = False,
) -> list[str]:
    """Resolve model terms into a canonical list of term labels (e.g. ['x1', 'x2', 'x1:x2'])."""
    if model_terms is None:
        terms = list(feature_names)
        if interactions:
            for i in range(len(feature_names)):
                for j in range(i + 1, len(feature_names)):
                    terms.append(f"{feature_names[i]}:{feature_names[j]}")
        return terms

    if isinstance(model_terms, str):
        expr = model_terms.strip()
        if "~" in expr:
            expr = expr.split("~", 1)[1].strip()
        raw_parts = [p.strip() for p in re.split(r"\s*\+\s*", expr) if p.strip()]
        expanded: list[str] = []
        for part in raw_parts:
            if part == ".":
                expanded.extend(feature_names)
            elif "*" in part:
                vars_ = [v.strip() for v in part.split("*")]
                if len(vars_) != 2:
                    raise ValueError(f"Only up to 2-way interactions are supported, got '{part}'.")
                expanded.extend([vars_[0], vars_[1], f"{vars_[0]}:{vars_[1]}"])
            else:
                expanded.append(part)
        terms = list(dict.fromkeys(expanded))
    else:
        terms = list(dict.fromkeys(model_terms))

    if interactions:
        main_vars = [t for t in terms if ":" not in t]
        for i in range(len(main_vars)):
            for j in range(i + 1, len(main_vars)):
                inter = f"{main_vars[i]}:{main_vars[j]}"
                rev = f"{main_vars[j]}:{main_vars[i]}"
                if inter not in terms and rev not in terms:
                    terms.append(inter)

    feature_set = set(feature_names)
    for t in terms:
        tags = t.split(":")
        if len(tags) > 2:
            raise ValueError(f"Higher-order interactions (>2) are not supported: '{t}'.")
        for tag in tags:
            if tag not in feature_set:
                raise ValueError(f"Unknown feature '{tag}' in term '{t}'.")
    return terms
