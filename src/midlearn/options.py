# src/midlearn/options.py

from __future__ import annotations
from contextlib import contextmanager
from typing import Any

_DEFAULTS: dict[str, Any] = {
    "theme_sequential": "neon",
    "theme_diverging": "azurerose",
    "theme_qualitative": "ukiyoe",
}

_OPTIONS: dict[str, Any] = dict(_DEFAULTS)


def get_option(key: str | None = None, default: Any = None) -> Any:
    """Get one or all global midlearn options.

    Parameters
    ----------
    key : str or None, default=None
        Option name (``'theme_sequential'``, ``'theme_diverging'``, or
        ``'theme_qualitative'``). If ``None``, returns a shallow copy of all
        active options.
    default : Any, default=None
        Fallback value if ``key`` is not found; raises ``KeyError`` if ``None``.

    Returns
    -------
    Any
        Current value of the requested option, or ``dict[str, Any]`` when
        ``key`` is ``None``.
    """
    if key is None:
        return dict(_OPTIONS)
    if key in _OPTIONS:
        return _OPTIONS[key]
    if default is not None:
        return default
    raise KeyError(f"Unknown option '{key}'. Available options: {sorted(_OPTIONS.keys())}")


def set_option(**kwargs: Any) -> dict[str, Any]:
    """Set global midlearn options and return the updated options dict.

    Parameters
    ----------
    **kwargs
        Option key-value pairs to update.

    Returns
    -------
    dict[str, Any]
        Shallow copy of the updated global options dictionary.
    """
    for k, v in kwargs.items():
        if k not in _OPTIONS:
            raise KeyError(f"Unknown option '{k}'. Available options: {sorted(_OPTIONS.keys())}")
        _OPTIONS[k] = v
    return dict(_OPTIONS)


def reset_options() -> None:
    """Reset all global midlearn options to their defaults."""
    _OPTIONS.clear()
    _OPTIONS.update(_DEFAULTS)


@contextmanager
def config_context(**kwargs: Any):
    """Temporarily override global midlearn options within a ``with``-block.

    Parameters
    ----------
    **kwargs
        Option key-value pairs to override for the duration of the context.

    Yields
    ------
    dict[str, Any]
        Snapshot of the active options inside the context.
    """
    prev = dict(_OPTIONS)
    set_option(**kwargs)
    try:
        yield dict(_OPTIONS)
    finally:
        _OPTIONS.clear()
        _OPTIONS.update(prev)
