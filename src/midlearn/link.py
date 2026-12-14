# src/midlearn/link.py

"""Extended link functions for MID models."""

from ._core.link import LinkFunction, get_link

make_link = get_link

__all__ = ["LinkFunction", "get_link", "make_link"]
