# src/midlearn/plotting_theme.py

from __future__ import annotations
from typing import Literal
from dataclasses import dataclass, InitVar, KW_ONLY

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex

from . import utils

try:
    from plotnine.scales.scale_continuous import scale_continuous
    from plotnine.scales.scale_discrete import scale_discrete
    from plotnine._utils.registry import alias
    from mizani.bounds import rescale_mid
    _HAS_PLOTNINE = True
except ImportError:  # pragma: no cover
    _HAS_PLOTNINE = False


_BUILTIN_THEMES: dict[str, tuple[str, list[str]]] = {
    "midr": ("diverging", ["#2B5C8F", "#5D8EBF", "#F7F7F7", "#D96B52", "#9E2A2B"]),
    "grayscale": ("sequential", ["#F7F7F7", "#CCCCCC", "#969696", "#525252", "#1A1A1A"]),
    "viridis": ("sequential", ["#440154", "#3B528B", "#21918C", "#5EC962", "#FDE725"]),
    "plasma": ("sequential", ["#0D0887", "#7E03A8", "#CC4778", "#F89540", "#F0F921"]),
    "inferno": ("sequential", ["#000004", "#57106E", "#BB3754", "#F98E09", "#FCFFA4"]),
    "magma": ("sequential", ["#000004", "#51127C", "#B73779", "#FB8861", "#FCFDBF"]),
    "cividis": ("sequential", ["#00204C", "#414D6B", "#7C7B78", "#BCAF6F", "#FFEA46"]),
    "rdbu": ("diverging", ["#053061", "#4393C3", "#F7F7F7", "#D6604D", "#67001F"]),
    "spectral": ("diverging", ["#5E4FA2", "#3288BD", "#FFFFBF", "#F46D43", "#9E0142"]),
    "qualitative": ("qualitative", ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02"]),
    "set1": ("qualitative", ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#A65628", "#F781BF"]),
    "set2": ("qualitative", ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F", "#E5C494"]),
    "dark2": ("qualitative", ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D"]),
}


def _parse_theme_query(query: str) -> tuple[str, str | None, bool]:
    """Parse query like 'viridis_r@s' into (base_name, mode_override, reversed)."""
    mode_map = {"s": "sequential", "d": "diverging", "q": "qualitative"}
    mode_override = None
    q = query.strip()
    if "@" in q:
        q, m = q.rsplit("@", 1)
        m_low = m.lower()
        mode_override = mode_map.get(m_low[0], m_low) if m_low else None
    is_rev = q.endswith("_r")
    if is_rev:
        q = q[:-2]
    return q, mode_override, is_rev


class color_theme:
    """Pure-Python color themes for graphics (colortheme-compatible)."""

    def __init__(
        self,
        theme: str | list[str] | color_theme,
        theme_type: Literal["diverging", "qualitative", "sequential"] | None = None,
        **kwargs,
    ):
        if isinstance(theme, color_theme):
            self.name = theme.name
            self.type = theme_type or theme.type
            self._colors = list(theme._colors)
        elif isinstance(theme, list):
            self.name = kwargs.get("name", "newtheme")
            self._colors = [to_hex(c) for c in theme]
            self.type = theme_type or "sequential"
        elif isinstance(theme, str):
            base, mode_override, is_rev = _parse_theme_query(theme)
            key = base.lower()
            if key in _BUILTIN_THEMES:
                default_type, cols = _BUILTIN_THEMES[key]
                self.name = base
                self._colors = list(reversed(cols)) if is_rev else list(cols)
                self.type = theme_type or mode_override or default_type
            else:
                # Fallback to matplotlib colormap if available
                import matplotlib as mpl
                cmap = mpl.colormaps.get_cmap(base)
                self.name = base
                cols = [to_hex(cmap(i / 8.0)) for i in range(9)]
                self._colors = list(reversed(cols)) if is_rev else cols
                self.type = theme_type or mode_override or "sequential"
        else:
            raise TypeError("theme must be a str, list[str], or color_theme.")

        if self.type not in ("diverging", "qualitative", "sequential"):
            self.type = utils.match_arg(self.type, ["diverging", "qualitative", "sequential"])
        self.theme_type = self.type
        self._cmap = LinearSegmentedColormap.from_list(self.name, self._colors, N=256)

    def palette(self, n: int) -> list[str]:
        n = int(n)
        if n <= 0:
            return []
        if self.type == "qualitative":
            if n <= len(self._colors):
                return self._colors[:n]
            return [to_hex(self._cmap(v)) for v in np.linspace(0.0, 1.0, n)]
        if n == 1:
            return [to_hex(self._cmap(0.5))]
        return [to_hex(self._cmap(v)) for v in np.linspace(0.0, 1.0, n)]

    def ramp(self, x: float | list[float] | np.ndarray) -> list[str]:
        arr = np.atleast_1d(np.asarray(x, dtype=float))
        arr = np.clip(arr, 0.0, 1.0)
        return [to_hex(self._cmap(float(v))) for v in arr]

    def __repr__(self) -> str:
        return f"<color_theme name='{self.name}' theme_type='{self.theme_type}'>"


def scale_color_theme(theme: str | list[str] | color_theme, midpoint: float = 0, **kwargs):
    if not _HAS_PLOTNINE:
        raise ImportError("plotnine and mizani are required for scale_color_theme.")
    t = color_theme(theme=theme)
    if t.theme_type == "qualitative":
        return scale_color_theme_d(theme=t, **kwargs)
    return scale_color_theme_c(theme=t, midpoint=midpoint, **kwargs)


def scale_fill_theme(theme: str | list[str] | color_theme, midpoint: float = 0, **kwargs):
    if not _HAS_PLOTNINE:
        raise ImportError("plotnine and mizani are required for scale_fill_theme.")
    t = color_theme(theme=theme)
    if t.theme_type == "qualitative":
        return scale_fill_theme_d(theme=t, **kwargs)
    return scale_fill_theme_c(theme=t, midpoint=midpoint, **kwargs)


scale_colour_theme = scale_color_theme


if _HAS_PLOTNINE:
    @dataclass
    class scale_color_theme_d(scale_discrete):
        theme: InitVar[color_theme]
        _aesthetics = ["color"]
        _: KW_ONLY
        na_value: str = "#7F7F7F"

        def __post_init__(self, theme: color_theme):
            super().__post_init__()
            self.palette = theme.palette

    @dataclass
    class scale_color_theme_c(scale_continuous):
        theme: InitVar[str | color_theme]
        midpoint: InitVar[float] = 0
        _aesthetics = ["color"]
        _: KW_ONLY
        guide: Literal["legend", "colorbar"] | None = "colorbar"
        na_value: str = "#7F7F7F"

        def __post_init__(self, theme: str | color_theme, midpoint: float):
            super().__post_init__()
            theme = color_theme(theme)
            if theme.theme_type == "diverging":
                def _rescale_mid(*args, **kwargs):
                    return rescale_mid(*args, mid=midpoint, **kwargs)
                self.rescaler = _rescale_mid
            self.palette = theme.ramp

    @dataclass
    class scale_fill_theme_d(scale_color_theme_d):
        _aesthetics = ["fill"]

    @dataclass
    class scale_fill_theme_c(scale_color_theme_c):
        _aesthetics = ["fill"]

    @alias
    class scale_colour_theme_d(scale_color_theme_d):
        pass

    @alias
    class scale_colour_theme_c(scale_color_theme_c):
        pass
