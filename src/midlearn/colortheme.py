# src/midlearn/colortheme.py

from __future__ import annotations
from dataclasses import dataclass, InitVar, KW_ONLY
from typing import Literal
from urllib.parse import parse_qs

import colorsys
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_hex, to_rgba

from . import utils

try:
    from plotnine.scales.scale_continuous import scale_continuous
    from plotnine.scales.scale_discrete import scale_discrete
    from plotnine._utils.registry import alias
    from mizani.bounds import rescale_mid
    _HAS_PLOTNINE = True
except ImportError:  # pragma: no cover
    _HAS_PLOTNINE = False


# Built-in palettes aligned with colortheme 0.2.0
_BUILTIN_THEMES: dict[str, tuple[str, list[str], dict]] = {
    "bluescale": ("sequential", ["#132B43", "#56B1F7"], {}),
    "grayscale": ("sequential", ["#FEFEFE", "#0F0F0F"], {}),
    "neon": (
        "sequential",
        ["#1E56C6", "#4B52D4", "#7B49D6", "#A63EC9", "#CD2FB2", "#EA2A91", "#FF3B6B"],
        {},
    ),
    "azurerose": (
        "diverging",
        ["#005AAD", "#3B78C2", "#729BD6", "#AFC4E8", "#F7F7F7", "#E8B3CC", "#D67FA8", "#BD4989", "#A4136E"],
        {},
    ),
    "steps": ("diverging", ["#2B5C8F", "#EAEAEA", "#D64550"], {"ramp.steps": 11}),
    "bluesteps": ("sequential", ["#132B43", "#56B1F7"], {"ramp.steps": 11}),
    "ukiyoe": (
        "qualitative",
        ["#1D3557", "#C85A32", "#E09F3E", "#2A9D8F", "#6D597A", "#8D99AE"],
        {},
    ),
    "kasane": (
        "diverging",
        ["#1A365D", "#3B6998", "#84A9C0", "#F4F4F0", "#E8A598", "#D16654", "#9E2A2B"],
        {},
    ),
    "ai": (
        "sequential",
        ["#E6F2F2", "#A8D5BA", "#56A3A6", "#2B728E", "#1D4E6E", "#0D2538"],
        {},
    ),
    "shiki": (
        "qualitative",
        ["#B8336A", "#E58FB1", "#2D6A4F", "#74C69D", "#B5651D", "#E9C46A", "#264653", "#8AB17D"],
        {},
    ),
    "highlight": (
        "qualitative",
        ["#D64550", "#2B5C8F", "#E09F3E", "#2A9D8F"],
        {"base": "#BFBFBF", "which": [1, 5, 9, 13]},
    ),
    "hcl": ("qualitative", [], {"direction": 1, "offset": 15.0}),
}

def _apply_alpha(hex_color: str, alpha: float | None) -> str:
    if alpha is None or alpha >= 1.0:
        return to_hex(hex_color, keep_alpha=False)
    r, g, b, _ = to_rgba(hex_color, alpha=float(np.clip(alpha, 0.0, 1.0)))
    return to_hex((r, g, b, float(np.clip(alpha, 0.0, 1.0))), keep_alpha=True)


def _hcl_palette(n: int, direction: int = 1, offset: float = 15.0) -> list[str]:
    if n <= 0:
        return []
    hues = np.linspace(offset, offset + 360.0 * (1.0 - 1.0 / n) * np.sign(direction), n) % 360.0
    return [to_hex(colorsys.hls_to_rgb(h / 360.0, 0.58, 0.72)) for h in hues]


def _highlight_palette(n: int, accents: list[str], base: str, which: list[int]) -> list[str]:
    if n <= 0:
        return []
    out = [base] * n
    for i, w in enumerate(which):
        idx = (n + w) if w < 0 else (w - 1)
        if 0 <= idx < n:
            out[idx] = accents[i % len(accents)]
    return out


def _parse_theme_query(query: str) -> tuple[str, str | None, bool, dict]:
    """Parse colortheme query string: e.g. 'azurerose_r@s?alpha=0.8&ramp.steps=11'."""
    q_str = query.strip()
    opts: dict = {}
    if "?" in q_str:
        q_str, qs = q_str.split("?", 1)
        parsed = parse_qs(qs, keep_blank_values=False)
        for k, vals in parsed.items():
            v = vals[-1]
            if k == "alpha":
                opts["alpha"] = float(v)
            elif k == "ramp.steps":
                opts["ramp.steps"] = int(v)
            elif k == "which":
                opts["which"] = [int(x.strip()) for x in v.split(",") if x.strip()]
            else:
                opts[k] = v

    mode_map = {"s": "sequential", "d": "diverging", "q": "qualitative"}
    mode_override = None
    if "@" in q_str:
        q_str, m = q_str.rsplit("@", 1)
        m_low = m.lower()
        mode_override = mode_map.get(m_low[0], m_low) if m_low else None

    is_rev = q_str.endswith("_r")
    if is_rev:
        q_str = q_str[:-2]

    return q_str, mode_override, is_rev, opts


class colortheme:
    """Color themes for graphics (colortheme 0.2.0 compatible)."""

    def __init__(
        self,
        theme: str | list[str] | colortheme,
        theme_type: Literal["diverging", "qualitative", "sequential"] | None = None,
        **kwargs,
    ):
        self._opts: dict = {}
        self._is_rev = False

        if isinstance(theme, colortheme):
            self.name = theme.name
            self.type = theme_type or theme.type
            self._colors = list(theme._colors)
            self._opts = dict(theme._opts)
            self._is_rev = theme._is_rev
        elif isinstance(theme, list):
            self.name = kwargs.get("name", "newtheme")
            self._colors = [to_hex(c) for c in theme]
            self.type = theme_type or "sequential"
        elif isinstance(theme, str):
            base, mode_override, is_rev, q_opts = _parse_theme_query(theme)
            key = base.lower()
            self._is_rev = is_rev
            if key in _BUILTIN_THEMES:
                default_type, cols, def_opts = _BUILTIN_THEMES[key]
                self.name = key
                self._opts = {**def_opts, **q_opts}
                self._colors = list(reversed(cols)) if is_rev else list(cols)
                self.type = theme_type or mode_override or default_type
                if default_type == "qualitative" and self.type in ("sequential", "diverging") and "ramp.steps" not in self._opts and len(self._colors) >= 2:
                    self._opts["ramp.steps"] = len(self._colors)
            else:
                import matplotlib as mpl
                cmap = mpl.colormaps.get_cmap(base)
                self.name = base
                cols = [to_hex(cmap(i / 8.0)) for i in range(9)]
                self._colors = list(reversed(cols)) if is_rev else cols
                self._opts = q_opts
                self.type = theme_type or mode_override or "sequential"
        else:
            raise TypeError("theme must be a str, list[str], or colortheme.")

        if self.type not in ("diverging", "qualitative", "sequential"):
            self.type = utils.match_arg(self.type, ["diverging", "qualitative", "sequential"])
        self.theme_type = self.type

        if self.name == "hcl":
            self._cmap = LinearSegmentedColormap.from_list(self.name, _hcl_palette(12), N=256)
        elif self.name == "highlight":
            self._cmap = LinearSegmentedColormap.from_list(self.name, self._colors, N=256)
        else:
            steps = self._opts.get("ramp.steps")
            n_lut = int(steps) if steps is not None and int(steps) >= 2 else 256
            self._cmap = LinearSegmentedColormap.from_list(self.name, self._colors, N=n_lut)

    def palette(self, n: int) -> list[str]:
        n = int(n)
        if n <= 0:
            return []
        alpha = self._opts.get("alpha")
        if self.name == "hcl":
            direction = -1 if self._is_rev else 1
            cols = _hcl_palette(n, direction=direction, offset=float(self._opts.get("offset", 15.0)))
            return [_apply_alpha(c, alpha) for c in cols]
        if self.name == "highlight":
            cols = _highlight_palette(
                n,
                accents=self._colors,
                base=str(self._opts.get("base", "#BFBFBF")),
                which=list(self._opts.get("which", [1, 5, 9, 13])),
            )
            return [_apply_alpha(c, alpha) for c in cols]
        if self.type == "qualitative":
            if n <= len(self._colors):
                cols = self._colors[:n]
            else:
                cols = [to_hex(self._cmap(v)) for v in np.linspace(0.0, 1.0, n)]
            return [_apply_alpha(c, alpha) for c in cols]
        if n == 1:
            return [_apply_alpha(to_hex(self._cmap(0.5)), alpha)]
        return [_apply_alpha(to_hex(self._cmap(v)), alpha) for v in np.linspace(0.0, 1.0, n)]

    def ramp(self, x: float | list[float] | np.ndarray) -> list[str]:
        arr = np.atleast_1d(np.asarray(x, dtype=float))
        arr = np.clip(arr, 0.0, 1.0)
        alpha = self._opts.get("alpha")
        return [_apply_alpha(to_hex(self._cmap(float(v))), alpha) for v in arr]

    def to_cmap(self, n: int = 256):
        """Return a matplotlib Colormap object for seamless integration."""
        alpha = self._opts.get("alpha")
        if self.type == "qualitative":
            n_q = len(self._colors) if len(self._colors) > 0 else 8
            return ListedColormap([to_rgba(c) for c in self.palette(n_q)], name=self.name)
        steps = self._opts.get("ramp.steps")
        n_eff = int(steps) if steps is not None and int(steps) >= 2 else n
        cols = [to_rgba(c) for c in self.ramp(np.linspace(0.0, 1.0, n_eff))]
        if alpha is not None:
            cols = [(r, g, b, float(alpha)) for r, g, b, _ in cols]
        return ListedColormap(cols, name=self.name)

    def __repr__(self) -> str:
        return f"<colortheme name='{self.name}' theme_type='{self.theme_type}'>"




def scale_color_theme(theme: str | list[str] | colortheme, midpoint: float = 0, **kwargs):
    if not _HAS_PLOTNINE:
        raise ImportError("plotnine and mizani are required for scale_color_theme.")
    t = colortheme(theme=theme)
    if t.theme_type == "qualitative":
        return scale_color_theme_d(theme=t, **kwargs)
    return scale_color_theme_c(theme=t, midpoint=midpoint, **kwargs)


def scale_fill_theme(theme: str | list[str] | colortheme, midpoint: float = 0, **kwargs):
    if not _HAS_PLOTNINE:
        raise ImportError("plotnine and mizani are required for scale_fill_theme.")
    t = colortheme(theme=theme)
    if t.theme_type == "qualitative":
        return scale_fill_theme_d(theme=t, **kwargs)
    return scale_fill_theme_c(theme=t, midpoint=midpoint, **kwargs)


scale_colour_theme = scale_color_theme


if _HAS_PLOTNINE:
    @dataclass
    class scale_color_theme_d(scale_discrete):
        theme: InitVar[colortheme]
        _aesthetics = ["color"]
        _: KW_ONLY
        na_value: str = "#7F7F7F"

        def __post_init__(self, theme: colortheme):
            super().__post_init__()
            self.palette = theme.palette

    @dataclass
    class scale_color_theme_c(scale_continuous):
        theme: InitVar[str | colortheme]
        midpoint: InitVar[float] = 0
        _aesthetics = ["color"]
        _: KW_ONLY
        guide: Literal["legend", "colorbar"] | None = "colorbar"
        na_value: str = "#7F7F7F"

        def __post_init__(self, theme: str | colortheme, midpoint: float):
            super().__post_init__()
            t = colortheme(theme)
            if t.theme_type == "diverging":
                def _rescale_mid(*args, **kwargs):
                    return rescale_mid(*args, mid=midpoint, **kwargs)
                self.rescaler = _rescale_mid
            self.palette = t.ramp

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
