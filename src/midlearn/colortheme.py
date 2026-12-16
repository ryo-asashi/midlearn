# src/midlearn/colortheme.py
"""Color themes and Matplotlib / plotnine scale adapters for midlearn.

This module provides :class:`colortheme`, a lightweight color palette and
colormap wrapper supporting built-in palettes, Matplotlib ``Colormap``
objects, query-string modifiers, and ``plotnine`` scale helpers.
"""

from __future__ import annotations
from dataclasses import dataclass, InitVar, KW_ONLY
from typing import Literal
from urllib.parse import parse_qs

import numpy as np
from matplotlib.colors import Colormap, LinearSegmentedColormap, ListedColormap, to_hex, to_rgba

from . import utils

# Built-in palettes aligned with colortheme 0.2.0
_BUILTIN_THEMES: dict[str, tuple[str, list[str], dict]] = {
    "bluescale": (
        "sequential",
        ["#132B43", "#56B1F7"],
        {},
    ),
    "grayscale": (
        "sequential",
        ["#FEFEFE", "#0F0F0F"],
        {},
    ),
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
    "steps": (
        "diverging",
        ["#2B5C8F", "#EAEAEA", "#D64550"],
        {"ramp_steps": 11},
    ),
    "bluesteps": (
        "sequential",
        ["#132B43", "#56B1F7"],
        {"ramp_steps": 11},
    ),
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
}


def _apply_alpha(hex_color: str, alpha: float | None) -> str:
    if alpha is None or alpha >= 1.0:
        return to_hex(hex_color, keep_alpha=False)
    r, g, b, _ = to_rgba(hex_color, alpha=float(np.clip(alpha, 0.0, 1.0)))
    return to_hex((r, g, b, float(np.clip(alpha, 0.0, 1.0))), keep_alpha=True)


def _apply_highlight(cols: list[str], which: list[int], base: str) -> list[str]:
    n = len(cols)
    if n == 0:
        return []
    out = [to_hex(base, keep_alpha=False)] * n
    for i, w in enumerate(which):
        idx = (n + w) if w < 0 else (w - 1)
        if 0 <= idx < n:
            out[idx] = cols[i % n]
    return out


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "t", "yes", "y")


def _parse_theme_query(query: str) -> tuple[str, str | None, bool, dict]:
    """Parse colortheme query string: e.g. 'azurerose_r@s?alpha=0.8&ramp_steps=11'."""
    q_str = query.strip()
    opts: dict = {}
    if "?" in q_str:
        q_str, qs = q_str.split("?", 1)
        qs = qs.replace(";", "&")
        parsed = parse_qs(qs, keep_blank_values=False)
        for raw_k, vals in parsed.items():
            k = raw_k.replace(".", "_")
            v = vals[-1]
            if k == "alpha":
                opts["alpha"] = float(v)
            elif k == "ramp_steps":
                opts["ramp_steps"] = int(v)
            elif k in ("palette_highlight", "highlight"):
                opts["palette_highlight"] = [int(x.strip()) for x in v.split(",") if x.strip()]
            elif k == "na_color":
                opts["na_color"] = v
            elif k == "palette_reverse":
                opts["palette_reverse"] = _parse_bool(v)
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
    """Color theme wrapper for Matplotlib and plotnine graphics.

    Supports built-in themes, Matplotlib ``Colormap`` names or objects, custom
    color lists, and query-string / keyword modifiers.

    Parameters
    ----------
    theme : str, list of str, matplotlib.colors.Colormap, or colortheme
        Theme specification. When passed as a string, supports built-in names
        (``'bluescale'``, ``'grayscale'``, ``'neon'``, ``'azurerose'``,
        ``'steps'``, ``'bluesteps'``, ``'ukiyoe'``, ``'kasane'``, ``'ai'``,
        ``'shiki'``) or any registered Matplotlib colormap name, optionally
        followed by modifiers:

        - ``_r`` suffix to reverse the palette order (e.g., ``'azurerose_r'``).
        - ``@s``, ``@d``, or ``@q`` to override ``theme_type`` to
          ``'sequential'``, ``'diverging'``, or ``'qualitative'``.
        - ``?key=value`` query parameters separated by ``&`` or ``;``
          (e.g., ``'ukiyoe?alpha=0.8&palette_highlight=1,3'``).
    theme_type : {'diverging', 'qualitative', 'sequential'} or None, default=None
        Explicitly override the theme type.
    **kwargs
        Optional ``snake_case`` theme options:

        - ``alpha`` (float): Opacity in ``[0, 1]``.
        - ``ramp_steps`` (int): Number of discrete steps for continuous ramps.
        - ``na_color`` (str): Hex color for missing values (default ``'#7F7F7F'``).
        - ``palette_reverse`` (bool): Reverse palette order.
        - ``palette_highlight`` (list of int): 1-based indices to highlight in
          :meth:`palette` while muting other entries with ``na_color``.
        - ``name`` (str): Custom theme name when ``theme`` is a list of colors.

    Attributes
    ----------
    name : str
        Resolved theme name.
    type : {'diverging', 'qualitative', 'sequential'}
        Theme category.
    theme_type : {'diverging', 'qualitative', 'sequential'}
        Alias of :attr:`type`.
    """

    def __init__(
        self,
        theme: str | list[str] | Colormap | colortheme,
        theme_type: Literal["diverging", "qualitative", "sequential"] | None = None,
        **kwargs,
    ):
        self._opts: dict = {}
        self._is_rev = False
        base_cmap: Colormap | None = None
        extra_name = kwargs.pop("name", None)
        norm_kwargs = {k.replace(".", "_"): v for k, v in kwargs.items()}

        if isinstance(theme, colortheme):
            self.name = theme.name
            self.type = theme_type or theme.type
            self._colors = list(theme._colors)
            self._opts = {**theme._opts, **norm_kwargs}
            self._is_rev = bool(norm_kwargs.get("palette_reverse", theme._is_rev))
            if self._is_rev != theme._is_rev:
                self._colors = list(reversed(self._colors))
        elif isinstance(theme, Colormap):
            self.name = getattr(theme, "name", "custom")
            self._opts = dict(norm_kwargs)
            self._is_rev = bool(self._opts.get("palette_reverse", False))
            if isinstance(theme, ListedColormap) and len(theme.colors) <= 20:
                default_type = "qualitative"
                cols = [to_hex(c) for c in theme.colors]
            else:
                default_type = "sequential"
                cols = [to_hex(theme(i / 8.0)) for i in range(9)]
                if not self._is_rev:
                    base_cmap = theme
            self._colors = list(reversed(cols)) if self._is_rev else cols
            self.type = theme_type or default_type
        elif isinstance(theme, list):
            self.name = extra_name or "newtheme"
            self._opts = dict(norm_kwargs)
            self._is_rev = bool(self._opts.get("palette_reverse", False))
            cols = [to_hex(c) for c in theme]
            self._colors = list(reversed(cols)) if self._is_rev else cols
            self.type = theme_type or "sequential"
        elif isinstance(theme, str):
            base, mode_override, is_rev, q_opts = _parse_theme_query(theme)
            key = base.lower()
            merged_opts = {**q_opts, **norm_kwargs}
            self._is_rev = bool(is_rev ^ bool(merged_opts.get("palette_reverse", False)))
            if key in _BUILTIN_THEMES:
                default_type, cols, def_opts = _BUILTIN_THEMES[key]
                self.name = key
                self._opts = {**def_opts, **merged_opts}
                self._colors = list(reversed(cols)) if self._is_rev else list(cols)
                self.type = theme_type or mode_override or default_type
                if (
                    default_type == "qualitative"
                    and self.type in ("sequential", "diverging")
                    and "ramp_steps" not in self._opts
                    and len(self._colors) >= 2
                ):
                    self._opts["ramp_steps"] = len(self._colors)
            else:
                import matplotlib as mpl
                cmap = mpl.colormaps.get_cmap(base)
                self.name = base
                self._opts = merged_opts
                if isinstance(cmap, ListedColormap) and len(cmap.colors) <= 20:
                    default_type = "qualitative"
                    cols = [to_hex(c) for c in cmap.colors]
                else:
                    default_type = "sequential"
                    cols = [to_hex(cmap(i / 8.0)) for i in range(9)]
                    if not self._is_rev:
                        base_cmap = cmap
                self._colors = list(reversed(cols)) if self._is_rev else cols
                self.type = theme_type or mode_override or default_type
        else:
            raise TypeError("theme must be a str, list[str], matplotlib.colors.Colormap, or colortheme.")

        if self.type not in ("diverging", "qualitative", "sequential"):
            self.type = utils.match_arg(self.type, ["diverging", "qualitative", "sequential"])
        self.theme_type = self.type

        steps = self._opts.get("ramp_steps")
        if base_cmap is not None and steps is None:
            self._cmap = base_cmap
        else:
            n_lut = int(steps) if steps is not None and int(steps) >= 2 else 256
            self._cmap = LinearSegmentedColormap.from_list(self.name, self._colors, N=n_lut)

    @property
    def na_color(self) -> str:
        """str: Hex color used for missing (NA / NaN) values."""
        return str(self._opts.get("na_color", "#7F7F7F"))

    def palette(self, n: int) -> list[str]:
        """Generate a discrete palette of ``n`` hex colors.

        For ``qualitative`` themes, colors are taken from the start of the
        palette and recycled if ``n`` exceeds the palette length. If
        ``palette_highlight`` is set, non-highlighted positions are muted with
        :attr:`na_color`.

        Parameters
        ----------
        n : int
            Number of colors to generate.

        Returns
        -------
        list of str
            Hex color strings (``#RRGGBB`` or ``#RRGGBBAA`` when ``alpha < 1``).
        """
        n = int(n)
        if n <= 0:
            return []
        alpha = self._opts.get("alpha")
        if self.type == "qualitative":
            m = len(self._colors)
            if m == 0:
                cols = []
            elif n <= m:
                cols = list(self._colors[:n])
            else:
                cols = [self._colors[i % m] for i in range(n)]
        elif n == 1:
            cols = [to_hex(self._cmap(0.5))]
        else:
            cols = [to_hex(self._cmap(v)) for v in np.linspace(0.0, 1.0, n)]

        hl = self._opts.get("palette_highlight")
        if hl is not None:
            cols = _apply_highlight(cols, list(hl), self.na_color)

        return [_apply_alpha(c, alpha) for c in cols]

    def ramp(self, x: float | list[float] | np.ndarray) -> list[str]:
        """Evaluate the continuous color ramp at normalized values in ``[0, 1]``.

        Parameters
        ----------
        x : float, list of float, or numpy.ndarray
            Normalized positions clipped to ``[0, 1]``.

        Returns
        -------
        list of str
            Hex color strings (``#RRGGBB`` or ``#RRGGBBAA`` when ``alpha < 1``).
        """
        arr = np.atleast_1d(np.asarray(x, dtype=float))
        arr = np.clip(arr, 0.0, 1.0)
        alpha = self._opts.get("alpha")
        return [_apply_alpha(to_hex(self._cmap(float(v))), alpha) for v in arr]

    def to_cmap(self, n: int = 256) -> ListedColormap:
        """Convert this theme to a Matplotlib :class:`~matplotlib.colors.ListedColormap`.

        Respects ``ramp_steps`` for continuous themes, preserves discrete
        entries for ``qualitative`` themes, and sets the bad-value color to
        :attr:`na_color`.

        Parameters
        ----------
        n : int, default=256
            Number of LUT entries when ``ramp_steps`` is not set.

        Returns
        -------
        matplotlib.colors.ListedColormap
            Colormap instance ready for Matplotlib or Seaborn.
        """
        alpha = self._opts.get("alpha")
        if self.type == "qualitative":
            n_q = len(self._colors) if len(self._colors) > 0 else 8
            cmap = ListedColormap([to_rgba(c) for c in self.palette(n_q)], name=self.name)
        else:
            steps = self._opts.get("ramp_steps")
            n_eff = int(steps) if steps is not None and int(steps) >= 2 else n
            cols = [to_rgba(c) for c in self.ramp(np.linspace(0.0, 1.0, n_eff))]
            if alpha is not None:
                cols = [(r, g, b, float(alpha)) for r, g, b, _ in cols]
            cmap = ListedColormap(cols, name=self.name)
        cmap.set_bad(self.na_color)
        return cmap

    def __repr__(self) -> str:
        return f"<colortheme name='{self.name}' theme_type='{self.theme_type}'>"


# plotnine scales

try:
    from plotnine.scales.scale_continuous import scale_continuous
    from plotnine.scales.scale_discrete import scale_discrete
    from plotnine._utils.registry import alias
    from mizani.bounds import rescale_mid
    _HAS_PLOTNINE = True
except ImportError:  # pragma: no cover
    _HAS_PLOTNINE = False


def scale_color_theme(theme: str | list[str] | Colormap | colortheme, midpoint: float = 0, **kwargs):
    """Create a plotnine color scale from a :class:`colortheme`.

    Automatically dispatches to a discrete scale (:class:`scale_color_theme_d`)
    for ``qualitative`` themes or a continuous scale
    (:class:`scale_color_theme_c`) with ``midpoint`` rescaling for
    ``diverging`` and ``sequential`` themes.

    Parameters
    ----------
    theme : str, list of str, matplotlib.colors.Colormap, or colortheme
        Theme specification passed to :class:`colortheme`.
    midpoint : float, default=0
        Center value when ``theme_type == 'diverging'``.
    **kwargs
        Additional keyword arguments forwarded to the underlying ``plotnine``
        scale class.

    Returns
    -------
    plotnine.scales.scale.scale
        Configured discrete or continuous ``plotnine`` color scale.
    """
    if not _HAS_PLOTNINE:
        raise ImportError("plotnine and mizani are required for scale_color_theme.")
    t = colortheme(theme=theme)
    if t.theme_type == "qualitative":
        return scale_color_theme_d(theme=t, na_value=t.na_color, **kwargs)
    return scale_color_theme_c(theme=t, midpoint=midpoint, na_value=t.na_color, **kwargs)


def scale_fill_theme(theme: str | list[str] | Colormap | colortheme, midpoint: float = 0, **kwargs):
    """Create a plotnine fill scale from a :class:`colortheme`.

    Automatically dispatches to :class:`scale_fill_theme_d` for
    ``qualitative`` themes or :class:`scale_fill_theme_c` for ``diverging``
    and ``sequential`` themes.

    Parameters
    ----------
    theme : str, list of str, matplotlib.colors.Colormap, or colortheme
        Theme specification passed to :class:`colortheme`.
    midpoint : float, default=0
        Center value when ``theme_type == 'diverging'``.
    **kwargs
        Additional keyword arguments forwarded to the underlying ``plotnine``
        scale class.

    Returns
    -------
    plotnine.scales.scale.scale
        Configured discrete or continuous ``plotnine`` fill scale.
    """
    if not _HAS_PLOTNINE:
        raise ImportError("plotnine and mizani are required for scale_fill_theme.")
    t = colortheme(theme=theme)
    if t.theme_type == "qualitative":
        return scale_fill_theme_d(theme=t, na_value=t.na_color, **kwargs)
    return scale_fill_theme_c(theme=t, midpoint=midpoint, na_value=t.na_color, **kwargs)


scale_colour_theme = scale_color_theme


if _HAS_PLOTNINE:
    @dataclass
    class scale_color_theme_d(scale_discrete):
        """Discrete ``plotnine`` color scale backed by :class:`colortheme`."""

        theme: InitVar[colortheme]
        _aesthetics = ["color"]
        _: KW_ONLY
        na_value: str = "#7F7F7F"

        def __post_init__(self, theme: colortheme):
            super().__post_init__()
            self.palette = theme.palette

    @dataclass
    class scale_color_theme_c(scale_continuous):
        """Continuous ``plotnine`` color scale backed by :class:`colortheme`."""

        theme: InitVar[str | Colormap | colortheme]
        midpoint: InitVar[float] = 0
        _aesthetics = ["color"]
        _: KW_ONLY
        guide: Literal["legend", "colorbar"] | None = "colorbar"
        na_value: str = "#7F7F7F"

        def __post_init__(self, theme: str | Colormap | colortheme, midpoint: float):
            super().__post_init__()
            t = colortheme(theme)
            if t.theme_type == "diverging":
                def _rescale_mid(*args, **kwargs):
                    return rescale_mid(*args, mid=midpoint, **kwargs)
                self.rescaler = _rescale_mid
            self.palette = t.ramp

    @dataclass
    class scale_fill_theme_d(scale_color_theme_d):
        """Discrete ``plotnine`` fill scale backed by :class:`colortheme`."""

        _aesthetics = ["fill"]

    @dataclass
    class scale_fill_theme_c(scale_color_theme_c):
        """Continuous ``plotnine`` fill scale backed by :class:`colortheme`."""

        _aesthetics = ["fill"]

    @alias
    class scale_colour_theme_d(scale_color_theme_d):
        """British-spelling alias for :class:`scale_color_theme_d`."""

        pass

    @alias
    class scale_colour_theme_c(scale_color_theme_c):
        """British-spelling alias for :class:`scale_color_theme_c`."""

        pass


def register_colormaps(prefix: str = "", overwrite: bool = False) -> list[str]:
    """Register built-in ``colortheme`` palettes into ``matplotlib.colormaps``.

    Automatically invoked when ``midlearn`` is imported so built-in themes
    (e.g., ``'ukiyoe'``, ``'azurerose'``, ``'kasane'``, ``'ai'``, ``'neon'``)
    and their ``'_r'`` reversed counterparts can be passed directly to
    Matplotlib, pandas, and seaborn ``cmap=`` arguments.

    Parameters
    ----------
    prefix : str, default=''
        Optional prefix prepended to registered colormap names.
    overwrite : bool, default=False
        Whether to overwrite existing colormaps with the same name.

    Returns
    -------
    list of str
        Names of colormaps registered during this call.
    """
    import matplotlib as mpl

    registered: list[str] = []
    for name in _BUILTIN_THEMES:
        reg_name = f"{prefix}{name}"
        if overwrite or reg_name not in mpl.colormaps:
            cmap = colortheme(name).to_cmap()
            cmap.name = reg_name
            mpl.colormaps.register(cmap, name=reg_name, force=overwrite)
            registered.append(reg_name)
        rev_name = f"{reg_name}_r"
        if overwrite or rev_name not in mpl.colormaps:
            cmap_rev = colortheme(f"{name}_r").to_cmap()
            cmap_rev.name = rev_name
            mpl.colormaps.register(cmap_rev, name=rev_name, force=overwrite)
            registered.append(rev_name)
    return registered


register_colormaps()
