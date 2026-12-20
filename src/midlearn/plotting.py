# src/midlearn/plotting.py

from __future__ import annotations
from math import ceil
from typing import TYPE_CHECKING, Literal, Any

if TYPE_CHECKING:
    from .api import (
        MIDRegressor,
        MIDExplainer,
        MIDImportance,
        MIDBreakdown,
        MIDConditional,
        MIDSensitivity,
        MIDList,
    )

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm


def _make_color_norm(th: ct.colortheme, vals: np.ndarray, vcenter: float, ylim: tuple[float, float] | None = None):
    if ylim is not None:
        dmin, dmax = float(ylim[0]), float(ylim[1])
    else:
        dmin = float(np.nanmin(vals))
        dmax = float(np.nanmax(vals))
    if not np.isfinite(dmin) or not np.isfinite(dmax):
        dmin, dmax = vcenter - 1.0, vcenter + 1.0
    if dmin == dmax:
        dmin -= 1.0
        dmax += 1.0
    if th.theme_type == "diverging":
        vmin_eff = dmin if dmin < vcenter else vcenter - 1e-12
        vmax_eff = dmax if dmax > vcenter else vcenter + 1e-12
        return TwoSlopeNorm(vmin=vmin_eff, vcenter=vcenter, vmax=vmax_eff)
    return Normalize(vmin=dmin, vmax=dmax)


def _apply_legend_mpl(ax, legend: str | bool | None):
    if legend is None or legend is True:
        return
    leg = ax.get_legend()
    if legend is False or (isinstance(legend, str) and legend.lower() == "none"):
        if leg is not None:
            leg.remove()
        return
    if leg is None:
        return
    pos = str(legend).lower().strip()
    handles = leg.legend_handles if hasattr(leg, "legend_handles") else leg.legendHandles
    labels = [t.get_text() for t in leg.get_texts()]
    title_txt = leg.get_title().get_text() if leg.get_title() else None
    loc_map = {
        "topleft": ("upper left", None),
        "topright": ("upper right", None),
        "bottomleft": ("lower left", None),
        "bottomright": ("lower right", None),
        "top": ("lower center", (0.5, 1.02)),
        "bottom": ("upper center", (0.5, -0.18)),
        "left": ("center right", (-0.18, 0.5)),
        "right": ("center left", (1.02, 0.5)),
    }
    if pos not in loc_map:
        raise ValueError(
            f"Invalid legend position '{legend}'. Choose from 'top', 'bottom', 'left', 'right', "
            "'topleft', 'topright', 'bottomleft', 'bottomright', 'none', or False."
        )
    loc, bbox = loc_map[pos]
    ncol = len(labels) if pos in ("top", "bottom") and len(labels) <= 4 else 1
    kw = {"loc": loc, "frameon": False, "ncol": ncol}
    if title_txt:
        kw["title"] = title_txt
    if bbox is not None:
        kw["bbox_to_anchor"] = bbox
    leg.remove()
    ax.legend(handles, labels, **kw)


def _apply_legend_p9(p, legend: str | bool | None):
    if legend is None or legend is True:
        return p
    if legend is False or (isinstance(legend, str) and legend.lower() == "none"):
        return p + p9.theme(legend_position="none")
    pos = str(legend).lower().strip()
    if pos in ("top", "bottom", "left", "right"):
        return p + p9.theme(legend_position=pos)
    inside_map = {
        "topleft": ((0.02, 0.98), (0.0, 1.0)),
        "topright": ((0.98, 0.98), (1.0, 1.0)),
        "bottomleft": ((0.02, 0.02), (0.0, 0.0)),
        "bottomright": ((0.98, 0.02), (1.0, 0.0)),
    }
    if pos in inside_map:
        xy, just = inside_map[pos]
        return p + p9.theme(legend_position=xy, legend_justification=just)
    raise ValueError(
        f"Invalid legend position '{legend}'. Choose from 'top', 'bottom', 'left', 'right', "
        "'topleft', 'topright', 'bottomleft', 'bottomright', 'none', or False."
    )

from . import colortheme as ct
from .options import get_option
from . import utils

try:
    import plotnine as p9
    _HAS_PLOTNINE = True
except ImportError:  # pragma: no cover
    _HAS_PLOTNINE = False


def _require_plotnine():
    if not _HAS_PLOTNINE:
        raise ImportError(
            "The 'plotnine' library is required for .plotnine(); install with `pip install plotnine`."
        )


def _get_ax(ax=None, is_3d: bool = False):
    if ax is not None:
        return ax
    if is_3d:
        fig = plt.figure(figsize=(7, 5))
        return fig.add_subplot(111, projection="3d")
    _, ax = plt.subplots(figsize=(6.5, 4.2))
    return ax


def _resolve_theme(theme: str | ct.colortheme | None, kind: str = "diverging") -> ct.colortheme:
    if theme is None:
        key = {"diverging": "theme_diverging", "sequential": "theme_sequential", "qualitative": "theme_qualitative"}[kind]
        return ct.colortheme(get_option(key))
    return ct.colortheme(theme)


def _sorted_heatmap_vars(imp_df: pd.DataFrame) -> list[str]:
    """Order variables for importance heatmap by descending variable importance."""
    var_scores: dict[str, float] = {}
    for _, row in imp_df.iterrows():
        tags = str(row["term"]).split(":")
        val = float(row["importance"])
        for tag in tags:
            if len(tags) == 1:
                var_scores[tag] = max(var_scores.get(tag, -1.0), val)
            else:
                var_scores[tag] = max(var_scores.get(tag, 0.0), val * 0.5)
    return sorted(var_scores.keys(), key=lambda v: -var_scores[v])


def _resolve_plot_terms(
    estimator: MIDRegressor | MIDExplainer,
    terms: str | list[str] | None,
) -> list[str]:
    if terms is None:
        main = estimator.terms(main_effects=True, interactions=False)
        return main if main else estimator.terms()
    if isinstance(terms, str):
        return [terms]
    return list(terms)


def _parse_plot_term_2d(
    estimator: MIDRegressor | MIDExplainer,
    term: str,
    main_effects: bool,
) -> tuple[bool, str, str, str | None, bool, bool]:
    """Return (is_2d, xtag, ytag, inter_term, include_inter, include_main)."""
    if "*" in term:
        xtag, ytag = [s.strip() for s in term.split("*", 1)]
        inter = f"{xtag}:{ytag}"
        has_inter = any(t in estimator.coefs_ for t in (inter, f"{ytag}:{xtag}"))
        return True, xtag, ytag, (inter if has_inter else None), has_inter, True
    if "+" in term:
        xtag, ytag = [s.strip() for s in term.split("+", 1)]
        return True, xtag, ytag, None, False, True
    if ":" in term:
        xtag, ytag = [s.strip() for s in term.split(":", 1)]
        return True, xtag, ytag, term, True, main_effects
    return False, term, "", None, False, False


def _compute_effect_limits(
    estimator: MIDRegressor | MIDExplainer,
    term_list: list[str],
    limits: tuple[float, float] | Literal["auto"] | None,
    intercept: bool,
    target: int | None,
) -> tuple[float, float] | None:
    if limits is None:
        return None
    if isinstance(limits, (tuple, list, np.ndarray)):
        if len(limits) != 2:
            raise ValueError("limits must be a (min, max) pair, 'auto', or None.")
        return (float(limits[0]), float(limits[1]))
    if limits != "auto":
        raise ValueError("limits must be a (min, max) pair, 'auto', or None.")
    if len(term_list) <= 1:
        return None

    t_idx = 0 if target is None else target
    b_val = float(estimator.intercept_) if estimator.n_outputs_ == 1 else float(estimator.intercept_[t_idx])
    vals: list[float] = []
    for t in term_list:
        if "*" in t or "+" in t:
            _, xtag, ytag, inter_term, inc_inter, _ = _parse_plot_term_2d(estimator, t, True)
            df_x = estimator.main_effects(xtag, target=t_idx)
            df_y = estimator.main_effects(ytag, target=t_idx)
            yc_x = ".effect" if ".effect" in df_x.columns else f".effect_{t_idx}"
            yc_y = ".effect" if ".effect" in df_y.columns else f".effect_{t_idx}"
            vx = df_x[yc_x].to_numpy(dtype=float)
            vy = df_y[yc_y].to_numpy(dtype=float)
            grid_min, grid_max = float(np.nanmin(vx) + np.nanmin(vy)), float(np.nanmax(vx) + np.nanmax(vy))
            if inc_inter and inter_term is not None:
                df_i = estimator.interaction_effects(inter_term, target=t_idx)
                yc_i = ".effect" if ".effect" in df_i.columns else f".effect_{t_idx}"
                vi = df_i[yc_i].to_numpy(dtype=float)
                grid_min += float(np.nanmin(vi))
                grid_max += float(np.nanmax(vi))
            if intercept:
                grid_min += b_val
                grid_max += b_val
            vals.extend([grid_min, grid_max])
            continue
        elif ":" in t:
            df_t = estimator.interaction_effects(t, target=t_idx)
        else:
            df_t = estimator.main_effects(t, target=t_idx)
        y_col = ".effect" if ".effect" in df_t.columns else f".effect_{t_idx}"
        col_vals = df_t[y_col].to_numpy(dtype=float)
        if intercept:
            col_vals = col_vals + b_val
        if len(col_vals) > 0:
            vals.extend([float(np.nanmin(col_vals)), float(np.nanmax(col_vals))])
    if not vals:
        return None
    vmin, vmax = min(vals), max(vals)
    pad = 0.05 * (vmax - vmin) if vmax > vmin else 0.1
    return (vmin - pad, vmax + pad)


# =====================================================================
# Matplotlib-native plotting functions (default .plot())
# =====================================================================

def _plot_single_effect_mpl(
    estimator: MIDRegressor | MIDExplainer,
    term: str,
    style: Literal["effect", "data", "surface"] = "effect",
    theme: str | ct.colortheme | None = None,
    intercept: bool = False,
    main_effects: bool = False,
    data: pd.DataFrame | None = None,
    jitter: float | list[float] = 0.2,
    resolution: int | tuple[int, int] = 60,
    lumped: bool = True,
    target: int | None = None,
    ylim: tuple[float, float] | None = None,
    ax=None,
    **kwargs,
):
    is_2d, xtag, ytag, inter_term, include_inter, eff_main = _parse_plot_term_2d(estimator, term, main_effects)
    lumped = lumped and not eff_main
    t_idx = 0 if target is None else target
    b_val = float(estimator.intercept_) if estimator.n_outputs_ == 1 else float(estimator.intercept_[t_idx])

    if not is_2d:
        enc = estimator._encoder(tag=term, order=1)
        ety = enc.type
        if style == "data":
            if data is None:
                raise ValueError("The 'data' argument is required when style='data'.")
            df_d = data.copy()
            vals = estimator._predict_internal(df_d, output_type="link", terms=[term], target=t_idx)
            if not intercept:
                vals = vals - b_val
            ax = _get_ax(ax)
            x_raw = enc.transform(df_d[term], lumped=lumped) if ety == "factor" else df_d[term].to_numpy(dtype=float)
            if ety == "factor":
                cats = list(x_raw.categories)
                codes = x_raw.codes.astype(float)
                jit = jitter[0] if isinstance(jitter, list) else jitter
                codes_j = codes + np.random.default_rng(0).uniform(-jit, jit, size=len(codes))
                ax.scatter(codes_j, vals, alpha=kwargs.pop("alpha", 0.65), **kwargs)
                ax.set_xticks(range(len(cats)))
                ax.set_xticklabels(cats)
            else:
                ax.scatter(x_raw, vals, alpha=kwargs.pop("alpha", 0.65), **kwargs)
            ax.set_xlabel(term)
            ax.set_ylabel("effect")
            if ylim is not None:
                ax.set_ylim(ylim)
            return ax

        if ety != "factor" or lumped:
            df = estimator.main_effects(term, target=t_idx).copy()
            y_col = ".effect" if ".effect" in df.columns else f".effect_{t_idx}"
        else:
            lvs = enc.olvs
            df = pd.DataFrame({term: pd.Categorical(lvs, categories=lvs)})
            df[".effect"] = estimator._effect(term=term, x=df, target=t_idx)
            y_col = ".effect"
        if intercept:
            df[y_col] = df[y_col] + b_val

        ax = _get_ax(ax)
        if ety == "linear":
            ax.plot(df[term].to_numpy(), df[y_col].to_numpy(), **kwargs)
        elif ety == "constant":
            xval = np.column_stack([enc.breaks[:-1], enc.breaks[1:]]).ravel("C")
            yval = np.repeat(df[y_col].to_numpy(), 2)
            ax.plot(xval, yval, **kwargs)
        else:
            x_labels = df[term].astype(str).tolist()
            ax.bar(x_labels, df[y_col].to_numpy(), **kwargs)
        ax.axhline(b_val if intercept else 0.0, color="#808080", linestyle="--", linewidth=0.8)
        ax.set_xlabel(term)
        ax.set_ylabel("effect")
        if ylim is not None:
            ax.set_ylim(ylim)
        return ax

    enc_ord = 2 if include_inter else 1
    xenc = estimator._encoder(tag=xtag, order=enc_ord)
    yenc = estimator._encoder(tag=ytag, order=enc_ord)
    xety, yety = xenc.type, yenc.type

    if style == "data":
        if data is None:
            raise ValueError("The 'data' argument is required when style='data'.")
        df_d = data.copy()
        terms_sel = []
        if include_inter and inter_term is not None:
            terms_sel.append(estimator._canonical_term(inter_term))
        if eff_main:
            terms_sel.extend([xtag, ytag])
        vals = estimator._predict_internal(df_d, output_type="link", terms=terms_sel, target=t_idx)
        if not intercept:
            vals = vals - b_val
        ax = _get_ax(ax)
        th = _resolve_theme(theme, "diverging")
        vcenter = b_val if intercept else 0.0
        sc_kwargs = {"norm": _make_color_norm(th, vals, vcenter, ylim)}
        xv = xenc.transform(df_d[xtag], lumped=lumped).codes if xety == "factor" else df_d[xtag].to_numpy(dtype=float)
        yv = yenc.transform(df_d[ytag], lumped=lumped).codes if yety == "factor" else df_d[ytag].to_numpy(dtype=float)
        sc = ax.scatter(xv, yv, c=vals, cmap=th.to_cmap(), **sc_kwargs, **kwargs)
        plt.colorbar(sc, ax=ax, label="effect")
        ax.set_xlabel(xtag)
        ax.set_ylabel(ytag)
        return ax

    xres, yres = (resolution, resolution) if isinstance(resolution, int) else resolution
    if xety == "factor":
        xval = np.arange(len(xenc.lvs))
        x_labels = xenc.lvs
        x_eval = pd.Categorical(xenc.lvs, categories=xenc.lvs)
    else:
        xval = np.linspace(xenc.bounds[0], xenc.bounds[1], xres)
        x_labels = None
        x_eval = xval
    if yety == "factor":
        yval = np.arange(len(yenc.lvs))
        y_labels = yenc.lvs
        y_eval = pd.Categorical(yenc.lvs, categories=yenc.lvs)
    else:
        yval = np.linspace(yenc.bounds[0], yenc.bounds[1], yres)
        y_labels = None
        y_eval = yval

    grid_df = pd.DataFrame({
        xtag: np.repeat(x_eval, len(yval)),
        ytag: np.tile(y_eval, len(xval)),
    })
    z = estimator._effect(term=inter_term, x=grid_df, target=t_idx) if (include_inter and inter_term is not None) else np.zeros(len(grid_df), dtype=float)
    if eff_main:
        z = z + estimator._effect(term=xtag, x=grid_df, target=t_idx) + estimator._effect(term=ytag, x=grid_df, target=t_idx)
    if intercept:
        z = z + b_val

    Z = z.reshape(len(xval), len(yval)).T
    X_mesh, Y_mesh = np.meshgrid(xval, yval)
    th = _resolve_theme(theme, "diverging")
    vcenter = b_val if intercept else 0.0
    color_kwargs = {"norm": _make_color_norm(th, Z, vcenter, ylim)}

    if style == "surface":
        ax = _get_ax(ax, is_3d=True)
        surf = ax.plot_surface(X_mesh, Y_mesh, Z, cmap=th.to_cmap(), edgecolor="none", **color_kwargs, **kwargs)
        plt.colorbar(surf, ax=ax, shrink=0.65, pad=0.1, label="effect")
        ax.set_xlabel(xtag)
        ax.set_ylabel(ytag)
        if x_labels is not None:
            ax.set_xticks(xval)
            ax.set_xticklabels(x_labels)
        if y_labels is not None:
            ax.set_yticks(yval)
            ax.set_yticklabels(y_labels)
        return ax

    ax = _get_ax(ax)
    pcm = ax.pcolormesh(X_mesh, Y_mesh, Z, cmap=th.to_cmap(), shading="auto", **color_kwargs, **kwargs)
    plt.colorbar(pcm, ax=ax, label="effect")
    if x_labels is not None:
        ax.set_xticks(xval)
        ax.set_xticklabels(x_labels)
    if y_labels is not None:
        ax.set_yticks(yval)
        ax.set_yticklabels(y_labels)
    ax.set_xlabel(xtag)
    ax.set_ylabel(ytag)
    return ax


def plot_effect(
    estimator: MIDRegressor | MIDExplainer,
    terms: str | list[str] | None = None,
    style: Literal["effect", "data"] = "effect",
    theme: str | ct.colortheme | None = None,
    intercept: bool = False,
    main_effects: bool = False,
    data: pd.DataFrame | None = None,
    jitter: float | list[float] = 0.2,
    resolution: int | tuple[int, int] = 60,
    lumped: bool = True,
    target: int | None = None,
    limits: tuple[float, float] | Literal["auto"] | None = "auto",
    ncols: int = 3,
    legend: str | bool | None = None,
    ax=None,
    **kwargs,
):
    """Plot MID Component Functions.

    Parameters
    ----------
    estimator : MIDRegressor or MIDExplainer
        Fitted MID model.
    terms : str, list of str, or None, default=None
        Term name(s) to plot. Defaults to all main effects.
    style : {'effect', 'data'}, default='effect'
        Plotting style.
    theme : str, matplotlib.colors.Colormap, colortheme, or None, default=None
        Color theme name, Matplotlib colormap, or :class:`colortheme` instance.
    intercept : bool, default=False
        Whether to add the model intercept.
    main_effects : bool, default=False
        Whether to include parent main effects in 2-way interaction plots.
    data : pandas.DataFrame or None, default=None
        Data used when ``style='data'``.
    jitter : float or list of float, default=0.2
        Jitter width for categorical predictors when ``style='data'``.
    resolution : int or tuple of (int, int), default=60
        Evaluation grid resolution for 2-way interactions.
    lumped : bool, default=True
        Whether to use lumped factor levels.
    target : int or None, default=None
        Target output index for multi-output models.
    limits : tuple of (float, float), 'auto', or None, default='auto'
        Shared y-axis / color range across plots. When ``'auto'`` and multiple
        terms are plotted, all panels share a common range so smaller effects
        appear proportionally smaller. Pass ``None`` for independent scales.
    ncols : int, default=3
        Maximum number of columns when plotting multiple terms.
    ax : matplotlib.axes.Axes or None, default=None
        Target Axes (single-term plots only).
    """
    style = utils.match_arg(style, ["effect", "data"])
    return _plot_effect_impl(
        estimator=estimator,
        terms=terms,
        style=style,
        theme=theme,
        intercept=intercept,
        main_effects=main_effects,
        data=data,
        jitter=jitter,
        resolution=resolution,
        lumped=lumped,
        target=target,
        limits=limits,
        ncols=ncols,
        legend=legend,
        ax=ax,
        **kwargs,
    )


def _plot_effect_impl(
    estimator: MIDRegressor | MIDExplainer,
    terms: str | list[str] | None = None,
    style: Literal["effect", "data", "surface"] = "effect",
    theme: str | ct.colortheme | None = None,
    intercept: bool = False,
    main_effects: bool = False,
    data: pd.DataFrame | None = None,
    jitter: float | list[float] = 0.2,
    resolution: int | tuple[int, int] = 60,
    lumped: bool = True,
    target: int | None = None,
    limits: tuple[float, float] | Literal["auto"] | None = "auto",
    ncols: int = 3,
    legend: str | bool | None = None,
    ax=None,
    **kwargs,
):
    term_list = _resolve_plot_terms(estimator, terms=terms)
    resolved_limits = _compute_effect_limits(
        estimator=estimator,
        term_list=term_list,
        limits=limits,
        intercept=intercept,
        target=target,
    )
    if len(term_list) == 1:
        res_ax = _plot_single_effect_mpl(
            estimator=estimator,
            term=term_list[0],
            style=style,
            theme=theme,
            intercept=intercept,
            main_effects=main_effects,
            data=data,
            jitter=jitter,
            resolution=resolution,
            lumped=lumped,
            target=target,
            ylim=resolved_limits,
            ax=ax,
            **kwargs,
        )
        _apply_legend_mpl(res_ax, legend)
        return res_ax

    n = len(term_list)
    nc = min(max(1, ncols), n)
    nr = ceil(n / nc)
    fig = plt.figure(figsize=(4.8 * nc, 3.8 * nr))
    axes = []
    for i, t in enumerate(term_list):
        is_3d = style == "surface" and (":" in t or "*" in t or "+" in t)
        sub_ax = fig.add_subplot(nr, nc, i + 1, projection="3d" if is_3d else None)
        _plot_single_effect_mpl(
            estimator=estimator,
            term=t,
            style=style,
            theme=theme,
            intercept=intercept,
            main_effects=main_effects,
            data=data,
            jitter=jitter,
            resolution=resolution,
            lumped=lumped,
            target=target,
            ylim=resolved_limits,
            ax=sub_ax,
            **kwargs,
        )
        _apply_legend_mpl(sub_ax, legend)
        axes.append(sub_ax)
    fig.tight_layout()
    return np.asarray(axes, dtype=object)


def persp(
    estimator: MIDRegressor | MIDExplainer,
    terms: str | list[str] | None = None,
    theme: str | ct.colortheme | None = None,
    intercept: bool = False,
    main_effects: bool = False,
    resolution: int | tuple[int, int] = 40,
    target: int | None = None,
    limits: tuple[float, float] | Literal["auto"] | None = "auto",
    ncols: int = 3,
    ax=None,
    **kwargs,
):
    """Perspective 3D Surface Plots of MID Component Functions.

    Parameters
    ----------
    estimator : MIDRegressor or MIDExplainer
        Fitted MID model.
    terms : str, list of str, or None, default=None
        Two-way interaction term(s) to plot. Defaults to all interaction terms.
    theme : str, matplotlib.colors.Colormap, colortheme, or None, default=None
        Color theme name, Matplotlib colormap, or :class:`colortheme` instance.
    intercept : bool, default=False
        Whether to add the model intercept to the plotted surface.
    main_effects : bool, default=False
        Whether to include lower-order main effects in the surface.
    resolution : int or tuple of (int, int), default=40
        Grid resolution along each axis.
    target : int or None, default=None
        Target output index for multi-output models.
    limits : tuple of (float, float), 'auto', or None, default='auto'
        Shared z-axis limits across subplots.
    ncols : int, default=3
        Number of columns in the subplot grid.
    ax : matplotlib.axes.Axes or None, default=None
        Optional 3D axes to draw into.
    **kwargs
        Additional keyword arguments passed to ``plot_surface``.

    Returns
    -------
    matplotlib.axes.Axes or numpy.ndarray of Axes
        The created 3D axes.
    """
    if terms is None:
        inter_terms = estimator.terms(main_effects=False, interactions=True)
        if not inter_terms:
            raise ValueError("No two-way interaction terms found in the model.")
        terms = inter_terms
    return _plot_effect_impl(
        estimator=estimator,
        terms=terms,
        style="surface",
        theme=theme,
        intercept=intercept,
        main_effects=main_effects,
        resolution=resolution,
        target=target,
        limits=limits,
        ncols=ncols,
        ax=ax,
        **kwargs,
    )


def plot_importance(
    importance: MIDImportance,
    style: Literal["barplot", "heatmap", "boxplot"] = "barplot",
    theme: str | ct.colortheme | None = None,
    terms: list[str] | None = None,
    max_nterms: int | None = 30,
    legend: str | bool | None = None,
    ax=None,
    **kwargs,
):
    """Plot Term and Variable Importance.

    Parameters
    ----------
    importance : MIDImportance
        Importance object computed via :class:`MIDImportance`.
    style : {'barplot', 'heatmap', 'boxplot'}, default='barplot'
        Visualization style.
    theme : str, matplotlib.colors.Colormap, colortheme, or None, default=None
        Color theme name, Matplotlib colormap, or :class:`colortheme` instance.
    terms : list of str or None, default=None
        Subset of terms to display.
    max_nterms : int or None, default=30
        Maximum number of terms to show (ignored for ``style='heatmap'``).
    legend : str, bool, or None, default=None
        Legend position (e.g., ``'top'``, ``'bottom'``, ``'left'``, ``'right'``,
        ``'none'``) or ``False`` to hide.
    ax : matplotlib.axes.Axes or None, default=None
        Optional axes to draw into.
    **kwargs
        Additional keyword arguments passed to the underlying Matplotlib plot.

    Returns
    -------
    matplotlib.axes.Axes
        The Matplotlib axes containing the plot.
    """
    style = utils.match_arg(style, ["barplot", "heatmap", "boxplot"])
    imp_df = importance.importance.copy()
    if terms is not None:
        imp_df = imp_df[imp_df["term"].isin(terms)]
    if style != "heatmap" and max_nterms is not None:
        imp_df = imp_df.head(max_nterms)

    ax = _get_ax(ax)
    if style == "barplot":
        from matplotlib.cm import ScalarMappable
        from matplotlib.patches import Patch

        df_plot = imp_df.iloc[::-1]
        color_override = kwargs.pop("color", None)
        if color_override is not None:
            ax.barh(df_plot["term"], df_plot["importance"], color=color_override, **kwargs)
        elif theme is not None:
            th = _resolve_theme(theme, "sequential")
            if th.theme_type == "qualitative":
                orders = sorted(df_plot["order"].unique())
                ord_pal = th.palette(len(orders))
                ord_map = dict(zip(orders, ord_pal))
                cols = [ord_map[o] for o in df_plot["order"]]
                ax.barh(df_plot["term"], df_plot["importance"], color=cols, **kwargs)
                handles = [Patch(facecolor=ord_map[o], label=f"order {o}") for o in orders]
                ax.legend(handles=handles, title="order", frameon=False)
            else:
                vals = df_plot["importance"].to_numpy(dtype=float)
                norm = _make_color_norm(th, vals, vcenter=0.0)
                cmap = th.to_cmap()
                cols = [cmap(norm(v)) for v in vals]
                ax.barh(df_plot["term"], df_plot["importance"], color=cols, **kwargs)
                sm = ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array([])
                plt.colorbar(sm, ax=ax, label="importance")
        else:
            ax.barh(df_plot["term"], df_plot["importance"], color="#2B5C8F", **kwargs)
        ax.set_xlabel(f"importance ({importance.measure})")
    elif style == "heatmap":
        vars_u = _sorted_heatmap_vars(imp_df)
        mat = np.zeros((len(vars_u), len(vars_u)), dtype=float)
        idx_map = {v: i for i, v in enumerate(vars_u)}
        for _, row in imp_df.iterrows():
            tags = str(row["term"]).split(":")
            a = tags[0]
            b = tags[1] if len(tags) > 1 else tags[0]
            i, j = idx_map[a], idx_map[b]
            mat[i, j] = mat[j, i] = float(row["importance"])
        th = _resolve_theme(theme if theme is not None else "grayscale", "sequential")
        hm_kwargs = dict(kwargs)
        if "norm" not in hm_kwargs and "vmin" not in hm_kwargs and "vmax" not in hm_kwargs:
            hm_kwargs["norm"] = _make_color_norm(th, mat, vcenter=0.0)
        im = ax.imshow(mat, cmap=th.to_cmap(), aspect="auto", **hm_kwargs)
        plt.colorbar(im, ax=ax, label="importance")
        ax.set_xticks(range(len(vars_u)))
        ax.set_xticklabels(vars_u, rotation=45, ha="right")
        ax.set_yticks(range(len(vars_u)))
        ax.set_yticklabels(vars_u)
    elif style == "boxplot":
        from matplotlib.cm import ScalarMappable
        from matplotlib.patches import Patch

        sel = imp_df["term"].tolist()[::-1]
        data_boxes = [importance.predictions[t].to_numpy() for t in sel]
        if theme is not None:
            th = _resolve_theme(theme, "qualitative")
            pa = kwargs.pop("patch_artist", True)
            bp = ax.boxplot(data_boxes, vert=False, tick_labels=sel, patch_artist=pa, **kwargs)
            if th.theme_type == "qualitative":
                ord_map_term = dict(zip(imp_df["term"], imp_df["order"]))
                orders = sorted(imp_df["order"].unique())
                ord_pal = th.palette(len(orders))
                ord_col = dict(zip(orders, ord_pal))
                cols = [ord_col[ord_map_term[t]] for t in sel]
                if pa:
                    for patch, col in zip(bp["boxes"], cols):
                        patch.set_facecolor(col)
                handles = [Patch(facecolor=ord_col[o], label=f"order {o}") for o in orders]
                ax.legend(handles=handles, title="order", frameon=False)
            else:
                imp_map = dict(zip(imp_df["term"], imp_df["importance"]))
                vals = np.array([imp_map[t] for t in sel], dtype=float)
                norm = _make_color_norm(th, vals, vcenter=0.0)
                cmap = th.to_cmap()
                cols = [cmap(norm(v)) for v in vals]
                if pa:
                    for patch, col in zip(bp["boxes"], cols):
                        patch.set_facecolor(col)
                sm = ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array([])
                plt.colorbar(sm, ax=ax, label="importance")
        else:
            ax.boxplot(data_boxes, vert=False, tick_labels=sel, **kwargs)
        ax.axvline(0.0, color="#808080", linestyle="--", linewidth=0.8)
        ax.set_xlabel("effect")
    _apply_legend_mpl(ax, legend)
    return ax


def _prepare_breakdown_data(
    breakdown: MIDBreakdown,
    terms: list[str] | None = None,
    max_nterms: int | None = 15,
    others: str = "others",
) -> pd.DataFrame:
    brk_df = breakdown.breakdown.copy()
    others_val = 0.0
    use_others = False
    if terms is not None:
        in_t = brk_df["term"].isin(terms)
        others_val += float(brk_df[~in_t]["effect"].sum())
        if not brk_df[~in_t].empty:
            use_others = True
        brk_df = brk_df[in_t].copy()
    if max_nterms is not None and len(brk_df) > max_nterms:
        others_val += float(brk_df.iloc[max_nterms - 1 :]["effect"].sum())
        brk_df = brk_df.head(max_nterms - 1).copy()
        use_others = True
    if use_others:
        brk_df = pd.concat([brk_df, pd.DataFrame({"term": [others], "effect": [others_val], "order": [1]})], ignore_index=True)
    return brk_df


def plot_breakdown(
    breakdown: MIDBreakdown,
    style: Literal["waterfall", "barplot"] = "waterfall",
    theme: str | ct.colortheme | None = None,
    terms: list[str] | None = None,
    max_nterms: int | None = 15,
    others: str = "others",
    connectors: bool | dict = True,
    legend: str | bool | None = None,
    ax=None,
    **kwargs,
):
    """Plot Prediction Breakdowns.

    Parameters
    ----------
    breakdown : MIDBreakdown
        Breakdown object computed via :class:`MIDBreakdown`.
    style : {'waterfall', 'barplot'}, default='waterfall'
        Visualization style.
    theme : str, colortheme, or None, default=None
        Qualitative color theme for positive and negative contributions.
    terms : list of str or None, default=None
        Subset of terms to display.
    max_nterms : int or None, default=15
        Maximum number of top terms to show; remaining terms are aggregated into ``others``.
    others : str, default='others'
        Label for aggregated remaining terms.
    connectors : bool or dict, default=True
        Whether to draw waterfall connector lines, or a dict of line style kwargs.
    legend : str, bool, or None, default=None
        Legend position or ``False`` to hide.
    ax : matplotlib.axes.Axes or None, default=None
        Optional axes to draw into.
    **kwargs
        Additional keyword arguments passed to ``barh``.

    Returns
    -------
    matplotlib.axes.Axes
        The Matplotlib axes containing the plot.
    """
    from matplotlib.patches import Patch

    style = utils.match_arg(style, ["waterfall", "barplot"])
    brk_df = _prepare_breakdown_data(breakdown, terms=terms, max_nterms=max_nterms, others=others)
    df_plot = brk_df.iloc[::-1].reset_index(drop=True)
    color_override = kwargs.pop("color", None)
    if color_override is not None:
        colors = color_override
        pos_col = neg_col = None
    else:
        th = _resolve_theme(theme if theme is not None else "ukiyoe", "qualitative")
        pos_col, neg_col = th.palette(2)
        colors = [pos_col if v >= 0 else neg_col for v in df_plot["effect"]]

    ax = _get_ax(ax)
    if style == "waterfall":
        intercept = breakdown.intercept
        cs = np.cumsum(np.r_[intercept, brk_df["effect"].to_numpy()])
        starts = cs[:-1][::-1]
        widths = brk_df["effect"].to_numpy()[::-1]
        y_pos = np.arange(len(df_plot))
        ax.axvline(intercept, color="#666666", linestyle="--", linewidth=0.9)
        if connectors and len(y_pos) > 1:
            conn_kw = {"color": "#666666", "linestyle": "-", "linewidth": 0.9, "zorder": 1}
            if isinstance(connectors, dict):
                conn_kw.update(connectors)
            ax.vlines(
                cs[1:-1][::-1],
                y_pos[:-1] - 0.325,
                y_pos[1:] + 0.325,
                **conn_kw,
            )
        ax.barh(y_pos, widths, left=starts, color=colors, height=0.65, zorder=2, **kwargs)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_plot["term"])
        ax.set_xlabel("yhat (link)")
        x_lo = float(min(np.min(cs), intercept))
        x_hi = float(max(np.max(cs), intercept))
    else:
        ax.axvline(0.0, color="#808080", linestyle="--", linewidth=0.8)
        ax.barh(df_plot["term"], df_plot["effect"], color=colors, **kwargs)
        ax.set_xlabel("effect")
        x_lo = float(min(0.0, df_plot["effect"].min()))
        x_hi = float(max(0.0, df_plot["effect"].max()))

    span = x_hi - x_lo
    pad = 0.08 * span if span > 0 else 0.5
    ax.set_xlim(x_lo - pad, x_hi + pad)

    legend_handles = []
    if pos_col is not None and neg_col is not None:
        if (df_plot["effect"] >= 0).any():
            legend_handles.append(Patch(facecolor=pos_col, label="positive"))
        if (df_plot["effect"] < 0).any():
            legend_handles.append(Patch(facecolor=neg_col, label="negative"))
    if legend_handles:
        ax.legend(handles=legend_handles, frameon=False)
    _apply_legend_mpl(ax, legend)
    return ax


def _prepare_conditional_data(
    conditional: MIDConditional,
    style: Literal["ice", "centered"] = "ice",
    reference: int = 0,
    sample: list[Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    style = utils.match_arg(style, ["ice", "centered"])
    variable = conditional.variable
    obs_df = conditional.observed.copy()
    con_df = conditional.conditional.copy()
    values = conditional.values
    yvar = "yhat"

    if style == "centered":
        ref_idx = min(len(values) - 1, max(0, reference if reference >= 0 else len(values) + reference))
        ref = values[ref_idx]
        ref_df = con_df.loc[con_df[variable] == ref, [".id", yvar]].rename(columns={yvar: "yref"})
        obs_df = pd.merge(obs_df, ref_df, on=".id")
        con_df = pd.merge(con_df, ref_df, on=".id")
        obs_df[yvar] = obs_df[yvar] - obs_df["yref"]
        con_df[yvar] = con_df[yvar] - con_df["yref"]

    if sample is not None:
        obs_df = obs_df[obs_df[".id"].isin(sample)]
        con_df = con_df[con_df[".id"].isin(sample)]

    pd_curve = con_df.groupby(variable, as_index=False)[yvar].mean()
    return obs_df, con_df, pd_curve


def plot_conditional(
    conditional: MIDConditional,
    style: Literal["ice", "centered"] = "ice",
    theme: str | ct.colortheme | None = None,
    reference: int = 0,
    points: bool = True,
    sample: list[Any] | None = None,
    legend: str | bool | None = None,
    ax=None,
    **kwargs,
):
    """Plot Conditional Expectations.

    Parameters
    ----------
    conditional : MIDConditional
        Conditional expectation object computed via :class:`MIDConditional`.
    style : {'ice', 'centered'}, default='ice'
        Plot raw ICE curves (``'ice'``) or centered ICE curves (``'centered'``).
    theme : str, matplotlib.colors.Colormap, colortheme, or None, default=None
        Color theme name, Matplotlib colormap, or :class:`colortheme` instance.
        When specified, two colors are sampled from the theme for the ICE curves
        and the mean (PDP) curve. When ``None``, default colors are used
        (``'#2B5C8F'`` and ``'#D64550'``).
    reference : int, default=0
        Grid point index used as reference when ``style='centered'``.
    points : bool, default=True
        Whether to overlay observed data points.
    sample : list or None, default=None
        Optional subset of observation IDs (``.id``) to plot.
    legend : str, bool, or None, default=None
        Legend position or ``False`` to hide.
    ax : matplotlib.axes.Axes or None, default=None
        Optional axes to draw into.
    **kwargs
        Additional keyword arguments passed to ``ax.plot``.

    Returns
    -------
    matplotlib.axes.Axes
        The Matplotlib axes containing the plot.
    """
    variable = conditional.variable
    yvar = "yhat"
    obs_df, con_df, pd_curve = _prepare_conditional_data(
        conditional, style=style, reference=reference, sample=sample
    )

    ax = _get_ax(ax)
    if theme is not None:
        th = _resolve_theme(theme, "qualitative")
        cols = th.palette(2)
        default_ice_color, mean_color = cols[0], cols[1]
    else:
        default_ice_color, mean_color = "#2B5C8F", "#D64550"
    alpha = kwargs.pop("alpha", 0.35)
    color = kwargs.pop("color", default_ice_color)
    for _, grp in con_df.groupby(".id", sort=False):
        ax.plot(grp[variable], grp[yvar], color=color, alpha=alpha, linewidth=1.0, **kwargs)
    ax.plot(pd_curve[variable], pd_curve[yvar], color=mean_color, linewidth=2.2, label="mean (PDP)")
    if points:
        ax.scatter(obs_df[variable], obs_df[yvar], color="#1A1A1A", s=12, alpha=0.55)
    ax.set_xlabel(variable)
    ax.set_ylabel(yvar)
    ax.legend(frameon=False)
    _apply_legend_mpl(ax, legend)
    return ax


def plot_sensitivity(
    sensitivity: MIDSensitivity,
    style: Literal["barplot", "heatmap", "correlation"] = "barplot",
    theme: str | ct.colortheme | None = None,
    max_nterms: int | None = 20,
    legend: str | bool | None = None,
    ax=None,
    **kwargs,
):
    """Plot Sensitivity Indices.

    Parameters
    ----------
    sensitivity : MIDSensitivity
        Sensitivity object computed via :class:`MIDSensitivity`.
    style : {'barplot', 'heatmap', 'correlation'}, default='barplot'
        Visualization style.
    theme : str, matplotlib.colors.Colormap, colortheme, or None, default=None
        Color theme name, Matplotlib colormap, or :class:`colortheme` instance.
    max_nterms : int or None, default=20
        Maximum number of terms to display.
    legend : str, bool, or None, default=None
        Legend position or ``False`` to hide.
    ax : matplotlib.axes.Axes or None, default=None
        Optional axes to draw into.
    **kwargs
        Additional keyword arguments passed to the underlying Matplotlib plot.

    Returns
    -------
    matplotlib.axes.Axes
        The Matplotlib axes containing the plot.
    """
    style = utils.match_arg(style, ["barplot", "heatmap", "correlation"])
    df = sensitivity.sensitivity.copy()
    ax = _get_ax(ax)
    if style == "correlation":
        corr_df = sensitivity.correlation
        if max_nterms is not None and len(corr_df) > max_nterms:
            sel = df["term"].head(max_nterms).tolist()
            corr_df = corr_df.loc[sel, sel]
        labels = corr_df.columns.tolist()
        mat = corr_df.to_numpy(dtype=float)
        th = _resolve_theme(theme if theme is not None else "azurerose", "diverging")
        hm_kwargs = dict(kwargs)
        if "norm" not in hm_kwargs and "vmin" not in hm_kwargs and "vmax" not in hm_kwargs:
            hm_kwargs["norm"] = _make_color_norm(th, mat, vcenter=0.0, ylim=(-1.0, 1.0))
        im = ax.imshow(mat, cmap=th.to_cmap(), aspect="auto", **hm_kwargs)
        plt.colorbar(im, ax=ax, label="correlation")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        return ax
    if style == "heatmap":
        imp_like = df[["term", "order", "total"]].rename(columns={"total": "importance"})
        vars_u = _sorted_heatmap_vars(imp_like)
        mat = np.zeros((len(vars_u), len(vars_u)), dtype=float)
        idx_map = {v: i for i, v in enumerate(vars_u)}
        for _, row in df.iterrows():
            tags = str(row["term"]).split(":")
            a = tags[0]
            b = tags[1] if len(tags) > 1 else tags[0]
            i, j = idx_map[a], idx_map[b]
            mat[i, j] = mat[j, i] = float(row["total"])
        th = _resolve_theme(theme if theme is not None else "grayscale", "sequential")
        hm_kwargs = dict(kwargs)
        if "norm" not in hm_kwargs and "vmin" not in hm_kwargs and "vmax" not in hm_kwargs:
            hm_kwargs["norm"] = _make_color_norm(th, mat, vcenter=0.0)
        im = ax.imshow(mat, cmap=th.to_cmap(), aspect="auto", **hm_kwargs)
        plt.colorbar(im, ax=ax, label="total sensitivity")
        ax.set_xticks(range(len(vars_u)))
        ax.set_xticklabels(vars_u, rotation=45, ha="right")
        ax.set_yticks(range(len(vars_u)))
        ax.set_yticklabels(vars_u)
        return ax

    if max_nterms is not None:
        df = df.head(max_nterms)
    df_plot = df.iloc[::-1].reset_index(drop=True)

    color_override = kwargs.pop("color", None)
    if color_override is not None:
        if isinstance(color_override, (list, tuple)) and len(color_override) == 2 and not isinstance(color_override[0], (int, float)):
            c_su, c_sc = color_override[0], color_override[1]
        else:
            c_su = c_sc = color_override
    else:
        th = _resolve_theme(theme if theme is not None else "ukiyoe", "qualitative")
        c_su, c_sc = th.palette(2)
    y_pos = np.arange(len(df_plot))
    s_vals = df_plot["structural"].to_numpy(dtype=float)
    c_vals = df_plot["correlative"].to_numpy(dtype=float)
    left_corr = np.where(c_vals >= 0.0, np.maximum(0.0, s_vals), np.minimum(0.0, s_vals))
    ax.barh(y_pos, s_vals, color=c_su, label="structural", **kwargs)
    ax.barh(y_pos, c_vals, left=left_corr, color=c_sc, label="correlative", **kwargs)
    ax.axvline(0.0, color="#808080", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["term"])
    ax.set_xlabel("Sensitivity Index")
    ax.legend(frameon=False)
    _apply_legend_mpl(ax, legend)
    return ax


def _resolve_midlist_style_and_colors(
    midlist: MIDList,
    style: Literal["auto", "basic", "series"] = "auto",
    theme: str | ct.colortheme | None = None,
    colorbar: bool | None = None,
):
    from matplotlib.colors import Normalize
    from .api import MIDImportance, MIDSensitivity, MIDBreakdown

    style_norm = utils.match_arg(style, ["auto", "basic", "series"])

    num_vals: list[float] = []
    labels_numeric = len(midlist.labels) > 0
    for lbl in midlist.labels:
        try:
            v = float(lbl)
            if not np.isfinite(v):
                labels_numeric = False
                break
            num_vals.append(v)
        except (TypeError, ValueError):
            labels_numeric = False
            break

    is_table_type = len(midlist) > 0 and isinstance(midlist[0], (MIDImportance, MIDSensitivity, MIDBreakdown))
    if style_norm == "auto":
        if is_table_type and labels_numeric and len(midlist) >= 4:
            eff_style = "series"
        else:
            eff_style = "basic"
    else:
        eff_style = style_norm

    use_cbar = (labels_numeric and len(midlist) >= 2) if colorbar is None else bool(colorbar)
    x_vals = np.asarray(num_vals, dtype=float) if labels_numeric else np.arange(len(midlist), dtype=float)

    if eff_style == "basic" and use_cbar and not is_table_type:
        th = _resolve_theme(theme if theme is not None else "neon", "sequential")
        vmin, vmax = float(np.min(x_vals)), float(np.max(x_vals))
        if vmin == vmax:
            vmax = vmin + 1.0
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap = th.to_cmap()
        cols = [cmap(norm(v)) for v in x_vals]
        return eff_style, cols, True, norm, cmap, x_vals, labels_numeric

    th = _resolve_theme(theme if theme is not None else "ukiyoe", "qualitative")
    cols = th.palette(len(midlist))
    return eff_style, cols, False, None, None, x_vals, labels_numeric


def _model_intercept_scalar(model) -> float:
    b = getattr(model, "intercept_", 0.0)
    if isinstance(b, np.ndarray):
        return float(b.ravel()[0])
    return float(b)


def _series_x_numeric(series: pd.Series) -> np.ndarray:
    if isinstance(series.dtype, pd.IntervalDtype):
        return series.array.mid.to_numpy(dtype=float)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def plot_midlist(
    midlist: MIDList,
    terms: str | list[str] | None = None,
    style: Literal["auto", "basic", "series"] = "auto",
    theme: str | ct.colortheme | None = None,
    intercept: bool = False,
    limits: tuple[float, float] | Literal["auto"] | None = "auto",
    ncols: int = 3,
    legend: str | bool | None = None,
    colorbar: bool | None = None,
    ax=None,
    **kwargs,
):
    """Compare MID Collection Objects.

    Parameters
    ----------
    midlist : MIDList
        Collection of MID models or post-hoc evaluation objects.
    terms : str, list of str, or None, default=None
        Term(s) to plot when ``midlist`` contains MID models.
    style : {'auto', 'basic', 'series'}, default='auto'
        Collection visualization style.

        - ``'basic'``: Plots each model/item overlaid by feature (for models and
          conditional expectations) or grouped horizontal bars (for importance,
          sensitivity, and breakdowns).
        - ``'series'``: Places the collection models (e.g., time points) on the
          horizontal axis and maps feature values (or terms) to color.
        - ``'auto'``: Selects ``'series'`` for numeric-labeled table collections
          with 4+ items, and ``'basic'`` otherwise (automatically using a
          continuous colorbar when model labels are numeric and ``len >= 4``).
    theme : str, matplotlib.colors.Colormap, colortheme, or None, default=None
        Color theme name, Matplotlib colormap, or :class:`colortheme` instance.
    intercept : bool, default=False
        Whether to add each model's intercept to its component effects
        (useful for ``style='series'`` on survival or probability curves).
    limits : tuple of (float, float), 'auto', or None, default='auto'
        Shared y-axis limits when plotting multiple terms.
    ncols : int, default=3
        Number of columns in the subplot grid.
    legend : str, bool, or None, default=None
        Legend position or ``False`` to hide.
    colorbar : bool or None, default=None
        Optional override to force or suppress a continuous colorbar in
        ``style='basic'``.
    ax : matplotlib.axes.Axes or None, default=None
        Optional axes to draw into.
    **kwargs
        Additional keyword arguments passed to the underlying Matplotlib plot.

    Returns
    -------
    matplotlib.axes.Axes or numpy.ndarray of Axes
        The created Matplotlib axes.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from .api import MIDRegressor, _MIDTargetView, MIDImportance, MIDBreakdown, MIDConditional, MIDSensitivity
    if len(midlist) == 0:
        raise ValueError("MIDList is empty.")
    first = midlist[0]
    eff_style, cols, use_cbar, norm, cmap, x_vals, labels_numeric = _resolve_midlist_style_and_colors(
        midlist, style=style, theme=theme, colorbar=colorbar
    )
    hide_legend = legend is False or (isinstance(legend, str) and legend.lower() == "none")

    if isinstance(first, (MIDRegressor, _MIDTargetView)):
        term_list = _resolve_plot_terms(first, terms=terms)
        if eff_style == "basic" and len(term_list) == 1 and ":" in term_list[0]:
            t = term_list[0]
            fig, axes = plt.subplots(1, len(midlist), figsize=(5.2 * len(midlist), 4.0), squeeze=False)
            for idx, (lbl, model) in enumerate(zip(midlist.labels, midlist.items)):
                _plot_single_effect_mpl(model, term=t, intercept=intercept, ax=axes[0, idx], **kwargs)
            return axes

        # Filter to 1D terms for series / line comparison
        plottable_terms = [t for t in term_list if ":" not in t] if eff_style == "series" else term_list
        if not plottable_terms:
            raise ValueError("No plottable 1D terms found in MIDList.")

        ylim = None
        if isinstance(limits, (tuple, list, np.ndarray)):
            ylim = (float(limits[0]), float(limits[1]))
        elif limits == "auto" and len(plottable_terms) > 1:
            vals = []
            for t in plottable_terms:
                for model in midlist.items:
                    if t in model.terms():
                        df_t = model.main_effects(t) if ":" not in t else model.interaction_effects(t)
                        y_col = ".effect" if ".effect" in df_t.columns else ".effect_0"
                        v = df_t[y_col].to_numpy(dtype=float)
                        if intercept:
                            v = v + _model_intercept_scalar(model)
                        if len(v) > 0:
                            vals.extend([float(np.nanmin(v)), float(np.nanmax(v))])
            if vals:
                vmin, vmax = min(vals), max(vals)
                pad = 0.05 * (vmax - vmin) if vmax > vmin else 0.1
                ylim = (vmin - pad, vmax + pad)

        def _draw_one_term_basic(target_ax, t: str) -> None:
            enc_t = first._encoder(tag=t, order=1)
            if enc_t.type == "factor":
                levels = list(enc_t.lvs)
                x_pos = np.arange(len(levels), dtype=float)
                m_cnt = len(midlist.items)
                bar_w = 0.8 / max(1, m_cnt)
                for idx, (lbl, model, c) in enumerate(zip(midlist.labels, midlist.items, cols)):
                    if t in model.terms():
                        df = model.main_effects(t)
                        val_map = dict(zip(df[t].astype(str), df[".effect"].to_numpy(dtype=float)))
                        y_vals = np.array([val_map.get(str(lv), 0.0) for lv in levels], dtype=float)
                        if intercept:
                            y_vals = y_vals + _model_intercept_scalar(model)
                        offset = (idx - 0.5 * (m_cnt - 1)) * bar_w
                        target_ax.bar(x_pos + offset, y_vals, width=bar_w, label=lbl, color=c, **kwargs)
                target_ax.set_xticks(x_pos)
                target_ax.set_xticklabels(levels)
            else:
                for lbl, model, c in zip(midlist.labels, midlist.items, cols):
                    if t in model.terms():
                        df = model.main_effects(t)
                        x_arr = _series_x_numeric(df[t])
                        y_vals = df[".effect"].to_numpy(dtype=float)
                        if intercept:
                            y_vals = y_vals + _model_intercept_scalar(model)
                        target_ax.plot(x_arr, y_vals, label=lbl, color=c, **kwargs)
            if not intercept:
                target_ax.axhline(0.0, color="#808080", linestyle="--", linewidth=0.8)
            target_ax.set_xlabel(t)
            target_ax.set_ylabel("effect")
            if ylim is not None:
                target_ax.set_ylim(ylim)
            if use_cbar:
                if not hide_legend:
                    sm = ScalarMappable(norm=norm, cmap=cmap)
                    sm.set_array([])
                    target_ax.figure.colorbar(sm, ax=target_ax)
            else:
                target_ax.legend(frameon=False)
                _apply_legend_mpl(target_ax, legend)

        def _draw_one_term_series(target_ax, t: str) -> None:
            enc_t = first._encoder(tag=t, order=1)
            dfs = []
            x_idx_list = []
            for idx, model in enumerate(midlist.items):
                if t in model.terms():
                    df_m = model.main_effects(t).copy()
                    y_vals = df_m[".effect"].to_numpy(dtype=float)
                    if intercept:
                        y_vals = y_vals + _model_intercept_scalar(model)
                    df_m[".y"] = y_vals
                    df_m[".x_model"] = float(x_vals[idx])
                    dfs.append(df_m)
                    x_idx_list.append(idx)
            if not dfs:
                return
            combined = pd.concat(dfs, ignore_index=True)
            if enc_t.type == "factor":
                levels = list(dict.fromkeys(combined[t].astype(str).tolist()))
                th_q = _resolve_theme(theme if theme is not None else "ukiyoe", "qualitative")
                f_cols = th_q.palette(len(levels))
                for lv, fc in zip(levels, f_cols):
                    sub = combined[combined[t].astype(str) == lv].sort_values(".x_model")
                    target_ax.plot(sub[".x_model"], sub[".y"], label=lv, color=fc, **kwargs)
                if not hide_legend:
                    target_ax.legend(title=t, frameon=False)
                    _apply_legend_mpl(target_ax, legend)
            else:
                combined[".feat_num"] = _series_x_numeric(combined[t])
                fvals = combined[".feat_num"].to_numpy(dtype=float)
                fmin, fmax = float(np.nanmin(fvals)), float(np.nanmax(fvals))
                if fmin == fmax:
                    fmax = fmin + 1.0
                norm_f = Normalize(vmin=fmin, vmax=fmax)
                th_s = _resolve_theme(theme if theme is not None else "neon", "sequential")
                cmap_f = th_s.to_cmap()
                for feat_val, grp in combined.groupby(".feat_num", sort=True):
                    grp_s = grp.sort_values(".x_model")
                    target_ax.plot(grp_s[".x_model"], grp_s[".y"], color=cmap_f(norm_f(float(feat_val))), **kwargs)
                if not hide_legend:
                    sm_f = ScalarMappable(norm=norm_f, cmap=cmap_f)
                    sm_f.set_array([])
                    target_ax.figure.colorbar(sm_f, ax=target_ax, label=t)
            if not intercept:
                target_ax.axhline(0.0, color="#808080", linestyle="--", linewidth=0.8)
            if not labels_numeric:
                target_ax.set_xticks(x_vals)
                target_ax.set_xticklabels(midlist.labels)
            target_ax.set_xlabel("model")
            target_ax.set_ylabel("effect")
            if ylim is not None:
                target_ax.set_ylim(ylim)

        if len(plottable_terms) == 1:
            ax = _get_ax(ax)
            if eff_style == "series":
                _draw_one_term_series(ax, plottable_terms[0])
            else:
                _draw_one_term_basic(ax, plottable_terms[0])
            return ax

        n = len(plottable_terms)
        nc = min(max(1, ncols), n)
        nr = ceil(n / nc)
        fig, axes_grid = plt.subplots(nr, nc, figsize=(4.8 * nc, 3.8 * nr), squeeze=False)
        flat_axes = axes_grid.ravel()
        for i, t in enumerate(plottable_terms):
            if eff_style == "series":
                _draw_one_term_series(flat_axes[i], t)
            else:
                _draw_one_term_basic(flat_axes[i], t)
        for j in range(n, len(flat_axes)):
            flat_axes[j].set_visible(False)
        fig.tight_layout()
        return flat_axes[:n]

    if isinstance(first, (MIDImportance, MIDSensitivity)):
        val_col = "importance" if isinstance(first, MIDImportance) else "total"
        dfs = []
        for lbl, obj in zip(midlist.labels, midlist.items):
            src = obj.importance if isinstance(obj, MIDImportance) else obj.sensitivity
            sub = src[["term", val_col]].rename(columns={val_col: lbl})
            dfs.append(sub.set_index("term"))
        merged = pd.concat(dfs, axis=1).fillna(0.0)
        ax = _get_ax(ax)
        if eff_style == "series":
            order_desc = merged.mean(axis=1).sort_values(ascending=False).index
            th_q = _resolve_theme(theme if theme is not None else "ukiyoe", "qualitative")
            t_cols = th_q.palette(len(order_desc))
            for term_name, tc in zip(order_desc, t_cols):
                ax.plot(x_vals, merged.loc[term_name].to_numpy(dtype=float), label=term_name, color=tc, linewidth=2.0, **kwargs)
            if not labels_numeric:
                ax.set_xticks(x_vals)
                ax.set_xticklabels(midlist.labels)
            ax.set_xlabel("model")
            ax.set_ylabel(val_col)
            ax.legend(frameon=False)
            _apply_legend_mpl(ax, legend)
            return ax
        order = merged.mean(axis=1).sort_values(ascending=True).index
        merged.loc[order].plot(kind="barh", ax=ax, color=cols, **kwargs)
        ax.set_xlabel(val_col)
        _apply_legend_mpl(ax, legend)
        return ax

    if isinstance(first, MIDBreakdown):
        dfs = [obj.breakdown.set_index("term")[["effect"]].rename(columns={"effect": lbl}) for lbl, obj in zip(midlist.labels, midlist.items)]
        merged = pd.concat(dfs, axis=1).fillna(0.0)
        ax = _get_ax(ax)
        if eff_style == "series":
            order_desc = merged.abs().max(axis=1).sort_values(ascending=False).index
            th_q = _resolve_theme(theme if theme is not None else "ukiyoe", "qualitative")
            t_cols = th_q.palette(len(order_desc))
            for term_name, tc in zip(order_desc, t_cols):
                ax.plot(x_vals, merged.loc[term_name].to_numpy(dtype=float), label=term_name, color=tc, linewidth=2.0, **kwargs)
            ax.axhline(0.0, color="#808080", linestyle="--", linewidth=0.8)
            if not labels_numeric:
                ax.set_xticks(x_vals)
                ax.set_xticklabels(midlist.labels)
            ax.set_xlabel("model")
            ax.set_ylabel("effect")
            ax.legend(frameon=False)
            _apply_legend_mpl(ax, legend)
            return ax
        order = merged.abs().max(axis=1).sort_values(ascending=True).index
        merged.loc[order].plot(kind="barh", ax=ax, color=cols, **kwargs)
        ax.axvline(0.0, color="#808080", linestyle="--", linewidth=0.8)
        ax.set_xlabel("effect")
        _apply_legend_mpl(ax, legend)
        return ax

    if isinstance(first, MIDConditional):
        ax = _get_ax(ax)
        if eff_style == "series":
            dfs = []
            for idx, obj in enumerate(midlist.items):
                pd_curve = obj.conditional.groupby(obj.variable, as_index=False)["yhat"].mean()
                pd_curve[".x_model"] = float(x_vals[idx])
                dfs.append(pd_curve)
            combined = pd.concat(dfs, ignore_index=True)
            vcol = first.variable
            if pd.api.types.is_numeric_dtype(combined[vcol]) and not pd.api.types.is_bool_dtype(combined[vcol]):
                fvals = combined[vcol].to_numpy(dtype=float)
                fmin, fmax = float(np.nanmin(fvals)), float(np.nanmax(fvals))
                if fmin == fmax:
                    fmax = fmin + 1.0
                norm_f = Normalize(vmin=fmin, vmax=fmax)
                th_s = _resolve_theme(theme if theme is not None else "neon", "sequential")
                cmap_f = th_s.to_cmap()
                for fv, grp in combined.groupby(vcol, sort=True):
                    grp_s = grp.sort_values(".x_model")
                    ax.plot(grp_s[".x_model"], grp_s["yhat"], color=cmap_f(norm_f(float(fv))), **kwargs)
                if not hide_legend:
                    sm_f = ScalarMappable(norm=norm_f, cmap=cmap_f)
                    sm_f.set_array([])
                    ax.figure.colorbar(sm_f, ax=ax, label=vcol)
            else:
                levels = list(dict.fromkeys(combined[vcol].astype(str).tolist()))
                th_q = _resolve_theme(theme if theme is not None else "ukiyoe", "qualitative")
                f_cols = th_q.palette(len(levels))
                for lv, fc in zip(levels, f_cols):
                    sub = combined[combined[vcol].astype(str) == lv].sort_values(".x_model")
                    ax.plot(sub[".x_model"], sub["yhat"], label=lv, color=fc, **kwargs)
                if not hide_legend:
                    ax.legend(title=vcol, frameon=False)
                    _apply_legend_mpl(ax, legend)
            if not labels_numeric:
                ax.set_xticks(x_vals)
                ax.set_xticklabels(midlist.labels)
            ax.set_xlabel("model")
            ax.set_ylabel("mean yhat")
            return ax

        for lbl, obj, c in zip(midlist.labels, midlist.items, cols):
            pd_curve = obj.conditional.groupby(obj.variable, as_index=False)["yhat"].mean()
            ax.plot(pd_curve[obj.variable], pd_curve["yhat"], label=lbl, color=c, linewidth=2.0, **kwargs)
        ax.set_xlabel(first.variable)
        ax.set_ylabel("mean yhat")
        if use_cbar:
            if not hide_legend:
                sm = ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array([])
                ax.figure.colorbar(sm, ax=ax)
        else:
            ax.legend(frameon=False)
            _apply_legend_mpl(ax, legend)
        return ax

    raise TypeError(f"Unsupported item type '{type(first).__name__}' in MIDList.")


# =====================================================================
# Optional plotnine functions (.plotnine())
# =====================================================================

def _safe_geom(geom_class, mapping=None, data=None, extra_args=None, **kwargs):
    valid_args = set()
    valid_args.update(getattr(geom_class, "DEFAULT_PARAMS", {}).keys())
    valid_args.update(getattr(geom_class, "DEFAULT_AES", {}).keys())
    valid_args.update(getattr(geom_class, "REQUIRED_AES", set()))
    valid_args.update(["stat", "position", "show_legend", "inherit_aes", "na_rm", "raster"])
    if extra_args is not None:
        valid_args.update(extra_args)
    safe_kwargs = {k: v for k, v in kwargs.items() if k in valid_args}
    return geom_class(mapping=mapping, data=data, **safe_kwargs)


def _plotnine_single_effect(
    estimator: MIDRegressor | MIDExplainer,
    term: str,
    style: Literal["effect", "data"] = "effect",
    theme: str | ct.colortheme | None = None,
    intercept: bool = False,
    main_effects: bool = False,
    data: pd.DataFrame | None = None,
    jitter: float | list[float] = 0.3,
    resolution: int | tuple[int, int] = 100,
    lumped: bool = True,
    **kwargs,
):
    is_2d, xtag, ytag, inter_term, include_inter, eff_main = _parse_plot_term_2d(estimator, term, main_effects)
    lumped = lumped and not eff_main
    if style == "data":
        if not isinstance(jitter, list):
            jitter = [jitter] * (2 if is_2d else 1)
        if data is None:
            raise ValueError("The 'data' argument is required when style='data'.")
        data = data.copy()
        if is_2d:
            terms_sel = []
            if include_inter and inter_term is not None:
                terms_sel.append(estimator._canonical_term(inter_term))
            if eff_main:
                terms_sel.extend([xtag, ytag])
        else:
            terms_sel = [term]
        data["mid"] = estimator._predict_internal(X=data, output_type="link", terms=terms_sel)
        if not intercept:
            data["mid"] -= estimator.intercept_

    if not is_2d:
        enc = estimator._encoder(tag=term, order=1)
        ety = enc.type
        df = estimator.main_effects(term).copy() if (ety != "factor" or lumped) else pd.DataFrame({
            term: pd.Categorical(enc.olvs, categories=enc.olvs),
        }).assign(**{".effect": lambda d: estimator._effect(term=term, x=d)})
        if intercept:
            df[".effect"] += estimator.intercept_
        p = p9.ggplot(data=df, mapping=p9.aes(x=term, y=".effect")) + p9.labs(x=term, y="effect")
        if style == "effect":
            if ety == "linear":
                p = p + _safe_geom(p9.geom_line, **kwargs)
                if theme is not None:
                    p = p + p9.aes(color=".effect") + ct.scale_color_theme(theme)
            elif ety == "constant":
                xval = np.column_stack([enc.breaks[:-1], enc.breaks[1:]]).ravel("C")
                yval = np.repeat(df[".effect"].to_numpy(), 2)
                p = p + _safe_geom(p9.geom_path, data=pd.DataFrame({term: xval, ".effect": yval}), **kwargs)
                if theme is not None:
                    p = p + p9.aes(color=".effect") + ct.scale_color_theme(theme)
            else:
                p = p + _safe_geom(p9.geom_col, **kwargs)
                if theme is not None:
                    p = p + p9.aes(fill=".effect") + ct.scale_fill_theme(theme)
        else:
            jit = jitter[0] if ety == "factor" else 0
            if ety == "factor":
                data[term] = enc.transform(data[term], lumped=lumped)
            p = p + _safe_geom(p9.geom_jitter, p9.aes(y="mid"), data=data, width=jit, height=0, extra_args=["width", "height"], **kwargs)
            if theme is not None:
                p = p + p9.aes(color="mid") + ct.scale_color_theme(theme)
        return p

    enc_ord = 2 if include_inter else 1
    xenc = estimator._encoder(tag=xtag, order=enc_ord)
    yenc = estimator._encoder(tag=ytag, order=enc_ord)
    xety, yety = xenc.type, yenc.type
    xfrm = xenc.frame if (xety != "factor" or lumped) else pd.DataFrame({xtag: pd.Categorical(xenc.olvs, categories=xenc.olvs)})
    yfrm = yenc.frame if (yety != "factor" or lumped) else pd.DataFrame({ytag: pd.Categorical(yenc.olvs, categories=yenc.olvs)})

    if style == "effect":
        xres, yres = (resolution, resolution) if isinstance(resolution, int) else resolution
        xval = xfrm[xtag].unique() if xety == "factor" else np.linspace(xenc.bounds[0], xenc.bounds[1], xres)
        yval = yfrm[ytag].unique() if yety == "factor" else np.linspace(yenc.bounds[0], yenc.bounds[1], yres)
        grid_df = pd.DataFrame({xtag: np.repeat(xval, len(yval)), ytag: np.tile(yval, len(xval))})
        grid_df["mid"] = estimator._effect(term=inter_term, x=grid_df) if (include_inter and inter_term is not None) else np.zeros(len(grid_df), dtype=float)
        if intercept:
            grid_df["mid"] += estimator.intercept_
        if eff_main:
            grid_df["mid"] += estimator._effect(term=xtag, x=grid_df) + estimator._effect(term=ytag, x=grid_df)
        p = (
            p9.ggplot(grid_df, p9.aes(x=xtag, y=ytag, fill="mid"))
            + _safe_geom(p9.geom_raster, **kwargs)
            + ct.scale_fill_theme(theme if theme is not None else "azurerose", midpoint=float(estimator.intercept_) if intercept else 0.0)
            + p9.labs(x=xtag, y=ytag, fill="effect")
        )
        return p

    xjit = jitter[0] if xety == "factor" else 0
    yjit = jitter[1] if yety == "factor" else 0
    if xety == "factor":
        data[xtag] = xenc.transform(data[xtag], lumped=lumped)
    if yety == "factor":
        data[ytag] = yenc.transform(data[ytag], lumped=lumped)
    p = (
        p9.ggplot(data, p9.aes(x=xtag, y=ytag))
        + _safe_geom(p9.geom_jitter, p9.aes(color="mid"), data=data, width=xjit, height=yjit, extra_args=["width", "height"], **kwargs)
        + p9.labs(x=xtag, y=ytag, color="effect")
    )
    return p + (ct.scale_color_theme(theme) if theme is not None else p9.scale_color_continuous())


def plotnine_effect(
    estimator: MIDRegressor | MIDExplainer,
    terms: str | list[str] | None = None,
    style: Literal["effect", "data"] = "effect",
    theme: str | ct.colortheme | None = None,
    intercept: bool = False,
    main_effects: bool = False,
    data: pd.DataFrame | None = None,
    jitter: float | list[float] = 0.3,
    resolution: int | tuple[int, int] = 100,
    lumped: bool = True,
    limits: tuple[float, float] | Literal["auto"] | None = "auto",
    legend: str | bool | None = None,
    **kwargs,
):
    """Plot MID Component Functions using plotnine."""
    _require_plotnine()
    style = utils.match_arg(style, ["effect", "data"])
    term_list = _resolve_plot_terms(estimator, terms=terms)
    resolved_limits = _compute_effect_limits(
        estimator=estimator,
        term_list=term_list,
        limits=limits,
        intercept=intercept,
        target=None,
    )
    plots = []
    for t in term_list:
        p = _plotnine_single_effect(
            estimator=estimator,
            term=t,
            style=style,
            theme=theme,
            intercept=intercept,
            main_effects=main_effects,
            data=data,
            jitter=jitter,
            resolution=resolution,
            lumped=lumped,
            **kwargs,
        )
        if resolved_limits is not None and ":" not in t and "*" not in t and "+" not in t:
            p = p + p9.coord_cartesian(ylim=resolved_limits)
        p = _apply_legend_p9(p, legend)
        plots.append(p)
    return plots if (isinstance(terms, (list, tuple)) or len(plots) > 1) else plots[0]


def plotnine_importance(importance: MIDImportance, style: Literal["barplot", "heatmap", "boxplot"] = "barplot", theme=None, terms=None, max_nterms=30, legend: str | bool | None = None, **kwargs):
    """Plot Term and Variable Importance using plotnine."""
    _require_plotnine()
    style = utils.match_arg(style, ["barplot", "heatmap", "boxplot"])
    imp_df = importance.importance.copy()
    if terms is not None:
        imp_df = imp_df[imp_df["term"].isin(terms)]
    if style != "heatmap" and max_nterms is not None:
        imp_df = imp_df.head(max_nterms)
    if style == "boxplot":
        sel = imp_df["term"].tolist()[::-1]
        df_box = importance.predictions[sel].melt(var_name="term", value_name="effect")
        df_box["term"] = pd.Categorical(df_box["term"], categories=sel, ordered=True)
        p = (
            p9.ggplot(df_box, p9.aes(x="term", y="effect"))
            + _safe_geom(p9.geom_hline, yintercept=0.0, linetype="dashed", color="#808080")
        )
        if theme is not None:
            t_obj = ct.colortheme(theme)
            if t_obj.theme_type == "qualitative":
                ord_map_term = dict(zip(imp_df["term"], imp_df["order"].astype(str)))
                ord_cats = sorted(imp_df["order"].astype(str).unique())
                df_box["order"] = pd.Categorical(df_box["term"].map(ord_map_term), categories=ord_cats, ordered=True)
                p = p + _safe_geom(p9.geom_boxplot, p9.aes(fill="order"), **kwargs) + ct.scale_fill_theme(t_obj)
            else:
                imp_map = dict(zip(imp_df["term"], imp_df["importance"]))
                df_box["importance"] = df_box["term"].map(imp_map)
                p = p + _safe_geom(p9.geom_boxplot, p9.aes(fill="importance"), **kwargs) + ct.scale_fill_theme(t_obj)
        else:
            p = p + _safe_geom(p9.geom_boxplot, **kwargs)
        p = p + p9.coord_flip() + p9.labs(x="", y="effect")
        return _apply_legend_p9(p, legend)
    if style == "barplot":
        imp_df["term"] = pd.Categorical(imp_df["term"], categories=imp_df["term"].iloc[::-1], ordered=True)
        ord_cats = sorted(imp_df["order"].astype(str).unique())
        imp_df["order_cat"] = pd.Categorical(imp_df["order"].astype(str), categories=ord_cats, ordered=True)
        p = (
            p9.ggplot(imp_df, p9.aes(x="term", y="importance"))
            + _safe_geom(p9.geom_col, **kwargs)
            + p9.coord_flip()
            + p9.labs(x="", y=f"importance ({importance.measure})")
        )
        if theme is not None:
            t_obj = ct.colortheme(theme)
            if t_obj.theme_type == "qualitative":
                p = p + p9.aes(fill="order_cat") + ct.scale_fill_theme(t_obj) + p9.labs(fill="order")
            else:
                p = p + p9.aes(fill="importance") + ct.scale_fill_theme(t_obj)
        return _apply_legend_p9(p, legend)

    vars_u = _sorted_heatmap_vars(imp_df)
    split_terms = imp_df["term"].str.split(":", expand=True)
    if split_terms.shape[1] == 1:
        split_terms[1] = split_terms[0]
    else:
        split_terms[1] = split_terms[1].fillna(split_terms[0])
    df1 = pd.DataFrame({"x": split_terms[0], "y": split_terms[1], "importance": imp_df["importance"]})
    df2 = pd.DataFrame({"x": split_terms[1], "y": split_terms[0], "importance": imp_df["importance"]})
    df = pd.concat([df1, df2]).drop_duplicates(ignore_index=True)
    df["x"] = pd.Categorical(df["x"], categories=vars_u, ordered=True)
    df["y"] = pd.Categorical(df["y"], categories=vars_u[::-1], ordered=True)
    p = (
        p9.ggplot(df, p9.aes(x="x", y="y", fill="importance"))
        + _safe_geom(p9.geom_tile, **kwargs)
        + ct.scale_fill_theme(theme or "grayscale")
        + p9.labs(x="", y="", fill="importance")
    )
    return _apply_legend_p9(p, legend)


def plotnine_breakdown(
    breakdown: MIDBreakdown,
    style: Literal["waterfall", "barplot"] = "waterfall",
    theme=None,
    terms: list[str] | None = None,
    max_nterms: int | None = 15,
    others: str = "others",
    connectors: bool | dict = True,
    legend: str | bool | None = None,
    **kwargs,
):
    """Plot Prediction Breakdowns using plotnine."""
    _require_plotnine()
    style = utils.match_arg(style, ["waterfall", "barplot"])
    brk_df = _prepare_breakdown_data(breakdown, terms=terms, max_nterms=max_nterms, others=others)
    fill_override = kwargs.pop("fill", None)
    th = _resolve_theme(theme if theme is not None else "ukiyoe", "qualitative")
    pos_col, neg_col = th.palette(2)
    if style == "barplot":
        brk_df["term"] = pd.Categorical(brk_df["term"], categories=brk_df["term"].iloc[::-1], ordered=True)
        brk_df["sign"] = np.where(brk_df["effect"] >= 0, "positive", "negative")
        if fill_override is not None:
            p_bp = (
                p9.ggplot(brk_df, p9.aes(x="term", y="effect"))
                + _safe_geom(p9.geom_hline, yintercept=0.0, linetype="dashed", color="#808080")
                + _safe_geom(p9.geom_col, fill=fill_override, **kwargs)
            )
        else:
            p_bp = (
                p9.ggplot(brk_df, p9.aes(x="term", y="effect", fill="sign"))
                + _safe_geom(p9.geom_hline, yintercept=0.0, linetype="dashed", color="#808080")
                + _safe_geom(p9.geom_col, **kwargs)
                + p9.scale_fill_manual(values={"positive": pos_col, "negative": neg_col})
            )
        p_bp = (
            p_bp
            + p9.scale_y_continuous(expand=(0.08, 0))
            + p9.coord_flip()
            + p9.labs(x="", y="effect", fill="")
        )
        return _apply_legend_p9(p_bp, legend)
    intercept = breakdown.intercept
    cs = np.cumsum(np.r_[intercept, brk_df["effect"].to_numpy()])
    df_wf = brk_df.iloc[::-1].reset_index(drop=True)
    df_wf["xmin"] = cs[:-1][::-1]
    df_wf["xmax"] = cs[1:][::-1]
    y_pos = np.arange(1, len(df_wf) + 1, dtype=float)
    df_wf["ymin"] = y_pos - 0.35
    df_wf["ymax"] = y_pos + 0.35
    df_wf["sign"] = np.where(df_wf["effect"] >= 0, "positive", "negative")
    p = (
        p9.ggplot(df_wf)
        + _safe_geom(p9.geom_vline, xintercept=intercept, linetype="dashed", color="#666666")
    )
    if connectors and len(y_pos) > 1:
        conn_df = pd.DataFrame({
            "x": cs[1:-1][::-1],
            "y1": y_pos[:-1] - 0.35,
            "y2": y_pos[1:] + 0.35,
        })
        conn_kw = {"linetype": "solid", "color": "#666666", "size": 0.6}
        if isinstance(connectors, dict):
            conn_kw.update(connectors)
        p = p + _safe_geom(
            p9.geom_segment,
            p9.aes(x="x", xend="x", y="y1", yend="y2"),
            data=conn_df,
            **conn_kw,
        )
    if fill_override is not None:
        rect_layer = _safe_geom(p9.geom_rect, p9.aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax"), fill=fill_override, **kwargs)
        p_wf = p + rect_layer
    else:
        rect_layer = _safe_geom(p9.geom_rect, p9.aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax", fill="sign"), **kwargs)
        p_wf = p + rect_layer + p9.scale_fill_manual(values={"positive": pos_col, "negative": neg_col})
    p_wf = (
        p_wf
        + p9.scale_x_continuous(expand=(0.08, 0))
        + p9.scale_y_continuous(breaks=y_pos.tolist(), labels=df_wf["term"].tolist())
        + p9.labs(x="yhat (link)", y="", fill="")
    )
    return _apply_legend_p9(p_wf, legend)


def plotnine_conditional(
    conditional: MIDConditional,
    style: Literal["ice", "centered"] = "ice",
    theme: str | ct.colortheme | None = None,
    reference: int = 0,
    points: bool = True,
    sample: list[Any] | None = None,
    legend: str | bool | None = None,
    **kwargs,
):
    """Plot Conditional Expectations using plotnine.

    When ``theme`` is specified, two colors are sampled from the theme for the
    ICE curves and the mean (PDP) curve. When ``None``, default colors are used
    (``'#2B5C8F'`` and ``'#D64550'``).
    """
    _require_plotnine()
    var = conditional.variable
    obs_df, con_df, pd_curve = _prepare_conditional_data(
        conditional, style=style, reference=reference, sample=sample
    )
    if theme is not None:
        th = _resolve_theme(theme, "qualitative")
        cols = th.palette(2)
        default_ice_color, mean_color = cols[0], cols[1]
    else:
        default_ice_color, mean_color = "#2B5C8F", "#D64550"
    alpha = kwargs.pop("alpha", 0.35)
    color = kwargs.pop("color", default_ice_color)
    p = (
        p9.ggplot(con_df, p9.aes(x=var, y="yhat", group=".id"))
        + _safe_geom(p9.geom_line, color=color, alpha=alpha, **kwargs)
        + _safe_geom(p9.geom_line, p9.aes(x=var, y="yhat", group=1), data=pd_curve, inherit_aes=False, color=mean_color, size=1.1)
    )
    if points:
        p = p + _safe_geom(p9.geom_point, p9.aes(x=var, y="yhat"), data=obs_df, inherit_aes=False, color="#1A1A1A", size=0.8, alpha=0.3)
    return _apply_legend_p9(p + p9.labs(x=var, y="yhat"), legend)


def plotnine_sensitivity(
    sensitivity: MIDSensitivity,
    style: Literal["barplot", "heatmap", "correlation"] = "barplot",
    theme=None,
    max_nterms: int | None = 20,
    legend: str | bool | None = None,
    **kwargs,
):
    """Plot Sensitivity Indices using plotnine."""
    _require_plotnine()
    style = utils.match_arg(style, ["barplot", "heatmap", "correlation"])
    s_df = sensitivity.sensitivity.copy()
    if style == "correlation":
        corr_df = sensitivity.correlation
        if max_nterms is not None and len(corr_df) > max_nterms:
            sel = s_df["term"].head(max_nterms).tolist()
            corr_df = corr_df.loc[sel, sel]
        labels = corr_df.columns.tolist()
        df_corr = corr_df.reset_index().melt(id_vars="index", var_name="x", value_name="correlation").rename(columns={"index": "y"})
        df_corr["x"] = pd.Categorical(df_corr["x"], categories=labels, ordered=True)
        df_corr["y"] = pd.Categorical(df_corr["y"], categories=labels[::-1], ordered=True)
        p = (
            p9.ggplot(df_corr, p9.aes(x="x", y="y", fill="correlation"))
            + _safe_geom(p9.geom_tile, **kwargs)
            + ct.scale_fill_theme(theme or "azurerose", midpoint=0.0, limits=(-1.0, 1.0))
            + p9.labs(x="", y="", fill="correlation")
        )
        return _apply_legend_p9(p, legend)
    if style == "heatmap":
        imp_like = s_df[["term", "order", "total"]].rename(columns={"total": "importance"})
        vars_u = _sorted_heatmap_vars(imp_like)
        split_terms = s_df["term"].str.split(":", expand=True)
        if split_terms.shape[1] == 1:
            split_terms[1] = split_terms[0]
        else:
            split_terms[1] = split_terms[1].fillna(split_terms[0])
        df1 = pd.DataFrame({"x": split_terms[0], "y": split_terms[1], "total": s_df["total"]})
        df2 = pd.DataFrame({"x": split_terms[1], "y": split_terms[0], "total": s_df["total"]})
        df = pd.concat([df1, df2]).drop_duplicates(ignore_index=True)
        df["x"] = pd.Categorical(df["x"], categories=vars_u, ordered=True)
        df["y"] = pd.Categorical(df["y"], categories=vars_u[::-1], ordered=True)
        return (
            p9.ggplot(df, p9.aes(x="x", y="y", fill="total"))
            + _safe_geom(p9.geom_tile, **kwargs)
            + ct.scale_fill_theme(theme or "grayscale")
            + p9.labs(x="", y="", fill="total sensitivity")
        )

    if max_nterms is not None:
        s_df = s_df.head(max_nterms)
    order_cats = s_df["term"].iloc[::-1].tolist()
    df = s_df.melt(id_vars=["term", "order"], value_vars=["structural", "correlative"], var_name="component", value_name="index")
    df["term"] = pd.Categorical(df["term"], categories=order_cats, ordered=True)
    df["component"] = pd.Categorical(df["component"], categories=["structural", "correlative"], ordered=True)
    p = (
        p9.ggplot(df, p9.aes(x="term", y="index", fill="component"))
        + _safe_geom(p9.geom_col, **kwargs)
        + p9.coord_flip()
        + ct.scale_fill_theme(theme or "ukiyoe")
        + p9.labs(x="", y="Sensitivity Index", fill="component")
    )
    return _apply_legend_p9(p, legend)


def plotnine_midlist(
    midlist: MIDList,
    terms: str | list[str] | None = None,
    style: Literal["auto", "basic", "series"] = "auto",
    theme=None,
    intercept: bool = False,
    limits: tuple[float, float] | Literal["auto"] | None = "auto",
    legend: str | bool | None = None,
    colorbar: bool | None = None,
    **kwargs,
):
    """Compare MID Collection Objects using plotnine."""
    _require_plotnine()
    from .api import MIDRegressor, _MIDTargetView, MIDImportance, MIDBreakdown, MIDConditional, MIDSensitivity
    if len(midlist) == 0:
        raise ValueError("MIDList is empty.")
    first = midlist[0]
    eff_style, _, use_cbar, _, _, x_vals, labels_numeric = _resolve_midlist_style_and_colors(
        midlist, style=style, theme=theme, colorbar=colorbar
    )

    if isinstance(first, (MIDRegressor, _MIDTargetView)):
        term_list = [t for t in _resolve_plot_terms(first, terms=terms) if ":" not in t]
        ylim = None
        if isinstance(limits, (tuple, list, np.ndarray)):
            ylim = (float(limits[0]), float(limits[1]))
        elif limits == "auto" and len(term_list) > 1:
            vals = []
            for t in term_list:
                for m in midlist.items:
                    if t in m.terms():
                        df_t = m.main_effects(t)
                        y_col = ".effect" if ".effect" in df_t.columns else ".effect_0"
                        v = df_t[y_col].to_numpy(dtype=float)
                        if intercept:
                            v = v + _model_intercept_scalar(m)
                        if len(v) > 0:
                            vals.extend([float(np.nanmin(v)), float(np.nanmax(v))])
            if vals:
                vmin, vmax = min(vals), max(vals)
                pad = 0.05 * (vmax - vmin) if vmax > vmin else 0.1
                ylim = (vmin - pad, vmax + pad)

        plots = []
        for t in term_list:
            dfs = []
            for idx, (lbl, m) in enumerate(zip(midlist.labels, midlist.items)):
                if t in m.terms():
                    df_t = m.main_effects(t).copy()
                    if ".effect" not in df_t.columns and ".effect_0" in df_t.columns:
                        df_t[".effect"] = df_t[".effect_0"]
                    if intercept:
                        df_t[".effect"] = df_t[".effect"].to_numpy(dtype=float) + _model_intercept_scalar(m)
                    df_t["model"] = lbl
                    df_t[".level"] = float(x_vals[idx])
                    dfs.append(df_t)
            if not dfs:
                continue
            df = pd.concat(dfs, ignore_index=True)
            df["model"] = pd.Categorical(df["model"], categories=list(midlist.labels), ordered=True)
            enc_t = first._encoder(tag=t, order=1)

            if eff_style == "series":
                if enc_t.type == "factor":
                    p = (
                        p9.ggplot(df, p9.aes(x=".level", y=".effect", color=t, group=t))
                        + _safe_geom(p9.geom_line, **kwargs)
                        + ct.scale_color_theme(theme or "ukiyoe")
                        + p9.labs(x="model", y="effect", color=t)
                    )
                else:
                    df[".feat_num"] = _series_x_numeric(df[t])
                    p = (
                        p9.ggplot(df, p9.aes(x=".level", y=".effect", color=".feat_num", group=".feat_num"))
                        + _safe_geom(p9.geom_line, **kwargs)
                        + ct.scale_color_theme(theme or "neon")
                        + p9.labs(x="model", y="effect", color=t)
                    )
                if not labels_numeric:
                    p = p + p9.scale_x_continuous(breaks=x_vals.tolist(), labels=list(midlist.labels))
            elif enc_t.type == "factor":
                if use_cbar:
                    p = (
                        p9.ggplot(df, p9.aes(x=t, y=".effect", fill=".level", group="model"))
                        + _safe_geom(p9.geom_col, position="dodge", **kwargs)
                        + ct.scale_fill_theme(theme or "neon")
                        + p9.labs(x=t, y="effect", fill="level")
                    )
                else:
                    p = (
                        p9.ggplot(df, p9.aes(x=t, y=".effect", fill="model"))
                        + _safe_geom(p9.geom_col, position="dodge", **kwargs)
                        + ct.scale_fill_theme(theme or "ukiyoe")
                        + p9.labs(x=t, y="effect", fill="model")
                    )
            else:
                if use_cbar:
                    p = (
                        p9.ggplot(df, p9.aes(x=t, y=".effect", color=".level", group="model"))
                        + _safe_geom(p9.geom_line, **kwargs)
                        + ct.scale_color_theme(theme or "neon")
                        + p9.labs(x=t, y="effect", color="level")
                    )
                else:
                    p = (
                        p9.ggplot(df, p9.aes(x=t, y=".effect", color="model"))
                        + _safe_geom(p9.geom_line, **kwargs)
                        + ct.scale_color_theme(theme or "ukiyoe")
                        + p9.labs(x=t, y="effect", color="model")
                    )
            if not intercept:
                p = p + _safe_geom(p9.geom_hline, yintercept=0.0, linetype="dashed", color="#808080")
            if ylim is not None:
                p = p + p9.coord_cartesian(ylim=ylim)
            plots.append(_apply_legend_p9(p, legend))
        if not plots:
            raise ValueError("No plottable 1D terms found in MIDList.")
        return plots if (isinstance(terms, (list, tuple)) or len(plots) > 1) else plots[0]

    if isinstance(first, (MIDImportance, MIDSensitivity)):
        val_col = "importance" if isinstance(first, MIDImportance) else "total"
        dfs = []
        wide_dfs = []
        for idx, (lbl, obj) in enumerate(zip(midlist.labels, midlist.items)):
            src = obj.importance if isinstance(obj, MIDImportance) else obj.sensitivity
            sub = src[["term", val_col]].copy()
            wide_dfs.append(sub.rename(columns={val_col: lbl}).set_index("term"))
            sub["model"] = lbl
            sub[".level"] = float(x_vals[idx])
            dfs.append(sub.rename(columns={val_col: "value"}))
        merged = pd.concat(wide_dfs, axis=1).fillna(0.0)
        df = pd.concat(dfs, ignore_index=True)
        if eff_style == "series":
            order_desc = merged.mean(axis=1).sort_values(ascending=False).index.tolist()
            df["term"] = pd.Categorical(df["term"], categories=order_desc, ordered=True)
            p = (
                p9.ggplot(df, p9.aes(x=".level", y="value", color="term"))
                + _safe_geom(p9.geom_line, size=1.1, **kwargs)
                + ct.scale_color_theme(theme or "ukiyoe")
                + p9.labs(x="model", y=val_col, color="term")
            )
            if not labels_numeric:
                p = p + p9.scale_x_continuous(breaks=x_vals.tolist(), labels=list(midlist.labels))
            return _apply_legend_p9(p, legend)
        order = merged.mean(axis=1).sort_values(ascending=True).index.tolist()
        df["term"] = pd.Categorical(df["term"], categories=order, ordered=True)
        df["model"] = pd.Categorical(df["model"], categories=list(midlist.labels), ordered=True)
        p = (
            p9.ggplot(df, p9.aes(x="term", y="value", fill="model"))
            + _safe_geom(p9.geom_col, position="dodge", **kwargs)
            + p9.coord_flip()
            + ct.scale_fill_theme(theme or "ukiyoe")
            + p9.labs(x="", y=val_col, fill="model")
        )
        return _apply_legend_p9(p, legend)

    if isinstance(first, MIDBreakdown):
        dfs = []
        wide_dfs = []
        for idx, (lbl, obj) in enumerate(zip(midlist.labels, midlist.items)):
            sub = obj.breakdown[["term", "effect"]].copy()
            wide_dfs.append(sub.rename(columns={"effect": lbl}).set_index("term"))
            sub["model"] = lbl
            sub[".level"] = float(x_vals[idx])
            dfs.append(sub)
        merged = pd.concat(wide_dfs, axis=1).fillna(0.0)
        df = pd.concat(dfs, ignore_index=True)
        if eff_style == "series":
            order_desc = merged.abs().max(axis=1).sort_values(ascending=False).index.tolist()
            df["term"] = pd.Categorical(df["term"], categories=order_desc, ordered=True)
            p = (
                p9.ggplot(df, p9.aes(x=".level", y="effect", color="term"))
                + _safe_geom(p9.geom_hline, yintercept=0.0, linetype="dashed", color="#808080")
                + _safe_geom(p9.geom_line, size=1.1, **kwargs)
                + ct.scale_color_theme(theme or "ukiyoe")
                + p9.labs(x="model", y="effect", color="term")
            )
            if not labels_numeric:
                p = p + p9.scale_x_continuous(breaks=x_vals.tolist(), labels=list(midlist.labels))
            return _apply_legend_p9(p, legend)
        order = merged.abs().max(axis=1).sort_values(ascending=True).index.tolist()
        df["term"] = pd.Categorical(df["term"], categories=order, ordered=True)
        df["model"] = pd.Categorical(df["model"], categories=list(midlist.labels), ordered=True)
        p = (
            p9.ggplot(df, p9.aes(x="term", y="effect", fill="model"))
            + _safe_geom(p9.geom_hline, yintercept=0.0, linetype="dashed", color="#808080")
            + _safe_geom(p9.geom_col, position="dodge", **kwargs)
            + p9.coord_flip()
            + ct.scale_fill_theme(theme or "ukiyoe")
            + p9.labs(x="", y="effect", fill="model")
        )
        return _apply_legend_p9(p, legend)

    if isinstance(first, MIDConditional):
        dfs = []
        for idx, (lbl, obj) in enumerate(zip(midlist.labels, midlist.items)):
            pd_curve = obj.conditional.groupby(obj.variable, as_index=False)["yhat"].mean()
            pd_curve["model"] = lbl
            pd_curve[".level"] = float(x_vals[idx])
            dfs.append(pd_curve)
        df = pd.concat(dfs, ignore_index=True)
        df["model"] = pd.Categorical(df["model"], categories=list(midlist.labels), ordered=True)
        vcol = first.variable
        if eff_style == "series":
            if pd.api.types.is_numeric_dtype(df[vcol]) and not pd.api.types.is_bool_dtype(df[vcol]):
                p = (
                    p9.ggplot(df, p9.aes(x=".level", y="yhat", color=vcol, group=vcol))
                    + _safe_geom(p9.geom_line, size=1.1, **kwargs)
                    + ct.scale_color_theme(theme or "neon")
                    + p9.labs(x="model", y="mean yhat", color=vcol)
                )
            else:
                p = (
                    p9.ggplot(df, p9.aes(x=".level", y="yhat", color=vcol, group=vcol))
                    + _safe_geom(p9.geom_line, size=1.1, **kwargs)
                    + ct.scale_color_theme(theme or "ukiyoe")
                    + p9.labs(x="model", y="mean yhat", color=vcol)
                )
            if not labels_numeric:
                p = p + p9.scale_x_continuous(breaks=x_vals.tolist(), labels=list(midlist.labels))
        elif use_cbar:
            p = (
                p9.ggplot(df, p9.aes(x=vcol, y="yhat", color=".level", group="model"))
                + _safe_geom(p9.geom_line, size=1.1, **kwargs)
                + ct.scale_color_theme(theme or "neon")
                + p9.labs(x=vcol, y="mean yhat", color="level")
            )
        else:
            p = (
                p9.ggplot(df, p9.aes(x=vcol, y="yhat", color="model"))
                + _safe_geom(p9.geom_line, size=1.1, **kwargs)
                + ct.scale_color_theme(theme or "ukiyoe")
                + p9.labs(x=vcol, y="mean yhat", color="model")
            )
        return _apply_legend_p9(p, legend)

    raise TypeError(f"Unsupported item type '{type(first).__name__}' in MIDList.")
