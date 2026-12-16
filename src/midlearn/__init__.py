# src/midlearn/__init__.py

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("midlearn")
except PackageNotFoundError:
    __version__ = "0.2.0-dev"

from ._core.link import LinkFunction
from ._core.encoding import NumericEncoder, FactorEncoder, make_encoder
from .options import get_option, set_option, reset_options, config_context
from .api import (
    MIDRegressor,
    MIDExplainer,
    SurvMIDExplainer,
    MIDImportance,
    MIDBreakdown,
    MIDConditional,
    MIDSensitivity,
    MIDList,
)
from .plotting import (
    plot_effect,
    persp,
    plot_importance,
    plot_breakdown,
    plot_conditional,
    plot_sensitivity,
    plot_midlist,
)
from .colortheme import (
    colortheme,
    register_colormaps,
    scale_color_theme,
    scale_colour_theme,
    scale_fill_theme,
)
from .shapley import MIDShapley, plot_shapley

__all__ = [
    "LinkFunction",
    "NumericEncoder",
    "FactorEncoder",
    "make_encoder",
    "get_option",
    "set_option",
    "reset_options",
    "config_context",
    "MIDRegressor",
    "MIDExplainer",
    "SurvMIDExplainer",
    "MIDImportance",
    "MIDBreakdown",
    "MIDConditional",
    "MIDSensitivity",
    "MIDList",
    "plot_effect",
    "persp",
    "plot_importance",
    "plot_breakdown",
    "plot_conditional",
    "plot_sensitivity",
    "plot_midlist",
    "colortheme",
    "register_colormaps",
    "scale_color_theme",
    "scale_colour_theme",
    "scale_fill_theme",
    "MIDShapley",
    "plot_shapley",
]
