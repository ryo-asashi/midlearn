# src/midlearn/shapley.py

from __future__ import annotations
from typing import TYPE_CHECKING, Literal, Any

if TYPE_CHECKING:
    from .api import MIDRegressor, MIDExplainer
    import shap

import numpy as np
import pandas as pd

from . import utils

try:
    import shap
except ImportError:
    shap = None


def _require_shap():
    if shap is None:
        raise ImportError(
            "The 'shap' library is required to use this feature; please install it using `pip install shap`"
        )


class MIDShapley:
    """MID-Derived Shapley Values.

    Converts a fitted MID model's term-level decomposition into exact
    additive Shapley attributions wrapped in a ``shap.Explanation`` object.
    Each two-way interaction term ``a:b`` is split equally between ``a`` and ``b``.

    Parameters
    ----------
    estimator : MIDRegressor or MIDExplainer
        Fitted MID model.
    data : pandas.DataFrame
        Data on which to compute Shapley attributions.

    Attributes
    ----------
    explanation_ : shap.Explanation
        SHAP explanation object containing ``values``, ``base_values``,
        ``data``, and ``feature_names``.
    """

    def __init__(self, estimator: MIDRegressor | MIDExplainer, data: pd.DataFrame):
        _require_shap()
        terms = estimator.terms()
        preds = pd.DataFrame(estimator._predict_internal(X=data, output_type="terms", terms=terms))
        preds.columns = terms
        xvars = list(dict.fromkeys(tag for term in terms for tag in term.split(":")))
        shaps = pd.DataFrame(0.0, index=preds.index, columns=xvars)
        for term in preds.columns:
            tags = term.split(":")
            if len(tags) == 1:
                shaps[term] += preds[term]
            else:
                for tag in tags:
                    shaps[tag] += preds[term] / len(tags)
        baseline = getattr(estimator, "intercept_", 0.0)
        data_reframed = estimator._reframe(data)
        data_vis = pd.DataFrame(index=data_reframed.index, columns=xvars)
        for col in xvars:
            if col in data_reframed.columns:
                s = data_reframed[col]
                if pd.api.types.is_bool_dtype(s):
                    data_vis[col] = s.astype(int)
                elif isinstance(s.dtype, pd.CategoricalDtype):
                    data_vis[col] = s.cat.codes
                else:
                    try:
                        data_vis[col] = pd.to_numeric(s)
                    except (ValueError, TypeError):
                        data_vis[col] = s
        self.explanation_: shap.Explanation = shap.Explanation(
            values=shaps.values,
            base_values=np.full(preds.shape[0], baseline),
            data=data_vis.values,
            feature_names=list(shaps.columns),
        )


def plot_shapley(
    shapley: MIDShapley,
    style: Literal["beeswarm", "violinplot", "waterfall", "barplot", "scatter"] = "beeswarm",
    instances: Any | None = None,
    variables: Any | None = None,
    **kwargs,
):
    """Plot MID-Derived Shapley Values using ``shap.plots``.

    Parameters
    ----------
    shapley : MIDShapley
        Shapley attribution object computed via :class:`MIDShapley`.
    style : {'beeswarm', 'violinplot', 'waterfall', 'barplot', 'scatter'}, default='beeswarm'
        SHAP plot type to render.
    instances : slice, int, list of int, or None, default=None
        Row slice or indices of observations to include.
    variables : slice, str, list of str, or None, default=None
        Column slice or feature names to include.
    **kwargs
        Additional keyword arguments passed to the corresponding ``shap.plots`` function.
    """
    _require_shap()
    style = utils.match_arg(style, ["beeswarm", "violinplot", "waterfall", "barplot", "scatter"])
    row_slice = instances if instances is not None else slice(None)
    col_slice = variables if variables is not None else slice(None)
    explanation = shapley.explanation_[row_slice, col_slice]
    if style == "beeswarm":
        shap.plots.beeswarm(explanation, **kwargs)
    elif style == "violinplot":
        shap.plots.violin(explanation, **kwargs)
    elif style == "waterfall":
        if len(explanation.shape) > 1 and explanation.shape[0] > 1:
            print("Explanation object has more than one observations: the first observation is used")
            shap.plots.waterfall(explanation[0], **kwargs)
        else:
            shap.plots.waterfall(explanation, **kwargs)
    elif style == "barplot":
        shap.plots.bar(explanation, **kwargs)
    elif style == "scatter":
        shap.plots.scatter(explanation, **kwargs)
    else:
        raise ValueError(f"The style '{style}' is not supported")


MIDShapley.plot = plot_shapley  # type: ignore
