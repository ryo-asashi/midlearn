Installation
============

You can install **midlearn** from PyPI:

   .. code:: console

      pip install midlearn

To include optional **plotnine** and **shap** integrations:

   .. code:: console

      pip install "midlearn[all]"

Or install the development version from GitHub:

   .. code:: console

      pip install git+https://github.com/ryo-asashi/midlearn.git

Requirements
------------

**midlearn** 0.2.0+ is a pure-Python package and does **not** require R or **rpy2**.

Core dependencies:

- ``numpy >= 1.24``
- ``scipy >= 1.10``
- ``pandas >= 2.0``
- ``scikit-learn >= 1.3``
- ``matplotlib >= 3.7``

Optional dependencies:

- ``plotnine >= 0.13`` and ``mizani >= 0.11`` (for ``.plotnine()`` ggplot-style layers)
- ``shap >= 0.44`` (for ``MIDShapley`` and ``plot_shapley()``)
