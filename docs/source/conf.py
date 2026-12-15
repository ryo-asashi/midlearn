# Configuration file for the Sphinx documentation builder.
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import sys
import datetime
from pathlib import Path

# File Path : (root)/docs/source/conf.py

FILE_PATH = Path(__file__).resolve()
ROOT_PATH = FILE_PATH.parent.parent.parent
sys.path.insert(0, str(ROOT_PATH / "src"))

# Project information

project = "midlearn"
author = "Ryoichi Asashiba"
copyright = f"{datetime.datetime.now().year}, Ryoichi Asashiba"
version = (ROOT_PATH / "VERSION.txt").read_text(encoding="utf-8").strip()
release = version

# General Configuration

needs_sphinx = "6.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_nb",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
templates_path = ["_templates"]

# Options for HTML output

html_theme = "pydata_sphinx_theme"
html_logo = "../logo/logo.svg"
html_favicon = "../logo/logo.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

html_theme_options = {
    "logo": {
        "text": "midlearn",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/ryo-asashi/midlearn/",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "midr (R)",
            "url": "https://ryo-asashi.github.io/midr/",
            "icon": "fa-brands fa-r-project",
        },
    ],
    "navbar_align": "left",
    "show_nav_level": 2,
    "navigation_with_keys": True,
    "show_toc_level": 2,
    "secondary_sidebar_items": ["page-toc", "sourcelink"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
}

# Extension options

autosummary_generate = True
napoleon_numpy_docstring = True
napoleon_google_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}

# myst-nb
nb_execution_mode = "off"
