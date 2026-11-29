"""Sphinx configuration for the DISCO-CMB documentation.

Pages are MyST Markdown, the examples are notebooks rendered by MyST-NB as
they were last run, and the API reference is autodoc. autodoc imports the
package, so the docs environment installs DISCO-CMB with its dependencies.
Importing needs no GPU.
"""

project = "DISCO-CMB"
author = "Lawrence Berry and Oliver Hahn"
copyright = "Lawrence Berry and Oliver Hahn"

extensions = [
    "myst_nb",  # MyST Markdown, and the notebooks of examples/
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_design",
]

exclude_patterns = ["_build", "**/__pycache__", "**/.ipynb_checkpoints"]
# layout.html there removes the theme's top navbar.
templates_path = ["_templates"]

# -- MyST ---------------------------------------------------------------------

myst_enable_extensions = [
    "amsmath",
    "colon_fence",  # ::: fences, for sphinx-design's grids and dropdowns
    "deflist",
    "dollarmath",
    "html_image",
]
# `[text](page.md#a-heading)` links resolve to headings up to this depth.
myst_heading_anchors = 3

# -- Notebooks ----------------------------------------------------------------

# docs/examples is a symlink to examples/. The notebooks need a GPU, so the
# build shows the outputs stored in them and runs nothing.
nb_execution_mode = "off"

# -- autodoc ------------------------------------------------------------------

autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autoclass_content = "both"
autodoc_typehints = "signature"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "jax": ("https://docs.jax.dev/en/latest", None),
}

# -- HTML ---------------------------------------------------------------------

html_theme = "sphinx_book_theme"
html_title = "DISCO-CMB"
html_logo = "assets/disco-cmb.png"
html_static_path: list[str] = []
html_theme_options = {
    "repository_url": "https://github.com/cosmo-sims/DISCO-CMB",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_edit_page_button": True,
    "use_issues_button": True,
    "show_toc_level": 2,
}

# -- Constants re-exported by the stages ---------------------------------------

# A stage's constants carry their docstrings in its private module, where
# autodoc does not look when it documents them under the stage's name. It
# then shows the docstring of the value's type, such as float's. This hook
# reads the docstring from the private module that defines the constant.

import importlib
import pkgutil

from sphinx.pycode import ModuleAnalyzer


def _constant_docstring(app, what, name, obj, options, lines):
    if what != "data":
        return
    package_name, _, attr = name.rpartition(".")
    package = importlib.import_module(package_name)
    for info in pkgutil.iter_modules(getattr(package, "__path__", [])):
        analyzer = ModuleAnalyzer.for_module(f"{package_name}.{info.name}")
        docstring = analyzer.find_attr_docs().get(("", attr))
        if docstring is not None:
            lines[:] = list(docstring)
            return


def _skip_field_alias(app, what, name, obj, skip, options):
    # A NamedTuple's fields document themselves as "Alias for field number
    # n". Each class docstring describes its fields instead.
    doc = getattr(obj, "__doc__", None) or ""
    return True if doc.startswith("Alias for field number") else None


def setup(app):
    app.connect("autodoc-process-docstring", _constant_docstring)
    app.connect("autodoc-skip-member", _skip_field_alias)
