# Configuration file for the Sphinx documentation builder.
#
# climclusterpy documentation — Diátaxis source tree (docs/src).
# Build with:  sphinx-build -W docs/src docs/_build/html

import os
import sys

# Make the package importable for autodoc even without an editable install
# (the repo uses a src-layout: repo/src/climclusterpy).
sys.path.insert(0, os.path.abspath("../../src"))

# -- Project information ------------------------------------------------------

project = "climclusterpy"
copyright = "2026, Jamir Priesner"
author = "Jamir Priesner"

# Single source of truth for the version: climclusterpy.__version__ in the source
# tree (pyproject.toml reads the same literal). Installed package metadata is NOT
# used: an editable install keeps the version it had when it was installed, so it
# can disagree with the code being documented.
from climclusterpy import __version__ as release

version = ".".join(release.split(".")[:2])

# -- General configuration ----------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
]

# A copy button on every code block; the copied text leaves out the "$ " and ">>> " prompts.
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = ".rst"
master_doc = "index"

# -- Options for HTML output --------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_title = f"climclusterpy {version}"
# The logo is drawn by scripts/make_logo.py; rerun it rather than editing the SVG.
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
# "Edit on GitHub" link on every page, pointing at the source of that page on main.
html_context = {
    "display_github": True,
    "github_user": "rimajj",
    "github_repo": "climclusterpy",
    "github_version": "main",
    "conf_py_path": "/docs/src/",
}
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": False,
    "sticky_navigation": True,
    "titles_only": False,
}

# -- autodoc / napoleon -------------------------------------------------------

# Curated public surface: reference pages call autofunction/autoclass on a
# hand-picked set of public symbols (never a recursive autosummary sweep over
# the research/pipeline modules). Keep member expansion conservative so the
# build stays clean under `-W` and the rendered API is the documented surface.
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "show-inheritance": True,
}
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autoclass_content = "class"  # dataclass fields are documented in the class docstring
add_module_names = False

# napoleon — NumPy-style docstrings are the project standard (Google also parsed).
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = True

# -- intersphinx --------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}

# -- mathjax ------------------------------------------------------------------

mathjax3_config = {
    "tex": {
        "inlineMath": [["$", "$"], ["\\(", "\\)"]],
        "displayMath": [["$$", "$$"], ["\\[", "\\]"]],
    },
}


# -- top-level names --------------------------------------------------------
#
# Users import the public names from the package top level
# (``from climclusterpy import create_clusters``), and docstrings and pages refer to
# them that way (``:func:`~climclusterpy.create_clusters```). The reference pages
# document each object where it is defined (``climclusterpy.api.create_clusters``,
# ``climclusterpy.grid.build_reduced_grid``, ...). This handler resolves a reference
# that Sphinx could not find to the one documented climclusterpy object with the same
# name: for ``climclusterpy.<anything>.name`` the same final name, for an unqualified
# ``name`` or ``Class.method`` the same trailing path. So both spellings link. A name
# documented in more than one place is resolved only if exactly one of them is under
# ``climclusterpy.api``; otherwise it is left unresolved (and ``-n`` reports it)
# rather than guessed.


def _resolve_climclusterpy_alias(app, env, node, contnode):
    if node.get("refdomain") != "py":
        return None
    target = node.get("reftarget", "")
    if not target:
        return None
    suffix = target.rsplit(".", 1)[-1] if target.startswith("climclusterpy.") else target
    if suffix.rsplit(".", 1)[-1].startswith("_"):
        return None
    domain = env.get_domain("py")
    wanted = set(domain.objtypes_for_role(node.get("reftype", "obj")) or ())
    matches = [
        (fullname, obj)
        for fullname, obj in domain.objects.items()
        if fullname.startswith("climclusterpy.")
        and fullname.endswith("." + suffix)
        and not obj.aliased
        and (not wanted or obj.objtype in wanted)
    ]
    if not matches:
        return None
    if len(matches) > 1:
        api = [m for m in matches if m[0].startswith("climclusterpy.api.")]
        if len(api) != 1:
            return None
        matches = api
    fullname, obj = matches[0]
    from sphinx.util.nodes import make_refnode

    return make_refnode(app.builder, node["refdoc"], obj.docname, obj.node_id, contnode, fullname)


def setup(app):
    app.add_css_file("custom.css")
    app.connect("missing-reference", _resolve_climclusterpy_alias)
