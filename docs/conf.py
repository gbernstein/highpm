"""Sphinx configuration for the highpm docs.

Build with ``sphinx-build -b html docs docs/_build/html`` (see docs/README.md).
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))  # scripts document as top-level modules

project = "highpm"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "numpydoc",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "README.md"]

html_theme = "pydata_sphinx_theme"
html_theme_options = {"navigation_with_keys": False}

autosummary_generate = True
# pixmappy is not on PyPI; the docs only need its names, so CI builds without it.
autodoc_mock_imports = ["pixmappy"]
autodoc_member_order = "bysource"
numpydoc_show_class_members = False

# `name` in a docstring is a cross-reference, as in the NumPy docs.
default_role = "py:obj"


def _resolve_short_name(app, env, node, contnode):
    """Let docstrings name an object by any dotted suffix of its full name
    (`clean_cat`, `pm_setup.PM_COLUMNS`) when exactly one object matches,
    instead of spelling out `highpm.cat_reader.clean_cat`."""
    if node.get("refdomain") != "py":
        return None
    target = node["reftarget"].lstrip(".~").removesuffix("()")
    domain = env.get_domain("py")
    found = {}
    for table in (domain.objects, domain.modules):  # scripts are modules
        for name, entry in table.items():
            if name == target or name.endswith("." + target):
                found[name] = entry
    if len(found) != 1:
        return None
    from sphinx.util.nodes import make_refnode

    name, entry = found.popitem()
    return make_refnode(app.builder, node["refdoc"], entry.docname, entry.node_id, contnode, name)


def setup(app):
    app.connect("missing-reference", _resolve_short_name)
