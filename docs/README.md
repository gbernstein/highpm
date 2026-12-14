# highpm docs

Sphinx + numpydoc + the pydata theme (the NumPy docs toolchain). Pages are
generated from the docstrings: one per `highpm` module and one per script.
In docstrings, `name` (single backticks) links to that function, module or
constant; any unique dotted suffix works (`clean_cat`, `pm_setup.PM_COLUMNS`).

Build and open (from the repo root, in the environment that runs highpm):

    pip install -r docs/requirements.txt
    sphinx-build -b html docs docs/_build/html
    xdg-open docs/_build/html/index.html

A new script needs a line in `docs/scripts.rst`; new `highpm` modules appear
on their own.
