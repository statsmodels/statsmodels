# Documentation Guidelines: Sphinx and Jupyter Notebooks Integration

We use a combination of sphinx and Jupyter notebooks for the documentation.
Jupyter notebooks should be used for longer, self-contained examples demonstrating
a topic.
Sphinx is nice because we get the tables of contents and API documentation.

## Build Process

Building the docs requires a few additional dependencies, the `doc`
dependency group of `pyproject.toml`. From the root of the project, install
them together with the development dependencies and statsmodels with

```bash
python -m pip install --group dev --group doc
python -m pip install --no-build-isolation -e .
```

`--group` requires pip 25.1 or later.
Some of the examples rely on `rpy2` to execute R code from the notebooks.
It's not included in the `doc` group since it's known to be difficult to
install.

To generate the HTML docs, run ``make html`` from the ``docs`` directory.
This executes a few distinct builds

1. datasets
2. notebooks
3. sphinx

# Notebook Builds

We're using `nbconvert` to execute the notebooks, and then convert them
to HTML. The conversion is handled by `statsmodels/tools/nbgenerate.py`.
The default python kernel (embedded in the notebook) is `python3`.
You need at least `nbconvert==4.2.0` to specify a non-default kernel,
which can be passed in the Makefile.
