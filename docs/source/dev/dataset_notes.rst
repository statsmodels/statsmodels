.. _add_data:

Datasets
========

For a list of currently available datasets and usage instructions, see the
:ref:`datasets page <datasets>`.

License
-------

To be considered for inclusion in `statsmodels`, a dataset must be in the
public domain, distributed under a BSD-compatible license, or we must obtain
permission from the original author.

Adding a dataset: An example
----------------------------

The Nile River data measures the volume of the discharge of the Nile River at
Aswan for the years 1871 to 1970. The data are copied from the paper of Cobb
(1978).

**Step 1**: Create a directory `datasets/nile/`

**Step 2**: Add `datasets/nile/nile.csv` and a new file `datasets/nile/__init__.py`
which imports the metadata and the loaders from `data.py` and lists them in
`__all__` ::

    __all__ = [
        "COPYRIGHT",
        "DESCRLONG",
        "DESCRSHORT",
        "NOTE",
        "SOURCE",
        "TITLE",
        "load",
        "load_pandas",
    ]
    from .data import (
        COPYRIGHT,
        DESCRLONG,
        DESCRSHORT,
        NOTE,
        SOURCE,
        TITLE,
        load,
        load_pandas,
    )

**Step 3**: If `nile.csv` is a transformed/cleaned version of the original data, create a `nile/src` directory and include the original raw data there. In the `nile` case, this step is not necessary.

**Step 4**: Copy `datasets/template_data.py` to `nile/data.py`. Edit `nile/data.py` by filling-in strings for COPYRIGHT, TITLE, SOURCE, DESCRSHORT, DESCRLONG, and NOTE.
The number of observations and variables and the variable names in NOTE must
match the data that the loader returns. ::

    COPYRIGHT   = """This is public domain."""
    TITLE       = """Nile River Data"""
    SOURCE      = """
    Cobb, G.W. 1978. The Problem of the Nile: Conditional Solution to a Changepoint
        Problem. Biometrika. 65.2, 243-251,
    """

    DESCRSHORT  = """Annual Nile River Volume at Aswan, 1871-1970"""

    DESCRLONG   = """Annual Nile River Volume at Aswan, 1871-1970. The units of
    measurement are 1e8 m^{3}, and there is an apparent changepoint near 1898."""

    NOTE        = """::

        Number of observations: 100
        Number of variables: 2
        Variable name definitions:
            year - Year of observation
            volume - Nile River volume at Aswan

        The data were originally used in Cobb (1978, See SOURCE). The author
        acknowledges that the data were originally compiled from various sources by
        Dr. Barbara Bell, Center for Astrophysics, Cambridge, Massachusetts. The data
        set is also used as an example in many textbooks and software packages.
    """

**Step 5:** Edit the loaders in `data.py`. Change the CSV file name in
`_get_data`. `load_pandas` builds the `Dataset`: when the data have `endog`
and `exog` variables, pass their column positions to `du.process_pandas`
(``endog_idx`` and ``exog_idx``), which sets ``data``, ``names``, ``endog``,
``exog``, ``endog_name`` and ``exog_name``. `load` returns ``load_pandas()``.
In the `nile` case, there is no `exog`, so `load_pandas` creates the
`Dataset` directly with ``data``, ``names``, ``endog`` and ``endog_name``.
Edit the docstrings of `load` and `load_pandas` to name the dataset and to
list the attributes of the `Dataset` they return.

**Step 6:** Edit `datasets/__init__.py` to import the new dataset and to add
its name to `__all__`. The tests in `datasets/tests/test_data.py` then load
it, and `tools/dataset_rst.py` generates its page in the documentation.

**Step 7:** Add the dataset to the tests in
`datasets/tests/test_dataset_values.py`: its layout (number of observations
and variables, names and index) and a check of its values against an
independent source, such as the raw data in `nile/src` or a published copy
of the data.

That's it! The result can be found `here
<https://github.com/statsmodels/statsmodels/tree/main/statsmodels/datasets/nile>`_
for reference.
