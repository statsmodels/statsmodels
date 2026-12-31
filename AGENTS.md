# AGENTS.md

Guidance for coding agents (and humans) contributing to `statsmodels`. This
file is a practical supplement to [CONTRIBUTING.md](CONTRIBUTING.md) and
the [developer docs](https://www.statsmodels.org/devel/dev/index.html) —
read those too, but treat this as the checklist for "will this actually get
merged."

## Project snapshot

- Pure-Python core with a few Cython extensions (Kalman filter code in
  `statsmodels/tsa/statespace/_*.pyx`, etc.). Most new statistical code is
  pure Python.
- Cython extensions are built via `meson`/`ninja` (see
  `pyproject.toml` `[tool.meson-python]` section). Cython extensions
  are accepted only when the performance gain over pure Python is significant.
- Build backend is `meson-python`; the package is normally developed via an
  **editable install** so pure-Python edits are picked up immediately.
- Target Python: `py311`+ (see `[tool.ruff] target-version` /
  `[tool.black] target-version` in `pyproject.toml`).
- Upstream repo is `statsmodels/statsmodels`; when linking issues/PRs in
  commit messages or docs, link that repo, not a personal fork.
- Ensure features taken from upstream packages, `numpy`, `scipy`, `pandas`, etc.,
  are compatible with the minimum versions in `pyproject.toml`.

## What is worth a pull request

Reviewer time is the scarcest resource in this project. A change has to be
worth more than the review, maintenance and behavior change it costs. Check
this before you start, not after the pull request is open.

- Fix bugs that a real analysis hits: data a user could plausibly have, used
  through a documented public workflow (a model's `fit()`, a results method,
  a documented function). The pull request needs a reproducer through the
  public API that fails on `main`.
- Do not open issues or pull requests for problems that no realistic
  workflow hits. None of these justifies a change on its own:
  - integer or boolean values where the data are continuous, for example
    integer residuals from a regression. If such input must be handled at
    all, convert it to a floating dtype where it enters (see "Inputs and
    edge cases"); do not add an integer code path;
  - overflow, underflow or loss of precision at magnitudes that no real data
    set has;
  - input that only a direct call to a private (`_`-prefixed) or internal
    helper can produce, when its public callers never pass it;
  - an unusual call order, or model or results attributes changed by hand
    after construction;
  - a missing check, or a clearer error message, for an argument that
    already raises.
- An exception on contrived input is not a bug. A silently wrong result on
  realistic input is the most serious kind of bug, and those are the reports
  that matter.
- Do not search the code for edge cases to fix. If you found a problem by
  reading the code, by static analysis or by fuzzing, show the realistic
  workflow that reaches it, or leave it alone.
- If you notice an unlikely edge case while working on something else,
  mention it in the pull request description. Do not add code for it.
- Hardening is not free. Input that worked before and would now raise needs
  a `FutureWarning` cycle (see "Inputs and edge cases"), and every new branch
  needs a test and has to be maintained.

## Environment setup

```bash
python -m pip install --group dev
python -m pip install --no-build-isolation -e .
```

The development dependencies are the dependency groups in
`[dependency-groups]` of `pyproject.toml`: `build`, `test`, `lint`, `doc`,
and `dev`, which includes `build`, `test` and `lint`. `--group` needs pip
25.1 or later. The runtime dependencies come from `[project] dependencies`
when statsmodels itself is installed.

Using an editable install mean changes in both Python and Cython are live
immediately; Cython extensions are rebuilt automatically on import
if the source `.pyx` file is newer than the compiled `.so` or `.dll` file.

## Code style & linting

- Formatting: `ruff` (line-length 88, `py311` target, isort-equivalent import sorting via
  `[tool.ruff.lint.isort]`). Import sections: `future`, `compat`,
  `standard-library`, `third-party`, `first-party`, `local-folder` — with
  `statsmodels.compat` treated as its own `compat` section.
- `ruff check .` must pass when run from the repo root.
- `black` (line-length 88) is acceptable for auto-formatting, but not required.
  Only use `black` to format changes to files, or in new files. Do not use `black` to
  wholesale reformat existing files.
- Comments must be in English. This covers code comments, test comments, and
  docstrings. Do not leave comments in another language in the diff; translate
  them or remove them.

## Docstrings & documentation

- Every public function, class, method, and attribute needs a numpydoc
  docstring (numpy docstring standard, not Google/Sphinx style).
- New public functionality must be:
  1. Exported from the relevant `api.py` if the module has one (e.g. new
     `tsa` models go in `statsmodels/tsa/api.py`, matching how `VAR`,
     `SVAR`, `VARMAX` are exposed there) — burying a new class only inside
     an internal module path is a common reason reviewers bounce a PR.
  2. Added to the Sphinx docs — find the relevant `docs/source/*.rst` file
     (e.g. `docs/source/vector_ar.rst` for VAR-family models) and add an
     `autosummary` entry.
  3. Noted in a release-note fragment in `docs/upcoming_changes/` (see
     "Release notes and version directives" below). The fragments are
     collected into the unreleased release notes file under
     `docs/source/release/` (currently `version0.16.0.rst`) at release time.
- If it's a substantial new feature, an example notebook is strongly encouraged.
  (see the "Add an example" step in `CONTRIBUTING.md`).

### Docstring type conventions

Distilled from a repo-wide numpydoc type-correctness pass (2026-08). These
govern the `Parameters`/`Returns`/`Attributes` *type* field specifically —
apply them whenever writing or reviewing a docstring, not just during a
dedicated cleanup:

- **Verify against the actual code, don't pattern-match.** The most common
  real bug in this codebase's docstrings is a type that describes what
  "sounds right" for the parameter's name rather than what the
  implementation actually does with it (coercion, indexing, arithmetic).
  Read the function body before writing or trusting a type string.
- **`array_like` vs `ndarray` vs `sequence of X`:**
  - `array_like` — the value is coerced (`np.asarray`/`np.array(...)`) and
    then used with real array semantics (arithmetic, broadcasting,
    `.shape`/`.ndim`, or passed into another `array_like`-typed call).
  - `ndarray` — genuinely restricted to an already-constructed numpy array
    (no coercion happens; `.shape`/`.ndim`/fancy-indexing used directly on
    the raw parameter, or a plain list would raise).
  - `sequence of X` (or `list of X` if genuinely list-only) — the value is
    only ever iterated, indexed, or `len()`'d, never given real array
    treatment. Don't default to `array_like` just because a parameter
    accepts "more than a bare `ndarray`" — check which of the three is
    actually true.
  - `Returns`/`Attributes` describe the concrete output/stored type, never
    the `Parameters`-side acceptance convention — a value that's always a
    real `ndarray`/`Series`/`DataFrame` by the time it's returned should
    say so, even if the same name accepts `array_like` as an input.
- **No bracket-subscript container types.** `list[int]`, `array_like[int]`,
  `dict[str, int]`, `tuple[float]` are all wrong — use prose:
  `list of int`, `array_like of int`, `dict of str to int`,
  `tuple of float`.
- **`, optional` is the only default marker.** Every parameter with a
  default ends its type string with `, optional`; don't also write
  `, default: X` or restate the default value in the type field — the
  default belongs in prose, in the description below the type line.
- **Don't write `None or X, optional`** when `None` is just the ordinary
  default sentinel — `, optional` already conveys that `None` is accepted.
  Write plain `X, optional`. Keep the explicit `None or X` form only when
  `None` triggers genuinely different downstream behavior (a distinct code
  path, not just "the code checks `is None`" — check whether it *branches*
  meaningfully).
- **Curly braces `{...}` are for literal value enumerations only**, never
  for type unions — `{int, str}` should be `int or str`. A real string-enum
  parameter (validated with `raise ValueError` against exact literal
  values, e.g. `trend`, `method`) should list the actual accepted values,
  not an approximation. Inside the braces, use plain quoted values with no
  backtick markup: `{"n", "co"}` is correct, `` {``"n"``, ``"co"``} `` is
  wrong (redundant RST markup once the value is already quoted inside
  braces).
- `bool` not `boolean`; `str` not `string`; `callable` not
  `function`/`class`.
- The canonical type string for an RNG-seeding parameter (after the
  `seed`→`rng` migration) is exactly:
  `rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional`
  — no `None` in the list (redundant with `, optional`), no curly braces.
  If the parameter actually flows into something narrower (e.g. a legacy
  `scipy` `seed=` kwarg that rejects `array_like of int`), use the
  narrower, verified form instead of the full canonical one.
- Standard numpydoc section headers only: `Parameters`, `Returns`,
  `Yields`, `Raises`, `Warns`, `Other Parameters`, `Attributes`, `Methods`,
  `See Also`, `Notes`, `References`, `Examples`, `Warnings`. Don't invent
  new section names (`Restrictions`, `Column order`, etc.) — fold that
  content into `Notes`. Section-underline length must match the header
  text length exactly (this repo's own docstring tooling expects an exact
  match, not just RST's "underline ≥ header length" minimum).
- Every documented parameter/attribute/return must actually exist in the
  current signature/implementation, and every real parameter should be
  documented — check both directions, since signatures drift out of sync
  with docstrings over time (a stale copy-pasted name from a sibling
  method is a very common real bug, not just a style nit).
- A real, non-docstring bug found while auditing docstrings (dead
  parameters, unused kwargs, wrong operator precedence, etc.) belongs in
  its own `BUG:` commit — don't fold a behavior fix into a `DOC:` commit,
  and don't silently "fix" the docstring to match buggy behavior without
  flagging the underlying bug.

### Docstring examples

CI runs the examples in the docstrings. The last step of the documentation
workflow is `python tools/check_docstring_examples.py -n auto`. Every docstring
with `>>>` runs on its own, in a temporary directory and with an empty
namespace, so an example passes only if it stands on its own. Run the check
after you change an example. Arguments that start with `statsmodels` select
modules (for example `statsmodels.tsa`), all other arguments go to pytest.

- **Make the example self-contained.** Import everything it uses at the top,
  from the public path where there is one (`import statsmodels.api as sm`,
  `from statsmodels.tsa.api import X`), and define all the data: a small
  literal, `sm.datasets.<name>.load_pandas()`, or simulated data. Do not use
  names that are defined elsewhere in the module or files of the working
  directory.
- **Make the output reproducible.** Numbers are compared to the number of
  decimals that the docstring shows, whitespace is normalized, and `...` matches
  any text. Show optimizer and simulation results with few decimals
  (`res.params.round(3)`). Show a summary with `print(res.summary().tables[1])`,
  since the header has the date and time. No memory addresses, dates, times or
  values that are zero only up to rounding.
- **Draw random data from a seeded generator,** for example
  `rng = np.random.default_rng(12345)`, not `np.random.seed` or the legacy
  `np.random` functions. If the function draws random numbers itself, pass
  `rng=`.
- **Select by name, not by position:** `res.params["x1"]`, `df.loc[:, "JAN":]`.
  Use `iloc` only for rows that have no name.
- **Assign what you do not want to print.** A statement that returns an object
  prints its repr, so assign figures and axes (`fig = ...`).
- **Use `# doctest: +SKIP` only for a line that cannot run in CI,** for example
  one that opens a web browser or needs a file of the user. If an example
  fails for a reason that is not fixed yet, add the docstring to
  `KNOWN_FAILURES` in `tools/check_docstring_examples.py` with the reason, and
  remove the entry in the pull request that fixes it.
- **A documented number that differs from today's output is a question, not a
  typo.** Find out why before you change it (`git log -S'<number>' -- <file>`,
  a closed form, or another package). If the code is wrong, fix it in its own
  `BUG:` commit, not by editing the docstring.
- **Name R only where it differs.** Do not write "same as R" or "verified
  against R" in a docstring. Where results or defaults differ from R, say so and
  name the function and the package, because a user who compares needs to know.

### Release notes and version directives

A missing or incomplete release note is among the most frequent points raised
in review. Check before submitting:

- Add a bullet for every user-visible change: new public API, a bug fix,
  different results or output for valid input, a deprecation, or a
  documentation-only fix. Tests, internals and style need none.
- Do not edit the release notes file itself. Write the bullets in a fragment
  file `docs/upcoming_changes/<pr number>.<key>.rst`, so that pull requests do
  not conflict in the release notes; `docs/upcoming_changes/README.rst` lists
  the keys and the format. A PR with notes in several sections adds one file
  per section.
- Pick the section (the key) by kind of change: changed results of an
  existing function go under "Behavior changes" (`behavior`, not a "Bug
  Fixes" key), deprecations and removals under "Deprecations"
  (`deprecation`), new API under "New Features and Enhancements" (`feature`),
  fixes under "Bug Fixes" in the topic subsection (`tsa`, `stats`,
  `regression`, ...), and docs-only fixes under "Documentation"
  (`documentation`). Bullets have no blank lines between them.
- End every bullet with the roles ``:issue:`1234`, :pr:`5678` ``. `:pr:` is
  required, so a bullet without it is incomplete. `:issue:` is required for
  each issue the change fixes or addresses (several are written
  ``:issue:`1234`, :issue:`1235` ``) and is left out only if there is none.
  The PR number is only known once the PR is open, so add the fragment, named
  with it, in a follow-up commit right after opening the PR, before asking for
  review. Do not use a placeholder. Check the fragments with
  `python tools/releasing/collect_release_notes.py --check`.
- Say what a user sees: what was wrong, what changes, and that results of
  valid input change if they do. No internals, no timings from one machine,
  and no claim of agreement with R or Stata that you did not compute.
- Add `.. versionadded::` for new public behavior and `.. versionchanged::`
  for changed behavior (different results, arguments that now raise) to the
  docstring, with the version of the unreleased release notes file.
- Do not remove or rename documented public API outright. Keep it working
  with a `FutureWarning` and list it under "Deprecations".

### Inputs and edge cases

- In code you write or change, validate every argument of a public function
  or method fully before it is used: its type, its dimensions or shape, and
  its allowed values. A check missing from code you are not otherwise
  changing is not, on its own, a reason for a pull request (see "What is
  worth a pull request"). Always
  prefer the helpers in `statsmodels.tools._validation` to hand-written checks
  (`isinstance`, `np.asarray`, `int(x)`, `if x not in (...)`), and use them
  consistently wherever an argument needs checking, so that the same kind of
  argument accepts the same values and raises the same error throughout the
  package:
  - `array_like` for arrays, with the `ndim`, `shape` and `dtype` the code
    needs. Public array arguments accept `array_like` (lists, pandas
    objects); do not test a value that may be an array with `if x == 0`.
  - `int_like`, `float_like`, `bool_like`,
    `string_like` (with `options` for a fixed set of strings) and `dict_like`
    for other arguments. Unless `optional=True`, the first four are typed to
    return `int`, `float`, `bool` or `str`, not `... | None`, so no assert is
    needed. Do not use `required_int_like`, which is deprecated.
  - The helpers are internal: import them from `statsmodels.tools._validation`
    (or its `validation` and `labels` modules), never from
    `statsmodels.tools.validation`. That module is deprecated, warns on
    import and only keeps the helpers it held in statsmodels 0.15 for
    other packages. Do not add a helper to it.
  - `is_int_like`, `is_float_like` and `is_bool_like` to test a value without
    converting it, for example to tell an int from a sequence of ints. Do not
    use `isinstance(x, int)`, which accepts `True` and rejects NumPy integers.
  - `strict=True` for positions, indices and keys, where `3.0` is a mistake,
    and the default for counts and sizes.
  - Check each element of a sequence argument, not only the container.
  - Input that gave a correct result and would now raise needs a
    `FutureWarning` first, as with any deprecation.
- Convert numeric input data to a floating dtype where it enters, and write
  the computation for floating point only. Input that is already floating
  point may keep its dtype (`float32` is fine where the code handles it).
  Anything else, such as integer or boolean input, is converted to
  `float64`. When in doubt, convert to `float64`; `array_like` does this by
  default (`dtype=np.double`), so do not pass `dtype=None` only to keep an
  integer dtype. Do not add separate code paths for integer input, or tests
  of integer-only behavior such as integer overflow; test instead that
  integer input gives the `float64` result (see "Testing conventions"). Keep
  an integer dtype only for values the code needs as integers: indices,
  lags, group or category labels, and counts used as sizes or repeats (as
  `np.intp`, see "Testing conventions"). Convert with these helpers:
  - `array_like(x, "x", dtype=np.floating)` where the data become an
    ndarray. It converts integer, boolean and half precision input to
    `float64` and keeps `float32`, `float64` and complex input. Add
    `mindim=0` where a scalar must stay 0-d; by default it becomes 1-d.
  - `allow_complex=False` in `array_like` for data, since no statistic is
    defined for complex values. Complex input whose imaginary part is 0 is
    converted to the real dtype of the same precision, and other complex
    input gives a deprecation `FutureWarning`. Keep complex input only
    where it is valid, such as parameters during complex step
    differentiation.
  - `_to_float(x)` from `statsmodels.tools._validation.validation`
    where the type of the input must be kept: a pandas object whose index
    is used later, or a value that may be an array or a scalar and is
    returned the same way. It converts integer and boolean dtypes and the
    pandas nullable and pyarrow dtypes (`Int64`, `Float64`, `boolean`,
    `double[pyarrow]`, ...), with missing values (`pd.NA`) as NaN, also
    those columns of a DataFrame, and returns everything else unchanged.
    `np.asarray` of a DataFrame with such columns is an object array, so
    convert pandas input with one of these helpers. A parameter that can
    only be a scalar uses `float_like` instead.
  - `_check_complex(x, "x")` from the same module for the complex check of
    a value that `array_like` does not convert. Do not pass the result of
    `_to_float` or `_check_complex` to `np.asarray` or `array_like`: that
    is one `array_like` call, with `allow_complex=False`.
- Labelled inputs (required): code that pairs two or more inputs that can
  carry pandas labels (rows of Series and DataFrames, DataFrame columns,
  parameter names, the rows and columns of a covariance matrix) pairs them
  through `match_by_labels` in `statsmodels.tools._validation`. Never call
  `np.asarray` on each and pair them by position, and never rely on pandas
  arithmetic to align them. The rule is in
  `docs/source/labelled_inputs.rst`: the same labels in another order are
  matched, different labels raise `ValueError`, a default index and arrays
  are paired by position.
  - Until statsmodels 0.18 is released, the rule applies only with
    `statsmodels.set_option("future.match_labels", True)`. With the option
    off the helper keeps the old pairing and issues a `LabelMatchingWarning`
    where the result would change. After 0.18 the default becomes True.
  - Pass `always=True` only where today's result is wrong (partial pandas
    alignment, NaN from alignment, a raw pandas error), so there is nothing
    to keep. Label array results with `wrap` only when `matched` is True.
  - Functions that compute elementwise with their inputs (NumPy
    broadcasting or pandas arithmetic) use the private `_match_elementwise`
    and `_wrap_results` in `statsmodels/tools/_validation/labels.py` instead
    of their own copy of these steps: they pair labels on the axes that
    broadcasting pairs, use a single value as a scalar, prepare the inputs
    so that pandas arithmetic pairs them by position, and point the warning
    at the first caller outside statsmodels. Inputs with one row for each
    row of a first input (exog next to endog, weights next to observations)
    use `_match_to_first` there. `func=None` names the statsmodels function
    that the user called, as `Class.method`, in the messages.
  - Tests cover the same labels reordered, different labels and a default
    index, with the option off (the warning and the old result) and on (the
    matched result, or the `ValueError`), set with
    `statsmodels.option_context`.
- For the degenerate input that a change touches (empty, constant, NaN,
  rank-deficient design), raise a clear error or return NaN by a documented
  rule, and test it. Do not return a plausible number silently. Silence a
  warning only around the statement that causes it, not a whole function.
- Every `warnings.warn` passes
  `stacklevel=_stacklevel_outside_statsmodels()`, from
  `statsmodels.tools.sm_exceptions`, so that the warning points at the code of
  the user however deep the call is. Do not pass a number, or a level from one
  function to another: `tools/tests/test_warning_stacklevel.py` fails on any
  other value that is not listed in it with its reason.

## Testing conventions

- Tests live in a `tests/` subpackage next to the code
  (`statsmodels/<area>/tests/test_*.py`). Reference values from other
  packages (R, Stata, SAS, a prior statsmodels version) go in a sibling
  `tests/results/` directory — document *where* each reference value came
  from and why it might not match exactly.
- The preferred style is pure modern `pytest` with `pytest.mark.parametrize`
  for multiple cases, and `pytest` fixtures for shared setup.
- Avoid `unittest.TestCase` style for new tests.
- Statistical/numerical claims should be validated against an existing
  package or known closed-form result wherever possible (this project
  follows a test-driven-development norm for new models/statistical
  functions) — an internal-consistency-only test suite (e.g. "shape is
  right", "output is finite") is necessary but not sufficient.
- A regression test must fail on `main` and pass with the fix: run it on both,
  and check that each branch the change adds is guarded (alter the changed
  line and a test must fail). Parametrize over the cases the code branches on.
- Test a function that takes numeric array input with several dtypes, not
  only `float64`, and check that each gives the `float64` result. The usual
  set is `bool`, `int8`, `uint8`, `np.intp`, `float32` and `float64`, all
  holding the same values (0 and 1 where `bool` is included), parametrized
  over the dtype. Compare `float32` at single precision where the code keeps
  it. A missing conversion at entry shows up this way: small integer types
  overflow in products (`x @ x`, `x**2`), `uint8` wraps around in negation
  and differences (`-x`, `x - y`, `np.diff`), and `np.sqrt` or `np.log` of
  `int8`, `uint8` or `bool` data is half precision. Add other dtypes where
  the function calls for them, for example `bool` for arguments that are
  masks or indicators.
- Where a function takes pandas input, also test the pandas dtypes that hold
  missing values with the `nullable_dtype` fixture (masked `Float64`, `Int64`,
  ... and pyarrow dtypes): the input with `pd.NA` must give the result of the
  float64 input with NaN in the same places.
- Where a function accepts complex input, also test `complex64` and
  `complex128`, with two kinds of values: real data promoted to complex, so
  that the imaginary part is 0, and complex data with a nonzero imaginary
  part, including purely imaginary values (real part 0). Promoted real data
  must give the `float64` result; check complex data against a closed form
  or another package. Code written for real data often fails for complex
  data, even when the imaginary part is 0: `x.T @ x` needs the conjugate
  transpose, sorting and `<` compare complex values lexicographically, and a
  cast to a real dtype drops the imaginary part with only a `ComplexWarning`.
- Use `rtol`, and give a reason for every `atol` (the default `atol` of
  `np.isclose` is 1e-8 and treats small valid values as zero). Do not assert
  exact zero or NaN for a value that is zero only because of rounding, and do
  not assert on where an optimizer stops; compare at fixed parameters.
- The CI also runs the tests on Pyodide (wasm32, 32-bit `intp`). Do not rely
  there on `LinAlgError` for singular matrices, on floating-point warnings,
  on borderline rank decisions, or on int64 arrays as sizes or repeat counts
  (`np.repeat(x, w)` raises; use `w.astype(np.intp)`).
- Two sharp edges that will make a locally-green test suite fail once
  merged — **verify against the actual `pytest` run in this repo, not just
  by reading the code**:
  - **Global RNG state is protected.** `statsmodels/conftest.py` has an
    autouse fixture (`check_global_randomstate_usage`) that asserts the
    legacy global `np.random` singleton state is unchanged after every
    test. Use a seeded `np.random.default_rng(seed)` `Generator` in new
    tests, not bare `np.random.randn(...)`/`np.random.seed(...)`. If a test
    genuinely must touch the global singleton, mark it
    `@pytest.mark.singleton_randomstate`.
  - **Many warnings are promoted to errors.** `pyproject.toml`'s
    `[tool.pytest.ini_options] filterwarnings` turns a long list of
    `DeprecationWarning`/`FutureWarning` patterns into hard test failures.
    New code must not exercise deprecated pandas/numpy/scipy code paths,
    and should assume that list grows over time — a warning that's merely
    "ignored" today may be promoted to `error` later.
  - Other markers worth knowing: `slow`, `example`, `matplotlib`,
    `high_memory`, `low_precision`, `polars`, `joblib`, `todo`, `smoke`.
    `xfail_strict = true` and `empty_parameter_set_mark = "fail_at_collect"`
    are both set — an `xfail` that unexpectedly passes, or a parametrize
    call that resolves to zero cases, both fail collection/CI.
- Run the suite locally before claiming it passes:
  `pytest -n auto statsmodels/<area>/tests/test_new_thing.py`, and at least
  the containing subpackage's full test dir if the change touches shared
  base classes. Full-suite runs are slow; use `--skip-slow` /
  `-m "not slow"` and `pytest-xdist` (`-n auto`) for iteration. Recommended
  to use `--skip-examples` in full test runs to not test the example notebooks.
  When running the full test suite in parallel using pytest-xdist, it is recommended
  ``export OPENBLAS_NUM_THREADS=1`` to avoid oversubscription of CPU cores
  in multithreaded BLAS code (or ``$env:OPENBLAS_NUM_THREADS=1`` on Windows PowerShell).
- The standard fast full test command is:

```bash
export OPENBLAS_NUM_THREADS=1
pytest -n auto -m "(not slow and not example)" statsmodels
```

## New estimator / model architecture

New models and results classes are expected to fit the existing framework,
not reimplement it standalone:

- Subclass `statsmodels.base.model.Model` (or a more specific base such as
  `statsmodels.tsa.base.tsa_model.TimeSeriesModel`) for the model, and the
  matching `*Results` base for the results object, rather than writing a
  bespoke class hierarchy from scratch.
- Follow existing naming for fitted quantities: `params`, `bse`, `tvalues`,
  `pvalues`, `conf_int()`, and provide a `summary()` — don't invent
  differently-named equivalents unless the base API genuinely doesn't fit.
- Check for prior art before designing a new results API. E.g. IRF-style
  output already has a convention in
  `statsmodels.tsa.vector_ar.irf.IRAnalysis` (`irfs`, `cum_effects`,
  `plot()`); a new estimator producing IRFs should look like that rather
  than inventing parallel naming.
- If the method rests on a nontrivial identification/statistical assumption
  (e.g. a particular ordering, exogeneity, or orthogonality requirement),
  say so explicitly in the class docstring — "the math is correct given
  assumption X" is not enough if X is never stated for the caller.

## Git / commit conventions

- **One branch, one feature.** Don't bundle unrelated changes.
  - The exception is a large batch of very similar changes, which is accepted
    in a single PR. For example, adding the same validation to one kind of
    parameter across many functions, or applying the same fix at many call
    sites. Describe the pattern once in the PR description, list the functions
    that were changed, and keep the change uniform so it can be checked
    mechanically. Each changed function still needs a test (parametrize over
    the shared pattern where possible). The batch must still be worth a pull
    request: applying a fix for a contrived edge case everywhere does not
    make it worthwhile.
- Commit subject line under ~80 chars; prefix with the informal type tag
  used throughout `git log` (see `docs/source/dev/maintainer_notes.rst`):
  - `ENH:` new feature
  - `BUG:` bug fix
  - `STY:` style-only change (formatting, no logic change)
  - `DOC:` docs/docstring/comment changes
  - `CMP:` compiled-code issues (Cython/C regeneration, etc.)
  - `TST:` test-only change, unrelated to a specific bug fix
  - `REF:` refactoring
  - `REL:` release-related
- Reference/close issues via `#XXXX`, `GH-XXXX`, or `gh-XXXX` in the commit
  message where applicable, not only in the PR description. Squash fix-up
  commits (for example "Add the PR number") before the PR is ready.
- Check every claim in the PR description, commit message and release note by
  running code. Write `closes #XXXX` only if the PR fully fixes the issue
  (otherwise `xref #XXXX`), and remove unused template lines such as
  `closes #xxxx`.
- Every non-trivial PR needs: tests, numpydoc docstrings, a docs entry if
  it's new public API, and a release-notes line — a PR description claiming
  "N/N tests pass" should be independently verified by actually running
  those tests in this repo (its `conftest.py` enforces rules — random-state
  hygiene, warnings-as-errors — that a standalone/ad hoc test run elsewhere
  won't catch).

## Pull requests: the AI disclosure is mandatory

Every pull request to this repository must disclose whether AI tools were
used, in the `AI Disclosure` section of the PR description. This is required
by the [AI Policy](docs/source/dev/ai-policy.rst) (a PR without it will be
rejected) and is enforced by the `AI Policy Disclosure Check` CI job
(`.github/workflows/ai-policy-check.yml`), which fails until the section is
present and completed. **If you are an AI agent, or an AI tool helped write any
part of the change, this applies to you and the answer is "AI tools were
used".** Never tick "No AI tools were used" for work you did.

- **The PR template is not applied for you.** `.github/PULL_REQUEST_TEMPLATE.md`
  only pre-fills the description in the GitHub web UI. `gh pr create --body`,
  `--body-file`, `--fill`, the REST API and GitHub MCP tools all skip it, and
  writing your own description from scratch is how the section usually gets
  lost. Read the template and copy its `AI Disclosure` section, unchanged, into
  the body you submit. The template is the source of truth.
- **Do not reword, reorder or drop the two checkboxes.** The check matches the
  exact option text (`No AI tools were used` / `AI tools were used`), so
  replacing the boxes with your own bullets, prose ("prepared with AI
  assistance") or a differently worded sentence fails, even if it is honest.
- **Tick exactly one box and fill in the placeholders.** For AI use, replace
  both `<...>` placeholders with the real tool name(s) and how they were used.
  A completed disclosure looks like:

  ```markdown
  #### AI Disclosure

  Contributions must comply with the statsmodels [AI Policy](https://www.statsmodels.org/devel/dev/ai-policy.html).

  - [ ] No AI tools were used to develop this pull request.
  - [x] AI tools were used.
        Tool(s): Claude Code (Claude Sonnet 5.5).
        Used for: drafting the fix and its regression test.
        I have personally read, understood, and can explain every line of this diff, and
        have verified the statistical/numerical correctness of the change.
  ```

- **A human must review before the PR is submitted.** The last sentence of the
  second option is a statement by the human submitter, so ticking that box is
  their attestation, not yours. Open a PR only when the user has asked you to,
  and if they have not reviewed the diff, tell them to do so first instead of
  asserting it for them. The AI Policy does not permit an autonomous agent to
  open a PR with no human review.
- **Keep the section when you edit the description.** Rewriting the body later
  (for example with `gh pr edit --body`) has the same failure mode as writing
  it: re-read the current body and preserve the `AI Disclosure` section.
- **Confirm the check passes.** After opening or editing a PR, look at the
  `AI Policy Disclosure Check` result (`gh pr checks`). If it fails, the log and
  the summary of the run say what is wrong and include the section to use. Fix
  the description; the check re-runs when it is edited. Do not leave it failing.

## Working in this repo as an agent

- When editing large existing files, prefer targeted, minimal diffs over
  regenerating the whole file (e.g. via an AST round-trip) — whole-file
  regeneration silently drops comments and can reformat unrelated code,
  producing a noisy, hard-to-review diff.
- Don't run destructive git operations (`reset --hard`, force-push,
  branch deletion) against branches you didn't create in the current
  session without checking `git status`/`git log` first — this checkout
  may be shared with other in-progress work.
