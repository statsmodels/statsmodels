from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal
import itertools
import math
import os
import re
from typing import Any, Literal, NamedTuple
import warnings

import numpy as np
import pandas as pd

from statsmodels.tools._validation import is_int_like, match_by_labels, string_like
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.data import _to_pandas
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

HAVE_PATSY = False
HAVE_FORMULAIC = False

try:
    import patsy
    import patsy.missing

    class NAAction(patsy.missing.NAAction):
        # monkey-patch so we can handle missing values in 'extra' arrays later
        def _handle_NA_drop(self, values, is_nas, origins):
            total_mask = np.zeros(is_nas[0].shape[0], dtype=bool)
            for is_NA in is_nas:
                total_mask |= is_NA
            good_mask = ~total_mask
            self.missing_mask = total_mask
            return [v[good_mask, ...] if v.ndim > 1 else v[good_mask] for v in values]

    HAVE_PATSY = True

except ImportError:

    class NAAction:
        def __init__(self, on_na="", na_types=("",)):
            pass


try:
    import formulaic
    import formulaic.parser
    import formulaic.parser.algos
    import formulaic.parser.types
    import formulaic.utils.constraints

    HAVE_FORMULAIC = True
except ImportError:
    # Nothing to do if formulaic is not available
    pass


DEFAULT_FORMULA_ENGINE = os.environ.get("SM_FORMULA_ENGINE", None)
if DEFAULT_FORMULA_ENGINE not in ("formulaic", "patsy", None):
    raise ValueError(f"Invalid value for SM_FORMULA_ENGINE: {DEFAULT_FORMULA_ENGINE}")
if DEFAULT_FORMULA_ENGINE is None:
    if HAVE_PATSY:
        DEFAULT_FORMULA_ENGINE = "patsy"
    elif HAVE_FORMULAIC:
        DEFAULT_FORMULA_ENGINE = "formulaic"
    else:
        raise ImportError("One of patsy or formulaic must be installed to use statsmodels")
elif DEFAULT_FORMULA_ENGINE == "patsy" and not HAVE_PATSY:
    raise RuntimeError(
        "The DEFAULT_FORMULA_ENGINE is set to 'patsy', but patsy is not installed. "
        "Please install patsy or change the environment variable SM_FORMULA_ENGINE "
        "to 'formulaic'."
    )
elif DEFAULT_FORMULA_ENGINE == "formulaic" and not HAVE_FORMULAIC:
    raise RuntimeError(
        "The DEFAULT_FORMULA_ENGINE is set to 'formulaic', but formulaic is not "
        "installed. Please install formulaic or change the environment variable "
        "SM_FORMULA_ENGINE to 'patsy'."
    )


EVAL_ENV_WARNING = """\
EvalEnvironment is deprecated and support be removed in a future version. You can
pass variables using a dict[str, value] where str is the variable name and the
value is the array of values.
"""


def _deprecate_bool_eval_env(eval_env):
    """
    Use a bool eval_env as the int that it is, with a FutureWarning

    0.15.0 used True and False as 1 and 0.
    """
    if isinstance(eval_env, bool):
        warnings.warn(
            "A bool eval_env is deprecated and will raise a TypeError in "
            f"statsmodels 0.18. It is used as {int(eval_env)}. Pass an int.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return int(eval_env)
    return eval_env


def _check_data(data):
    """
    Check if data is a DataFrame and issue a warning if it is not.

    Parameters
    ----------
    data : dict, list, recarray, or DataFrame
        The data used to create a formula.

    Notes
    -----
    Warns if data is not a DataFrame.
    """
    if not isinstance(data, pd.DataFrame):
        warnings.warn(
            f"Using {type(data).__name__} data structures with formula is "
            "deprecated and will be removed in a future version of statsmodels. "
            "DataFrames are the only supported data structure.",
            DeprecationWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


def _maybe_convert_data(data, using_patsy):
    """
    Convert the columns of formula data that the formula engines mishandle.

    The nullable and pyarrow numeric and boolean columns of a DataFrame, and
    such Series in a dict, become columns of their NumPy dtype if they hold
    no missing values (``pd.NA``). Otherwise they become float64 with NA as
    NaN, except that boolean columns become object columns of bool with NA
    as NaN for patsy, which treats NumPy bool data as categorical. String
    columns become object columns with NA as NaN. Other data are returned
    unchanged.
    """

    def is_nullable(dtype):
        # the masked and pyarrow numeric and boolean dtypes, not SparseDtype
        return dtype.kind in "biuf" and hasattr(dtype, "numpy_dtype")

    def needs_conversion(dtype):
        return is_nullable(dtype) or isinstance(dtype, pd.StringDtype)

    def convert(col):
        dtype = col.dtype
        if isinstance(dtype, pd.StringDtype):
            values = col.to_numpy(dtype=object, na_value=np.nan)
        elif not col.hasnans:
            values = col.to_numpy(dtype=dtype.numpy_dtype)
        else:
            to = object if dtype.kind == "b" and using_patsy else float
            values = col.to_numpy(dtype=to, na_value=np.nan)
        # The dtype keeps object strings, which pandas 3 would infer as str
        return pd.Series(values, index=col.index, name=col.name, dtype=values.dtype)

    if isinstance(data, dict):
        converted = {
            key: convert(val)
            for key, val in data.items()
            if isinstance(val, pd.Series) and needs_conversion(val.dtype)
        }
        return {**data, **converted} if converted else data
    if not isinstance(data, pd.DataFrame) or not any(
        needs_conversion(dt) for dt in data.dtypes
    ):
        return data
    data = data.copy()
    for col in data:
        if needs_conversion(data[col].dtype):
            data[col] = convert(data[col])
    return data


def _restore_rows(matrix, index, pandas):
    """
    Label the rows of a formulaic pandas ModelMatrix, or convert it to NumPy.

    Parameters
    ----------
    matrix : ModelMatrix
        A model matrix with pandas output.
    index : Index
        The labels of its rows.
    pandas : bool
        Keep pandas output if True, otherwise convert to NumPy.

    Returns
    -------
    ModelMatrix
        The relabeled pandas matrix, or a NumPy matrix with the same spec.
    """
    if pandas:
        matrix.index = index
        return matrix
    spec = matrix.model_spec.update(output="numpy")
    return formulaic.ModelMatrix(matrix.to_numpy(), spec=spec)


# A number in scientific notation, as Python writes it
_SCIENTIFIC_NUMBER = re.compile(r"(?:\d+\.?\d*|\.\d+)[eE][+-]?\d+")


def _formulaic_tokens(constraints):
    """
    Return formulaic's tokens of the constraints and the span of each.

    The span of a token, ``(start, end)`` with ``end`` excluded, runs from
    its start to the start of the next token, without the whitespace between
    them. formulaic's ``source_end`` of a quoted name, such as "`a b`",
    misses the closing backtick.
    """
    tokens = list(formulaic.parser.algos.tokenize(constraints))
    starts = [token.source_start for token in tokens] + [len(constraints)]
    spans = [
        (start, start + len(constraints[start:stop].rstrip()))
        for start, stop in itertools.pairwise(starts)
    ]
    return tokens, spans


def _formulaic_numbers(constraints):
    """
    Write the numbers in scientific notation in decimal notation for formulaic.

    formulaic's tokenizer splits "1e-3" into the name "1e", the operator "-"
    and the value 3, and reads "1e3" as a name. Each such number is written
    in decimal notation with the digits of the shortest representation of its
    float, so that "x = 1e-3" becomes "x = 0.001" and "x = 1.5E+2" becomes
    "x = 150", which formulaic reads as the same float. formulaic's tokenizer
    finds the names, so a number in a name, such as "np.clip(x, 1e-3, 1)", or
    a quoted name, such as "`1e3`", is left unchanged, and so is a number too
    large for a float.

    Parameters
    ----------
    constraints : str
        The constraints, separated by commas.

    Returns
    -------
    str
        The constraints with the numbers in decimal notation.
    """
    tokens, spans = _formulaic_tokens(constraints)
    token_ends = {end for _, end in spans}
    name = formulaic.parser.types.Token.Kind.NAME
    pieces = []
    last = 0
    for token, (start, _) in zip(tokens, spans, strict=True):
        if token.kind is not name or start < last:
            continue
        match = _SCIENTIFIC_NUMBER.match(constraints, start)
        # The number must end where a token ends, so that "1e-3x" is not read
        # as the number 1e-3 followed by x
        if match is None or match.end() not in token_ends:
            continue
        value = float(match.group())
        if not math.isfinite(value):
            continue
        pieces.append(constraints[last : match.start()])
        pieces.append(format(Decimal(repr(value)), "f"))
        last = match.end()
    return "".join(pieces) + constraints[last:]


def _formulaic_paren(token):
    """Return 1 for an opening parenthesis, -1 for a closing one, else 0."""
    if token.kind is not formulaic.parser.types.Token.Kind.CONTEXT:
        return 0
    return {"(": 1, ")": -1}.get(token.token, 0)


def _formulaic_operand_end(tokens, start):
    """
    Return the index of the last token of the operand that starts at start.

    The operand is a name, a value or a term in parentheses. None if there is
    no operand at start.
    """
    kind = formulaic.parser.types.Token.Kind
    if start >= len(tokens):
        return None
    if tokens[start].kind in (kind.NAME, kind.VALUE, kind.PYTHON):
        return start
    if _formulaic_paren(tokens[start]) != 1:
        return None
    depth = 0
    for k in range(start, len(tokens)):
        depth += _formulaic_paren(tokens[k])
        if depth == 0:
            return k
    return None


def _formulaic_signs(constraints):
    """
    Rewrite the signs after an operator so that formulaic can parse them.

    formulaic's tokenizer joins an operator and the signs that follow it,
    also with spaces between them, into one operator that it does not know,
    such as "=-" in "x = -0.7", "+-" in "x + -z", "*-" in "2 * -z" or "=+"
    in "x = +0.7". The signs that follow the operator are combined into one
    and put in parentheses with the term that they apply to, a minus kept
    and a plus dropped, so that "x = -0.7" becomes "x = (-0.7)", "x + -z"
    becomes "x + (-z)", "x = 1, -z = 2" becomes "x = 1, (-z) = 2" and
    "x = +0.7" becomes "x = (0.7)". As with patsy, the term includes the
    products and quotients that follow it, so that "z / -2 * 3 = x" becomes
    "z / (-2 * 3) = x" and "z / +2 * 3 = x" becomes "z / (2 * 3) = x".
    formulaic parses the result to the same constraints as patsy parses the
    original. Signs at the start of a term without an operator before it are
    combined into one, which formulaic parses. formulaic's tokenizer finds
    the operators, so names that contain operators and signs, such as
    "np.clip(x, -1, 1)", are left unchanged.

    Parameters
    ----------
    constraints : str
        The constraints, separated by commas.

    Returns
    -------
    str
        The constraints with the signs rewritten.
    """
    kind = formulaic.parser.types.Token.Kind
    tokens, spans = _formulaic_tokens(constraints)
    replace = {}
    close = defaultdict(int)
    for i, token in enumerate(tokens):
        if token.kind is not kind.OPERATOR or len(token.token) < 2:
            continue
        prev = tokens[i - 1] if i > 0 else None
        # The first operator is binary if it follows an operand
        binary = prev is not None and (
            prev.kind in (kind.NAME, kind.VALUE, kind.PYTHON)
            or _formulaic_paren(prev) == -1
        )
        operator = token.token[0] if binary else ""
        signs = token.token[len(operator) :]
        if set(signs) - {"+", "-"}:
            # Operators such as "==" are left for formulaic to report
            continue
        sign = "-" if signs.count("-") % 2 == 1 else ""
        if not binary:
            # formulaic parses a single sign at the start of a term
            replace[i] = sign
            continue
        # The signs apply to the operand and the products and quotients that
        # follow it, as with patsy, which matters after a division
        end = _formulaic_operand_end(tokens, i + 1)
        while end is not None and end + 1 < len(tokens):
            following = tokens[end + 1]
            if following.kind is not kind.OPERATOR or following.token[0] not in "*/":
                break
            end = _formulaic_operand_end(tokens, end + 2)
        if end is None:
            continue
        replace[i] = f"{operator} ({sign}"
        close[end] += 1
    if not replace:
        return constraints
    # Each token is followed by its closing parentheses and the whitespace
    # before the next token
    pieces = [constraints[: spans[0][0]]]
    for k, (start, end) in enumerate(spans):
        stop = spans[k + 1][0] if k + 1 < len(spans) else len(constraints)
        pieces.append(replace.get(k, constraints[start:end]) + ")" * close[k])
        pieces.append(constraints[end:stop])
    return "".join(pieces)


class _FormulaOption:
    """
    Container for the global formula-related options.

    The formula engine starts as the one selected when
    ``statsmodels.formula`` is imported: the ``SM_FORMULA_ENGINE``
    environment variable if it is set, otherwise patsy if it is installed,
    otherwise formulaic.
    """

    def __init__(self):
        self._formula_engine = DEFAULT_FORMULA_ENGINE
        self._allowed_options = tuple()
        if HAVE_PATSY:
            self._allowed_options += ("patsy",)
        if HAVE_FORMULAIC:
            self._allowed_options += ("formulaic",)
        self.ordering = "legacy"

    @property
    def formula_engine(self) -> Literal["patsy", "formulaic"]:
        """
        Get or set the formula engine.

        Returns
        -------
        {"patsy", "formulaic"}
            The name of the formula engine.
        """
        return self._formula_engine

    @formula_engine.setter
    def formula_engine(self, value: Literal["patsy", "formulaic"]) -> None:
        self._formula_engine = string_like(
            value, "formula_engine", options=self._allowed_options, lower=False
        )

    @property
    def ordering(self):
        """
        Get or set the ordering.

        Returns
        -------
        {"degree", "sort", "none", "legacy"}
            The name of the ordering. Only used if engine is formulaic.
        """
        return self._ordering

    @ordering.setter
    def ordering(self, value: str):
        self._ordering = string_like(
            value,
            "ordering",
            options=("degree", "sort", "none", "legacy"),
            lower=False,
        )


class _Default:
    def __init__(self, name=""):
        self._name = name

    def __str__(self):
        return self._name

    def __repr__(self):
        return self._name


_NoDefault = _Default("<no default value>")


def _match_constraint_labels(
    constraints, variable_names, func, names=("r_matrix", "q_matrix"), to_numpy=True
):
    """
    Match a labelled constraint matrix and constraint values by label

    Parameters
    ----------
    constraints : array_like, tuple, str, list or dict
        The constraints as passed to ``get_linear_constraints``.
    variable_names : sequence of str
        The names of the variables, the reference for the columns of a
        DataFrame constraint matrix and for the index of a Series that holds
        one constraint.
    func : str
        The name of the function that the user called, for the messages.
    names : tuple of str or str
        The names of the constraint matrix and of the constraint values in
        `func`, for the messages. A str is the name of the argument that
        holds the constraint matrix or a tuple of the matrix and the values.
    to_numpy : bool
        Whether to return pandas inputs as arrays.

    Returns
    -------
    constraints
        `constraints` with a pandas constraint matrix and constraint values
        replaced by arrays if `to_numpy`, reordered if they were matched. The
        constraint
        values are matched to the index of a DataFrame constraint matrix, or
        to the rows 0, 1, ..., r - 1 of a constraint matrix without row
        labels. Strings, lists of strings and dicts, which use the names, and
        inputs without pandas labels are returned unchanged.

    Notes
    -----
    The rule is that of ``match_by_labels``: with the option
    ``future.match_labels`` off, the inputs are used by position as before,
    with a ``LabelMatchingWarning`` where matching would change them.
    """
    pandas_types = (pd.Series, pd.DataFrame)
    is_tuple = isinstance(constraints, tuple) and len(constraints) == 2
    r_matrix, q_matrix = constraints if is_tuple else (constraints, None)
    if isinstance(r_matrix, (str, dict, list)) or not (
        isinstance(r_matrix, pandas_types) or isinstance(q_matrix, pandas_types)
    ):
        return constraints
    if isinstance(names, str):
        names = (f"{names}[0]", f"{names}[1]") if is_tuple else (names, "")
    if isinstance(r_matrix, pandas_types):
        r_matrix = match_by_labels(
            r_matrix,
            names=[names[0]],
            func=func,
            reference=pd.Index(list(variable_names)),
            reference_name="the parameter names",
            axis=1 if isinstance(r_matrix, pd.DataFrame) else 0,
            stacklevel=None,
        ).arrays[0]
    if isinstance(q_matrix, pandas_types):
        if isinstance(r_matrix, pd.DataFrame):
            rows, rows_name = r_matrix.index, f"{names[0]}.index"
        else:
            n_rows = np.shape(r_matrix)[0] if np.ndim(r_matrix) == 2 else 1
            rows, rows_name = pd.RangeIndex(n_rows), f"the rows of {names[0]}"
        q_matrix = match_by_labels(
            q_matrix,
            names=[names[1]],
            func=func,
            reference=rows,
            reference_name=rows_name,
            stacklevel=None,
        ).arrays[0]
    if to_numpy and isinstance(r_matrix, pandas_types):
        r_matrix = r_matrix.to_numpy()
    if to_numpy and isinstance(q_matrix, pandas_types):
        q_matrix = q_matrix.to_numpy()
    return (r_matrix, q_matrix) if is_tuple else r_matrix


class LinearConstraintValues(NamedTuple):
    """
    Container for the result of parsing a linear constraint.

    Attributes
    ----------
    constraint_matrix : ndarray
        The constraint coefficient matrix.
    constraint_values : ndarray
        The constraint constant values.
    variable_names : list of str
        The names of the variables in the constraint matrix.
    """

    constraint_matrix: np.ndarray
    constraint_values: np.ndarray
    variable_names: list[str]


class FormulaManager:
    """
    Abstraction class that provides a common interface to patsy and formulaic.

    Designed to aid in the transition from patsy to formulaic.

    Parameters
    ----------
    engine : {"patsy", "formulaic"}, optional
        The formula engine to use. If None, the default engine, which appears
        in the attribute statsmodels.formula.options.formula_engine, is used.

    Raises
    ------
    ValueError
        If the selected engine is not "patsy" or "formulaic".
    ImportError
        If the selected engine is not installed.
    """

    def __init__(self, engine: Literal["patsy", "formulaic"] | None = None):
        self._engine = self._get_engine(engine)
        self._using_patsy = self._engine == "patsy"
        self._spec = None
        self._missing_mask = None

    @staticmethod
    def _get_engine(
        engine: Literal["patsy", "formulaic"] | None = None,
    ) -> Literal["patsy", "formulaic"]:
        """
        Check user engine selection or get the default engine to use.

        Parameters
        ----------
        engine : {"patsy", "formulaic"}, optional
            The formula engine to use. If None, the default engine, which appears
            in the attribute statsmodels.formula.options.formula_engine, is used.

        Returns
        -------
        engine : {"patsy", "formulaic"}
            The selected engine.

        Raises
        ------
        ValueError
            If the selected engine is not "patsy" or "formulaic".
        ImportError
            If the selected engine is not installed.
        """
        _engine: Literal["patsy", "formulaic"]

        if engine is not None:
            _engine = engine
        else:
            import statsmodels.formula

            _engine = statsmodels.formula.options.formula_engine

        assert _engine is not None
        _engine = string_like(
            _engine, "engine", options=("patsy", "formulaic"), lower=False
        )
        # Ensure selected engine is available
        msg = f"{_engine} is not available. Please install {_engine}."
        if (
                (_engine == "patsy" and not HAVE_PATSY) or
                (_engine == "formulaic" and not HAVE_FORMULAIC)
        ):
            raise ImportError(msg)

        return _engine

    @property
    def engine(self):
        """Get the formula engine."""
        return self._engine

    @property
    def spec(self):
        """
        Get the model specification. Only available after calling get_matrices.
        """
        return self._spec

    @property
    def factor_evaluation_error(self):
        """
        Get the engine-specific error that may occur when evaluating a factor.
        """
        if self._using_patsy:
            return patsy.PatsyError
        else:
            return formulaic.errors.FactorEvaluationError

    @property
    def formula_materializer_error(self):
        """
        Get the engine-specific error that may occur when materializing a formula.
        """
        if self._using_patsy:
            return patsy.PatsyError
        else:
            return formulaic.errors.FormulaMaterializerNotFoundError

    @property
    def missing_mask(self):
        """
        Get a mask indicating if data are missing.

        Returns
        -------
        ndarray, Series, or None
            A boolean array or Series indicating if data are missing, True
            if missing, or None if get_matrices has not yet been called.
        """
        return self._missing_mask

    @property
    def intercept_term(self):
        """
        Get the formula-engine-specific intercept term.

        Returns
        -------
        Term
            The intercept term.
        """
        if self._using_patsy:
            from patsy.desc import INTERCEPT

            return INTERCEPT
        else:
            from formulaic.parser.types.factor import Factor
            from formulaic.parser.types.term import Term

            return Term((Factor("1"),))

    @property
    def model_spec_type(self):
        """
        Returns the engine-specific model specification type.

        Returns
        -------
        type[ModelSpec] or type[DesignInfo]
            The model specification type. For formulaic this is ModelSpec;
            for patsy it is DesignInfo.
        """
        if self._using_patsy:
            return patsy.design_info.DesignInfo
        else:
            return formulaic.model_spec.ModelSpec

    @staticmethod
    def _legacy_orderer(
        formula: str, data: pd.DataFrame, context: int | Mapping[str, Any]
    ) -> formulaic.Formula:
        """
        Function to order a formulaic formula so when materialized it matches patsy.

        Parameters
        ----------
        formula : str
            The string formula. If not a string, it is returned as is.
        data : DataFrame
            The data used to materialize the formula.
        context : int or Mapping[str, Any]
            The context used to evaluate the formula.

        Returns
        -------
        Formula
            The ordered formula.
        """
        if isinstance(formula, (formulaic.Formula, formulaic.ModelSpec)):
            return formula
        if is_int_like(context, strict=True):
            context = int(context) + 1
        feature_flags = formulaic.parser.DefaultFormulaParser.FeatureFlags.TWOSIDED
        parser = formulaic.parser.DefaultFormulaParser(feature_flags=feature_flags)
        _formula = formulaic.Formula(formula, _parser=parser, _ordering="none")
        if hasattr(_formula, "rhs"):
            rhs_formula = _formula.rhs
            lhs_formula = _formula.lhs
        else:
            rhs_formula = _formula
            lhs_formula = None
        # Only the right-hand side is materialized: the left-hand side does not
        # affect the order, and it is not in the data when predicting
        rhs = formulaic.model_matrix(rhs_formula, data, context=context)
        include_intercept = any(
            (term.degree == 0 and str(term) == "1") for term in rhs_formula
        )
        parser = formulaic.parser.DefaultFormulaParser(
            feature_flags=feature_flags, include_intercept=include_intercept
        )
        original = list(parser.get_terms(str(rhs_formula)).root)
        categorical_variables = list(rhs.model_spec.factor_contrasts.keys())

        def all_cat(term):
            return all(f in categorical_variables for f in term.factors)

        def drop_terms(term_list, terms):
            for term in terms:
                term_list.remove(term)

        intercept = [term for term in original if term.degree == 0]
        drop_terms(original, intercept)
        cats = sorted(
            [term for term in original if all_cat(term)], key=lambda term: term.degree
        )
        drop_terms(original, cats)
        conts = defaultdict(list)
        for term in original:
            cont = [
                factor for factor in term.factors if factor not in categorical_variables
            ]
            conts[tuple(sorted(cont))].append((term, term.degree))
        final_conts = []
        for _, value in conts.items():
            tmp = sorted(value, key=lambda term_degree: term_degree[1])
            final_conts.extend([value[0] for value in tmp])
        if lhs_formula is not None:
            return formulaic.Formula(
                lhs=formulaic.Formula(lhs_formula, _ordering="none"),
                rhs=formulaic.Formula(intercept + cats + final_conts, _ordering="none"),
                _ordering="none",
            )
        else:
            return formulaic.Formula(intercept + cats + final_conts, _ordering="none")

    def get_matrices(
        self,
        formula,
        data,
        eval_env=0,
        pandas=True,
        na_action=None,
        prediction=False,
    ) -> (
        np.ndarray
        | tuple[np.ndarray, np.ndarray]
        | pd.DataFrame
        | tuple[pd.DataFrame, pd.DataFrame]
    ):
        """
        Get the model matrices or design matrices from a formula and data.

        Parameters
        ----------
        formula : str, Formula, ModelDesc, ModelSpec or DesignInfo
            The formula, as a string or an engine-specific formula object, or
            the model specification of an existing design (a formulaic
            ``ModelSpec`` or a patsy ``DesignInfo``), which is applied to data.
        data : DataFrame, dict or recarray
            The data to use when evaluating the formula. A Polars DataFrame is
            converted to pandas. Data structures other than a DataFrame are
            deprecated.
        eval_env : int or dict, optional
            Additional context to use when evaluating the formula: the number
            of stack frames above the caller in which variables are looked
            up, or a dict that maps names to values. A patsy
            ``EvalEnvironment`` is accepted but deprecated.

            .. deprecated:: 0.16.0

               True and False give a ``FutureWarning`` and are used as 1 and
               0. They will raise a ``TypeError`` in statsmodels 0.18.
        pandas : bool, optional
            Return a DataFrame if true, otherwise return a numpy array.
        na_action : NAAction or str, optional
            The action to take on missing values.
        prediction : bool, optional
            True if using the formula for prediction. In this case, only the
            right-hand side is evaluated using data, and only its design
            matrix is returned.

            .. versionchanged:: 0.16.0

               The left-hand side of a formula is no longer evaluated, so it
               need not be in data. Previously, patsy evaluated it and
               returned both matrices, and formulaic raised when it was
               missing.

        Returns
        -------
        DataFrame, ndarray, or tuple of DataFrame or ndarray
            The design matrix of a one-sided formula or of a model
            specification, or a tuple of the left-hand-side and
            right-hand-side matrices of a two-sided formula (only the
            right-hand side if prediction is True). DataFrames if pandas is
            True, otherwise NumPy arrays: patsy returns a ``DesignMatrix``
            (an ndarray subclass), and formulaic wraps either type in a
            ``ModelMatrix``.
        """
        # Convert Polars objects to pandas
        data = _to_pandas(data)
        _check_data(data)
        data = _maybe_convert_data(data, self._using_patsy)
        data = _check_complex(data, "data")
        eval_env = _deprecate_bool_eval_env(eval_env)
        if is_int_like(eval_env, strict=True):
            eval_env = int(eval_env) + 1
        if self._using_patsy:
            return_type = "dataframe" if pandas else "matrix"
            kwargs = {}
            if na_action:
                kwargs["NA_action"] = na_action
            if isinstance(eval_env, Mapping):
                _eval_env = patsy.eval.EvalEnvironment(
                    [{key: val} for key, val in eval_env.items()]
                )
            else:
                _eval_env = eval_env
                if isinstance(eval_env, patsy.eval.EvalEnvironment):
                    warnings.warn(
                        EVAL_ENV_WARNING,
                        FutureWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                elif not is_int_like(eval_env, strict=True):
                    raise TypeError("context (eval_env) must be an int or a dict.")
            if prediction and not isinstance(formula, patsy.design_info.DesignInfo):
                # Only the right-hand side is evaluated when predicting
                if not isinstance(formula, patsy.desc.ModelDesc):
                    formula = patsy.ModelDesc.from_formula(formula)
                formula = patsy.ModelDesc([], formula.rhs_termlist)
            if (
                isinstance(
                    formula, (patsy.design_info.DesignInfo, patsy.desc.ModelDesc)
                )
                or "~" not in formula
                or formula.strip().startswith("~")
            ):
                output = patsy.dmatrix(
                    formula, data, eval_env=_eval_env, return_type=return_type, **kwargs
                )
            else:  # "~" in formula:
                output = patsy.dmatrices(
                    formula, data, eval_env=_eval_env, return_type=return_type, **kwargs
                )
            if isinstance(output, tuple):
                self._spec = output[1].design_info
            else:
                self._spec = output.design_info
            if isinstance(na_action, NAAction):
                self._missing_mask = getattr(na_action, "missing_mask", None)
            return output

        else:  # self._engine == "formulaic":
            import statsmodels.formula

            kwargs = {}
            if pandas:
                kwargs["output"] = "pandas"
            else:
                kwargs["output"] = "numpy"

            if na_action:
                kwargs["na_action"] = na_action
            if isinstance(data, (dict, Mapping)):
                # Require a DataFrame to ensure that we can handle dropped
                if all(np.isscalar(v) for v in data.values()):
                    # Handle dict of scalars
                    _data = pd.DataFrame(data, index=[0])
                else:
                    _data = pd.DataFrame(data)
            elif isinstance(data, np.rec.recarray):
                _data = pd.DataFrame.from_records(data)
            else:
                _data = data

            _eval_env = eval_env
            if HAVE_PATSY:
                from patsy.eval import EvalEnvironment

                if isinstance(eval_env, EvalEnvironment):
                    warnings.warn(
                        EVAL_ENV_WARNING,
                        FutureWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )

                    ns = eval_env._namespaces
                    _eval_env = {}
                    for val in ns:
                        _eval_env.update(val)
            if not (isinstance(_eval_env, dict) or is_int_like(_eval_env, strict=True)):
                raise TypeError("context (eval_env) must be an int or a dict.")

            _ordering = statsmodels.formula.options.ordering
            if isinstance(formula, self.model_spec_type):
                _formula = formula
            elif _ordering == "legacy":
                _formula = self._legacy_orderer(formula, _data, context=_eval_env)
            else:
                feature_flags = (
                    formulaic.parser.DefaultFormulaParser.FeatureFlags.TWOSIDED
                )
                parser = formulaic.parser.DefaultFormulaParser(
                    feature_flags=feature_flags
                )
                _formula = formulaic.formula.Formula(
                    formula, _ordering=_ordering, _parser=parser
                )
            if prediction:
                if hasattr(_formula, "rhs"):
                    _formula = _formula.rhs
            original_index = _data.index
            na_drop = "na_action" in kwargs and kwargs["na_action"] == "drop"
            if na_drop:
                _data = _data.copy(deep=False)
                _data.index = pd.RangeIndex(_data.shape[0])
                # The rows kept are read from the index of pandas output,
                # which is converted to NumPy afterwards if requested
                kwargs["output"] = "pandas"

            output = formulaic.model_matrix(
                _formula, _data, context=_eval_env, **kwargs
            )
            if na_drop:
                single = isinstance(output, formulaic.ModelMatrix)
                rhs = output if single else output.rhs
                kept = np.asarray(rhs.index)
                is_missing = np.ones(_data.shape[0], dtype=bool)
                is_missing[kept] = False
                self._missing_mask = pd.Series(is_missing, index=original_index)
                # Selecting rows would drop the freq of a DatetimeIndex
                index = original_index[kept] if is_missing.any() else original_index
                if single:
                    output = _restore_rows(output, index, pandas)
                elif hasattr(output, "lhs") and len(output) == 2:
                    output = formulaic.ModelMatrices(
                        lhs=_restore_rows(output.lhs, index, pandas),
                        rhs=_restore_rows(output.rhs, index, pandas),
                    )
            if not isinstance(output, formulaic.ModelMatrix):
                if (
                    len(output) == 2
                    and hasattr(output, "lhs")
                    and hasattr(output, "rhs")
                ):
                    self._spec = output.rhs.model_spec
                    return output.lhs, output.rhs
                else:
                    raise ValueError(
                        "The formula has produced matrices that are not currently "
                        "supported."
                    )

            self._spec = output.model_spec
            return output

    def get_linear_constraints(
        self,
        constraints: np.ndarray | str | Sequence[str],
        variable_names: list[str],
        *,
        func: str | None = None,
        names: tuple[str, str] | str = ("r_matrix", "q_matrix"),
    ):
        """
        Get the linear constraints from the constraints and variable names.

        Parameters
        ----------
        constraints : str, list of str, dict, array_like or tuple
            The constraints. A string can hold several constraints separated
            by commas, and a list can hold one constraint per string. A dict
            maps variable names to the values they are constrained to. An
            array_like is the constraint matrix, with one row per constraint
            and one column per variable, and constrains each row to 0. A
            tuple holds the constraint matrix and the constraint values.

            The columns of a DataFrame constraint matrix, or the index of a
            Series that holds one constraint, are matched to
            `variable_names`, and the index of pandas constraint values to the
            index of a DataFrame constraint matrix, see
            :ref:`labelled_inputs`.

            .. versionchanged:: 0.16.0

               With formulaic, a sign directly after an operator, "=" or ","
               is accepted, for example "x = -0.7", "x = 0.7, -z = 0.1",
               "x + -z = 0", "x = 2 * -z" or "x = +0.7", and so are numbers
               in scientific notation, such as "x = 1e-3". They give the same
               constraints as with patsy. They raised a FormulaSyntaxError or
               a KeyError.
        variable_names : sequence of str
            The ordered list of variable names.

            .. versionchanged:: 0.16.0

               With patsy, names that are repeated, such as the intercepts of
               the mean, scale and smooth parts of a ProcessMLE model, no
               longer raise an AssertionError. A string or dict cannot refer
               to a repeated name with patsy.
        func : str, optional
            The name of the function that the user called, used in the
            messages about labelled inputs. The default is
            "FormulaManager.get_linear_constraints".
        names : tuple of str or str, optional
            The names of the constraint matrix and of the constraint values
            in `func`, used in the messages about labelled inputs. A str is
            the name of the argument that holds the constraints.

        Returns
        -------
        LinearConstraintValues
            The constraint matrix, constraint values, and variable names. The
            matrix is a float array with one row per constraint, and the
            values are a float array with one row and one column per
            constraint.

            .. versionchanged:: 0.16.0

               With formulaic, the matrix and the values are always float
               arrays, as with patsy. They were integer arrays when the
               input was integer.
        """
        if isinstance(constraints, list) and len(constraints) == 0:
            raise ValueError("Constraints must be non-empty")
        if func is None:
            func = "FormulaManager.get_linear_constraints"
        constraints = _match_constraint_labels(
            constraints, variable_names, func, names
        )
        if self._using_patsy:
            from patsy.design_info import DesignInfo

            # DesignInfo requires unique names and models can repeat them
            variable_names = list(variable_names)
            counts = Counter(variable_names)
            unique = [
                name if counts[name] == 1 else f"_repeated_{i}"
                for i, name in enumerate(variable_names)
            ]
            lc = DesignInfo(unique).linear_constraint(constraints)
            return LinearConstraintValues(
                constraint_matrix=lc.coefs,
                constraint_values=lc.constants,
                variable_names=variable_names,
            )
        else:  # self._engine == "formulaic"
            # Handle list of constraints, which is not supported by formulaic
            if isinstance(constraints, list):
                if isinstance(constraints[0], str):
                    if not all(isinstance(c, str) for c in constraints):
                        raise ValueError(
                            "All constraints must be strings when passed as a list."
                        )
                    _constraints = ", ".join(str(v) for v in constraints)
                else:
                    _constraints = np.array(constraints)
            else:
                _constraints = constraints
            if isinstance(_constraints, str):
                _constraints = _formulaic_signs(_formulaic_numbers(_constraints))
            if isinstance(_constraints, tuple):
                _constraints = (
                    _constraints[0],
                    np.atleast_1d(np.squeeze(_constraints[1])),
                )
            lc_f = formulaic.utils.constraints.LinearConstraints.from_spec(
                _constraints, variable_names=list(variable_names)
            )
            values = np.asarray(lc_f.constraint_values, dtype=float)
            return LinearConstraintValues(
                constraint_matrix=np.asarray(lc_f.constraint_matrix, dtype=float),
                constraint_values=np.atleast_2d(values).T,
                variable_names=lc_f.variable_names,
            )

    def get_empty_eval_env(self):
        """
        Get an empty evaluation environment.

        Returns
        -------
        dict
            An empty dict, which ``get_matrices`` uses as an evaluation
            environment that holds no variables.

            .. versionchanged:: 0.16.0

               Also a dict with patsy. It was a patsy ``EvalEnvironment``,
               which is deprecated as an evaluation environment, so using it
               raised a FutureWarning.
        """
        return {}

    def remove_intercept(self, terms):
        """
        Remove the intercept from a list of terms.

        Parameters
        ----------
        terms : list of Term
            Terms of the formula engine in use, which might include the
            intercept. The list is changed in place.

        Returns
        -------
        list of Term
            The same list, without the intercept.
        """
        intercept = self.intercept_term
        if intercept in terms:
            terms.remove(intercept)
        return terms

    def has_intercept(self, spec):
        """
        Check if the model specification has an intercept term.

        Parameters
        ----------
        spec : ModelSpec or DesignInfo
            The model specification to check for an intercept term.

        Returns
        -------
        bool
            True if the model specification has an intercept term, False otherwise.
        """

        return self.intercept_term in spec.terms

    def intercept_idx(self, spec):
        """
        Returns boolean array index indicating which term is the intercept.

        Parameters
        ----------
        spec : ModelSpec or DesignInfo
            The model specification whose terms are searched for the intercept.

        Returns
        -------
        ndarray
            Boolean array with one element per term of the specification, in
            the order of its terms, that is True for the intercept. A term
            can have several columns, so this indexes terms, not columns.
        """
        from numpy import array

        intercept = self.intercept_term
        return array([intercept == i for i in spec.terms])

    def get_na_action(self, action: str = "drop", types: Sequence[Any] = _NoDefault):
        """
        Get the NA action for the formula engine.

        Parameters
        ----------
        action : str, optional
            The action to take on missing values: "drop" or "raise", and with
            formulaic also "ignore".
        types : sequence of str, optional
            The types of missing values to consider, e.g., "None" or "NaN"
            (the default is both). Only used when using patsy.

        Returns
        -------
        NAAction or str
            The formula-engine-specific NA action.

        Notes
        -----
        types is ignored when using formulaic.
        """
        types = ["None", "NaN"] if types is _NoDefault else types
        if self._using_patsy:
            return NAAction(on_NA=action, NA_types=types)
        else:
            return action

    def get_spec(self, formula):
        """
        Get the model specification from a formula.

        Parameters
        ----------
        formula : str
            The formula to parse.

        Returns
        -------
        ModelDesc or Formula
            The engine-specific model specification.
        """
        if self._using_patsy:
            return patsy.ModelDesc.from_formula(formula)
        else:
            return formulaic.Formula(formula)

    def _ensure_spec(self, spec_or_frame):
        if isinstance(spec_or_frame, self.model_spec_type):
            return spec_or_frame
        spec = self.get_model_spec(spec_or_frame, optional=True)
        if not isinstance(spec, self.model_spec_type):
            name = self.model_spec_type.__name__
            raise TypeError(
                f"spec_or_frame must be a {name} or a DataFrame with a {name} "
                f"attached, got a {type(spec_or_frame).__name__}."
            )
        return spec

    def get_term_names(self, spec_or_frame):
        """
        Get the term names from a model specification or DataFrame.

        Parameters
        ----------
        spec_or_frame : DataFrame, ModelSpec, or DesignInfo
            The DataFrame with a model specification attached, or the model
            specification itself.

        Returns
        -------
        list of str
            The list of term names.
        """
        spec = self._ensure_spec(spec_or_frame)
        if self._using_patsy:
            return list(spec.term_names)
        else:
            return [str(term) for term in spec.terms]

    def get_column_names(self, spec_or_frame):
        """
        Returns a list of column names from a model specification or DataFrame.

        Parameters
        ----------
        spec_or_frame : DataFrame, ModelSpec, or DesignInfo
            The DataFrame with a model specification attached, or the model
            specification itself.

        Returns
        -------
        list of str
            The column names.
        """
        spec = self._ensure_spec(spec_or_frame)
        return list(spec.column_names)

    def get_term_name_slices(self, spec_or_frame):
        """
        Get a dictionary containing the term names and their location in the formula.

        Parameters
        ----------
        spec_or_frame : DataFrame, ModelSpec, or DesignInfo
            The DataFrame with a model specification attached or the model
            specification.

        Returns
        -------
        dict of str to slice
            A dictionary mapping term names to location in the materialized formula.
        """
        spec = self._ensure_spec(spec_or_frame)
        if self._using_patsy:
            return dict(spec.term_name_slices)
        else:
            return {
                self.get_term_name(term): loc for term, loc in spec.term_slices.items()
            }

    def get_model_spec(self, frame, optional=False):
        """
        Get the model specification attached to a design matrix.

        Parameters
        ----------
        frame : DataFrame or ndarray
            The design matrix to get the model specification from: a
            DataFrame, or a NumPy design matrix (a patsy ``DesignMatrix`` or a
            formulaic ``ModelMatrix``).
        optional : bool, optional
            Whether to return None if the frame does not have a model specification.

        Returns
        -------
        ModelSpec, DesignInfo, or None
            The engine-specific model specification, or None if optional is
            True and frame has no attached model specification.
        """
        if self._using_patsy:
            if optional and not hasattr(frame, "design_info"):
                return None
            return frame.design_info
        else:
            if optional and not hasattr(frame, "model_spec"):
                return None
            return frame.model_spec

    def get_slice(self, model_spec, term):
        """
        Get the slice of columns associated with a model term.

        Parameters
        ----------
        model_spec : ModelSpec or DesignInfo
            The model specification.
        term : Term or str
            The model term, or its name.

        Returns
        -------
        slice
            The slice indicating the variables connected to a specific model term.
        """
        if self._using_patsy:
            return model_spec.slice(term)
        else:
            if isinstance(term, str) and term == "Intercept":
                term = "1"
            return model_spec.get_slice(term)

    def get_term_name(self, term):
        """
        Gets the string name of a term.

        Parameters
        ----------
        term : Term
            The term to get the name for.

        Returns
        -------
        str
            The term's name.
        """
        if self._using_patsy:
            return term.name()
        name = str(term)
        # formulaic names the term of the intercept 1, but its column Intercept
        return "Intercept" if name == "1" else name

    def get_description(self, spec_or_frame):
        """
        Gets a string representation of the model specification.

        Parameters
        ----------
        spec_or_frame : DataFrame, ModelSpec, or DesignInfo
            The DataFrame with a model specification attached, or the model
            specification itself.

        Returns
        -------
        str
            The human-readable description of the model specification.
        """
        spec = self._ensure_spec(spec_or_frame)
        if self._using_patsy:
            return spec.describe()
        else:
            return str(spec.formula)

    def get_factors(self, spec_or_frame):
        """
        Get the factors of a model specification or DataFrame.

        Parameters
        ----------
        spec_or_frame : DataFrame, ModelSpec, or DesignInfo
            The DataFrame with a model specification attached, or the model
            specification itself.

        Returns
        -------
        list
            The factors, which can be passed to ``get_term_name`` and
            ``get_factor_categories``.
        """
        spec = self._ensure_spec(spec_or_frame)
        if self._using_patsy:
            return list(spec.factor_infos)
        else:
            return list(spec.encoder_state)

    def get_factor_categories(self, factor, model_spec):
        """
        Get the list of categories for a factor.

        Parameters
        ----------
        factor : EvalFactor or Factor
            The factor to get the categories for.
        model_spec : ModelSpec or DesignInfo
            The model specification.

        Returns
        -------
        tuple
            The categories for the factor.
        """
        if self._using_patsy:
            return model_spec.factor_infos[factor].categories
        else:
            return tuple(model_spec.encoder_state[factor][1]["categories"])

    def is_categorical(self, spec_or_frame):
        """
        Check whether all factors in a model specification are categorical.

        Parameters
        ----------
        spec_or_frame : DataFrame, ModelSpec, or DesignInfo
            The DataFrame with a model specification attached, or the model
            specification itself.

        Returns
        -------
        bool
            True if the specification has at least one factor and every factor
            is categorical.
        """
        spec = self._ensure_spec(spec_or_frame)
        if self._using_patsy:
            kinds = [info.type for info in spec.factor_infos.values()]
        else:
            kinds = [kind.value for kind, _ in spec.encoder_state.values()]
        return bool(kinds) and all(kind == "categorical" for kind in kinds)

    def get_contrast_matrix(self, term, factor, model_spec):
        """
        Get the contrast matrix for a term and factor.

        Parameters
        ----------
        term : Term
            Either a formulaic Term or a patsy Term.
        factor : EvalFactor or Factor
            Either a formulaic Factor or a patsy EvalFactor.
        model_spec : ModelSpec or DesignInfo
            Either a formulaic ModelSpec or a patsy DesignInfo.

        Returns
        -------
        ndarray
            The contrast matrix to use for hypothesis testing.
        """
        if self._using_patsy:
            return model_spec.term_codings[term][0].contrast_matrices[factor].matrix
        else:
            cat = self.get_factor_categories(factor, model_spec)
            reduced_rank = True
            for ts in model_spec.structure:
                if ts.term == term:
                    reduced_rank = len(ts.columns) != len(cat)
                    break

            return np.asarray(
                model_spec.factor_contrasts[factor].get_coding_matrix(
                    reduced_rank=reduced_rank
                )
            )
