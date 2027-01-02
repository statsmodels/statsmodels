"""
Base tools for handling various kinds of data structures, attaching metadata to
results, and doing data cleaning
"""

from __future__ import annotations

from statsmodels.compat.python import lmap

import sys
import warnings

import numpy as np
from pandas import DataFrame, MultiIndex, Series, isnull
from pandas.api.types import is_integer_dtype

from statsmodels.tools._decorators import cache_readonly, cache_writable
from statsmodels.tools._lstsq import numerical_rank
from statsmodels.tools._validation import (
    is_default_index,
    match_by_labels,
    string_like,
)
from statsmodels.tools._validation.validation import _to_float
import statsmodels.tools.data as data_util
from statsmodels.tools.sm_exceptions import (
    MissingDataError,
    ValueWarning,
    _stacklevel_outside_statsmodels,
)

# The start of the error for endog and exog with different labels, which was
# the whole message before they were matched by label
_NOT_ALIGNED = "The indices for endog and exog are not aligned"


def _asarray_2d_null_rows(x):
    """
    Makes sure input is an array and is 2d. Makes sure output is 2d. True
    indicates a null in the rows of 2d x.
    """
    # Have to have the asarrays because isnull does not account for array_like
    # input
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    return np.any(isnull(x), axis=1)[:, None]


def _warn_shifted_index(endog_index, exog_index):
    """
    Warn if a default index is paired by position with a shifted one

    A shifted index is k, k + 1, ..., k + n - 1 with 0 < k < n, whose
    labels are in the default index at other positions, as after
    ``y.diff().dropna()``. Other integer labels, such as those of a random or
    filtered subset of the rows, do not warn.
    """
    nobs = len(endog_index)
    if len(exog_index) != nobs or nobs < 2:
        return  # the sizes are checked later
    pairs = (("exog", endog_index, exog_index), ("endog", exog_index, endog_index))
    for name, default, other in pairs:
        if not (
            is_default_index(default)
            and is_integer_dtype(other.dtype)
            and not other.hasnans
        ):
            continue
        values = other.to_numpy(dtype=np.int64)
        start = values[0]
        if 0 < start < nobs and np.all(np.diff(values) == 1):
            warnings.warn(
                "endog and exog are paired by position, not by label: the index "
                f"of {name} is {start}, ..., {values[-1]} and the other one is "
                f"the default index 0, ..., {nobs - 1}. If the rows are shifted "
                "against each other, for example after diff or shift of only "
                "one of them, align them before creating the model. If pairing "
                "by position is intended, pass arrays (for example with "
                ".to_numpy()).",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )


def _match_endog_exog(endog, exog):
    """
    Match the rows of pandas endog and exog by their index

    The rows are paired by the rule of ``match_by_labels``, always: exog with
    the labels of endog in another order is reordered to endog, and other
    labels raise a ValueError. A default index is paired by position and
    gets the labels of the other, so that endog and exog have the same index,
    with a ValueWarning if the other index is a shifted one.
    Inputs that are not pandas objects are returned unchanged.
    """
    pandas_types = (Series, DataFrame)
    if not (isinstance(endog, pandas_types) and isinstance(exog, pandas_types)):
        return endog, exog
    if endog.index.equals(exog.index):
        return endog, exog
    _warn_shifted_index(endog.index, exog.index)
    # endog is the reference, so that the rows of the results follow endog
    match = match_by_labels(
        exog,
        names=["exog"],
        func=_NOT_ALIGNED,
        reference=endog.index,
        reference_name="endog.index",
        always=True,
    )
    exog = match.arrays[0]
    labels = match.labels
    # the sizes are checked later
    if len(endog) == len(labels) and not endog.index.equals(labels):
        endog = endog.set_axis(labels, axis=0)
    # also when the labels are equal: reordered rows have the labels of endog
    # without its freq, which a time series model reads from exog
    if len(exog) == len(labels) and exog.index is not labels:
        exog = exog.set_axis(labels, axis=0)
    return endog, exog


def _nan_rows(*arrs):
    """
    Returns a boolean array which is True where any of the rows in any
    of the _2d_ arrays in arrs are NaNs. Inputs can be any mixture of Series,
    DataFrames or array_like.
    """
    if len(arrs) == 1:
        arrs += ([[False]],)

    nan_rows = _asarray_2d_null_rows(arrs[0])
    for arr in arrs[1:]:
        nan_rows = nan_rows | _asarray_2d_null_rows(arr)
    # atleast_1d so that a single row still gives a mask, not a scalar
    return np.atleast_1d(nan_rows.squeeze())


class ModelData:
    """
    Class responsible for handling input data and extracting metadata into the
    appropriate form
    """

    _param_names = None
    _cov_names = None
    # labels of the categories of endog in multinomial models
    category_names = None

    def __init__(self, endog, exog=None, missing="none", hasconst=None, **kwargs):
        if data_util._is_recarray(endog) or data_util._is_recarray(exog):
            from statsmodels.tools.sm_exceptions import recarray_exception

            raise NotImplementedError(recarray_exception)
        endog, exog = _match_endog_exog(endog, exog)
        if "model_spec" in kwargs:
            self.model_spec = kwargs.pop("model_spec")
        if "formula" in kwargs:
            self.formula = kwargs.pop("formula")
        if missing != "none":
            arrays, nan_idx = self.handle_missing(endog, exog, missing, **kwargs)
            self.missing_row_idx = nan_idx
            self.__dict__.update(arrays)  # attach all the data arrays
            self.orig_endog = self.endog
            self.orig_exog = self.exog
            self.endog, self.exog = self._convert_endog_exog(self.endog, self.exog)
        else:
            self.__dict__.update(kwargs)  # attach the extra arrays anyway
            self.orig_endog = endog
            self.orig_exog = exog
            self.endog, self.exog = self._convert_endog_exog(endog, exog)

        self.const_idx = None
        self.k_constant = 0
        # used by LikelihoodModel.fit_collinear to create the model again
        self._hasconst = hasconst
        self._handle_constant(hasconst)
        self._check_integrity()
        self._cache = {}

    def __getstate__(self):
        from copy import copy

        d = copy(self.__dict__)
        if "model_spec" in d:
            del d["model_spec"]
            d["restore_model_spec"] = True
        return d

    def __setstate__(self, d):
        # Pickles written by statsmodels 0.14 mark the design to build again
        # with restore_design_info
        if d.pop("restore_design_info", False):
            d["restore_model_spec"] = True
        if "restore_model_spec" in d:
            # NOTE: there may be a more performant way to do this

            from statsmodels.formula._manager import FormulaManager

            mgr = FormulaManager()
            exc = []
            try:
                data = d["frame"]
            except KeyError:
                data = d["orig_endog"].join(d["orig_exog"])

            for depth in [2, 3, 1, 0, 4]:  # sequence is a guess where to likely find it
                try:
                    sys._getframe(depth)
                except ValueError:
                    # The call stack is shorter than depth, for example when
                    # the pickle is loaded at the top level of a script
                    continue
                try:
                    _, design = mgr.get_matrices(
                        d["formula"], data, eval_env=depth, pandas=True
                    )
                    break
                except (NameError, mgr.factor_evaluation_error) as e:
                    exc.append(e)  # why do I need a reference from outside except block
            else:
                raise exc[-1]

            # A design with other columns, from another formula engine or other
            # functions in the frame, would make predict silently wrong
            spec = mgr.spec
            columns = getattr(d.get("orig_exog"), "columns", None)
            design_columns = list(design.columns)
            if columns is not None and design_columns != list(columns):
                # from_formula removes the drop_cols terms, for example the
                # intercept of PHReg and OrderedModel; remove them again
                kept = set(columns)
                spec_cols = list(mgr.get_term_names(spec))
                for col in design_columns:
                    if col in kept:
                        continue
                    if mgr.engine == "formulaic" and col == "Intercept":
                        col = "1"
                    if col in spec_cols:
                        spec_cols.remove(col)
                spec = spec.subset(spec_cols)
                design_columns = list(mgr.get_column_names(spec))
            if columns is not None and design_columns != list(columns):
                raise ValueError(
                    f"The formula {d['formula']!r} gives the columns "
                    f"{list(design.columns)} when the pickle is loaded, but the "
                    f"model was estimated with {list(columns)}. The formula "
                    "engine, or a function that the formula uses, differs from "
                    "the one that estimated the model."
                )
            self.model_spec = spec
            del d["restore_model_spec"]
        self.__dict__.update(d)

    def _handle_constant(self, hasconst):
        if hasconst is False or self.exog is None:
            self.k_constant = 0
            self.const_idx = None
        else:
            # detect where the constant is
            check_implicit = False
            exog_max = np.max(self.exog, axis=0)
            exog_min = np.min(self.exog, axis=0)
            # nan propagates in the max and min, -inf is only found by the min
            if not (np.isfinite(exog_max).all() and np.isfinite(exog_min).all()):
                raise MissingDataError("exog contains inf or nans")
            const_idx = np.where(exog_max == exog_min)[0].squeeze()
            self.k_constant = const_idx.size

            if self.k_constant == 1:
                if self.exog[:, const_idx].mean() != 0:
                    self.const_idx = int(const_idx)
                else:
                    # we only have a zero column and no other constant
                    check_implicit = True
            elif self.k_constant > 1:
                # we have more than one constant column
                # look for ones
                values = []  # keep values if we need != 0
                for idx in const_idx:
                    value = self.exog[:, idx].mean()
                    if value == 1:
                        self.k_constant = 1
                        self.const_idx = int(idx)
                        break
                    values.append(value)
                else:
                    # we did not break, no column of ones
                    pos = np.array(values) != 0
                    if pos.any():
                        # take the first nonzero column
                        self.k_constant = 1
                        self.const_idx = int(const_idx[pos.argmax()])
                    else:
                        # only zero columns
                        check_implicit = True
            elif self.k_constant == 0:
                check_implicit = True
            else:
                # should not be here
                pass

            if check_implicit and not hasconst and self.exog.shape[1] == 0:
                # An exog without columns cannot span a constant. matrix_rank
                # raises on it for older NumPy, so skip the rank check.
                self.k_constant = 0
                self.const_idx = None
            elif check_implicit and not hasconst:
                # look for implicit constant
                # Compute rank of augmented matrix. The columns are scaled, so
                # that the column of ones is not lost next to large values
                augmented_exog = np.column_stack(
                    (np.ones(self.exog.shape[0]), self.exog)
                )
                norm = np.linalg.norm(augmented_exog, axis=0)
                augmented_exog /= np.where(norm > 0, norm, 1.0)
                # R of the QR has the singular values of the augmented matrix,
                # and without the first column those of exog
                r = np.linalg.qr(augmented_exog, mode="r")
                rank_augm = numerical_rank(
                    np.linalg.svd(r, compute_uv=False), augmented_exog.shape
                )
                rank_orig = numerical_rank(
                    np.linalg.svd(r[:, 1:], compute_uv=False), self.exog.shape
                )
                self.k_constant = int(rank_orig == rank_augm)
                self.const_idx = None
            elif hasconst:
                # Ensure k_constant is 1 any time hasconst is True
                # even if one is not found
                self.k_constant = 1

    @classmethod
    def _drop_nans(cls, x, nan_mask):
        return x[nan_mask]

    @classmethod
    def _drop_nans_2d(cls, x, nan_mask):
        return x[nan_mask][:, nan_mask]

    @classmethod
    def handle_missing(cls, endog, exog, missing, **kwargs):
        """
        Handle missing data in endog, exog and any extra arrays

        This returns a dictionary with keys endog, exog and the keys of
        kwargs. It preserves Nones.

        Parameters
        ----------
        endog : array_like
            The dependent variable data.
        exog : array_like or None
            The independent variable data.
        missing : str
            How to handle missing data, either "raise" or "drop".
        **kwargs
            Extra arrays to be checked for missing data alongside endog
            and exog. A square 2-d array is an nobs x nobs matrix, such as
            the `sigma` of GLS, whose rows and columns are dropped. The other
            arrays have one row for each observation, whose rows are dropped.

        Returns
        -------
        combined : dict
            Dictionary with keys endog, exog and the keys of kwargs, with
            missing rows dropped if `missing` is "drop".
        missing_idx : list of str
            The row indices that contained missing values and were
            dropped, or an empty list if there was no missing data.

        Notes
        -----
        .. versionchanged:: 0.16.0

           Only the rows of a 2-d array that is not square are dropped. Before,
           every 2-d array was treated as an nobs x nobs matrix, so that an
           array with two or more columns, such as the `exog_precision` of
           ``BetaModel``, raised an exception if there were missing values.
        """
        none_array_names = []

        # patsy's already dropped NaNs in y/X
        missing_idx = kwargs.pop("missing_idx", None)

        if missing_idx is not None:
            # y, X already handled by patsy. add back in later.
            combined = ()
            combined_names = []
            if exog is None:
                none_array_names += ["exog"]
        elif exog is not None:
            combined = (endog, exog)
            combined_names = ["endog", "exog"]
        else:
            combined = (endog,)
            combined_names = ["endog"]
            none_array_names += ["exog"]

        # deal with other arrays
        combined_2d = ()
        combined_2d_names = []
        if kwargs:
            for key, value_array in kwargs.items():
                if value_array is None or np.ndim(value_array) == 0:
                    none_array_names += [key]
                    continue
                # grab 1d arrays
                if value_array.ndim == 1:
                    combined += (np.asarray(value_array),)
                    combined_names += [key]
                elif value_array.squeeze().ndim == 1:
                    combined += (np.asarray(value_array),)
                    combined_names += [key]
                # 2d arrays with one row for each observation, such as
                # additional regressors, of which only rows are dropped
                elif value_array.ndim == 2 and (
                    value_array.shape[0] != value_array.shape[1]
                ):
                    combined += (np.asarray(value_array),)
                    combined_names += [key]

                # square 2d arrays are _assumed_ to be nobs x nobs matrices,
                # such as sigma of GLS, of which rows and columns are dropped
                elif value_array.ndim == 2:
                    combined_2d += (np.asarray(value_array),)
                    combined_2d_names += [key]
                else:
                    raise ValueError(
                        "Arrays with more than 2 dimensions are not yet handled"
                    )

        if missing_idx is not None:
            nan_mask = missing_idx
            # the rows that the formula kept, which endog and exog have
            formula_rows = ~missing_idx
            updated_row_mask = None
            if combined:  # there were extra arrays not handled by patsy
                combined_nans = _nan_rows(*combined)
                if combined_nans.shape[0] != nan_mask.shape[0]:
                    raise ValueError(
                        "Shape mismatch between endog/exog "
                        "and extra arrays given to model."
                    )
                # for going back and updated endog/exog
                updated_row_mask = combined_nans[formula_rows]
                nan_mask |= combined_nans  # for updating extra arrays only
            if combined_2d:
                combined_2d_nans = _nan_rows(*combined_2d)
                if combined_2d_nans.shape[0] != nan_mask.shape[0]:
                    raise ValueError(
                        "Shape mismatch between endog/exog "
                        "and extra 2d arrays given to model."
                    )
                if updated_row_mask is not None:
                    updated_row_mask |= combined_2d_nans[formula_rows]
                else:
                    updated_row_mask = combined_2d_nans[formula_rows]
                nan_mask |= combined_2d_nans

        else:
            nan_mask = _nan_rows(*combined)
            if combined_2d:
                nan_mask = nan_mask | _nan_rows(*combined_2d)

        if not np.any(nan_mask):  # no missing do not do anything
            combined = dict(zip(combined_names, combined, strict=True))
            if combined_2d:
                combined.update(dict(zip(combined_2d_names, combined_2d, strict=True)))
            if none_array_names:
                combined.update({k: kwargs.get(k, None) for k in none_array_names})

            if missing_idx is not None:
                combined.update({"endog": endog})
                if exog is not None:
                    combined.update({"exog": exog})

            return combined, []

        elif missing == "raise":
            raise MissingDataError("NaNs were encountered in the data")

        elif missing == "drop":
            if np.all(nan_mask):
                raise MissingDataError(
                    "All observations were dropped because of missing values"
                )
            nan_mask = ~nan_mask

            def drop_nans(x):
                return cls._drop_nans(x, nan_mask)

            def drop_nans_2d(x):
                return cls._drop_nans_2d(x, nan_mask)

            combined = dict(zip(combined_names, lmap(drop_nans, combined), strict=True))

            if missing_idx is not None:
                if updated_row_mask is not None:
                    updated_row_mask = ~updated_row_mask
                    # update endog/exog with this new information
                    endog = cls._drop_nans(endog, updated_row_mask)
                    if exog is not None:
                        exog = cls._drop_nans(exog, updated_row_mask)

                combined.update({"endog": endog})
                if exog is not None:
                    combined.update({"exog": exog})

            if combined_2d:
                combined.update(
                    dict(zip(combined_2d_names, lmap(drop_nans_2d, combined_2d), strict=True))
                )
            if none_array_names:
                combined.update({k: kwargs.get(k, None) for k in none_array_names})

            return combined, np.where(~nan_mask)[0].tolist()
        else:
            raise ValueError(f"missing option {missing} not understood")

    def _convert_endog_exog(self, endog, exog):

        # for consistent outputs if endog is (n,1)
        # We call __array__() to convert to an array if the object is array-like
        # but not yet an array. For actual ndarrays, this does nothing.
        # nullable dtypes convert before __array__(), which raises on pd.NA
        endog = _to_float(endog)
        yarr = _to_float(self._get_yarr(endog.__array__()))
        xarr = None
        if exog is not None:
            exog = _to_float(exog)
            xarr = _to_float(self._get_xarr(exog.__array__()))
            if xarr.ndim == 1:
                xarr = xarr[:, None]
            if xarr.ndim != 2:
                raise ValueError("exog is not 1d or 2d")

        return yarr, xarr

    @cache_writable()
    def ynames(self):
        endog = self.orig_endog
        ynames = self._get_names(endog)
        if not ynames:
            ynames = _make_endog_names(self.endog)

        if len(ynames) == 1:
            return ynames[0]
        else:
            return list(ynames)

    @cache_writable()
    def xnames(self) -> list[str] | None:
        exog = self.orig_exog
        if exog is not None:
            xnames = self._get_names(exog)
            if not xnames:
                xnames = _make_exog_names(self.exog)
            return list(xnames)
        return None

    @property
    def param_names(self):
        # for handling names of 'extra' parameters in summary, etc.
        return self._param_names or self.xnames

    @param_names.setter
    def param_names(self, values):
        self._param_names = values

    @property
    def cov_names(self):
        """
        Labels for covariance matrices

        In multidimensional models, each dimension of a covariance matrix
        differs from the number of param_names.

        If not set, returns param_names
        """
        # for handling names of covariance names in multidimensional models
        if self._cov_names is not None:
            return self._cov_names
        return self.param_names

    @cov_names.setter
    def cov_names(self, value):
        # for handling names of covariance names in multidimensional models
        self._cov_names = value

    @cache_readonly
    def row_labels(self):
        exog = self.orig_exog
        if exog is not None:
            row_labels = self._get_row_labels(exog)
        else:
            endog = self.orig_endog
            row_labels = self._get_row_labels(endog)
        return row_labels

    def _get_row_labels(self, arr):
        return None

    def _get_names(self, arr):
        if isinstance(arr, DataFrame):
            if isinstance(arr.columns, MultiIndex):
                # Flatten MultiIndexes into "simple" column names
                return ["_".join(level for level in c if level) for c in arr.columns]
            else:
                return list(arr.columns)
        elif isinstance(arr, Series):
            if arr.name:
                return [arr.name]
            else:
                return None
        else:
            try:
                return arr.dtype.names
            except AttributeError:
                pass

        return None

    def _get_yarr(self, endog):
        if data_util._is_structured_ndarray(endog):
            endog = data_util.struct_to_ndarray(endog)
        endog = np.asarray(endog)
        if len(endog) == 1:  # never squeeze to a scalar
            if endog.ndim == 1:
                return endog
            elif endog.ndim > 1:
                return np.asarray([endog.squeeze()])

        return endog.squeeze()

    def _get_xarr(self, exog):
        if data_util._is_structured_ndarray(exog):
            exog = data_util.struct_to_ndarray(exog)
        return np.asarray(exog)

    def _check_integrity(self):
        if self.exog is not None:
            if len(self.exog) != len(self.endog):
                raise ValueError("endog and exog matrices are different sizes")

    def wrap_output(self, obj, how="columns", names=None):
        if how == "columns":
            return self.attach_columns(obj)
        elif how == "rows":
            return self.attach_rows(obj)
        elif how == "rows_params":
            return self.attach_rows_params(obj)
        elif how == "cov":
            return self.attach_cov(obj)
        elif how == "dates":
            return self.attach_dates(obj)
        elif how == "columns_eq":
            return self.attach_columns_eq(obj)
        elif how == "cov_eq":
            return self.attach_cov_eq(obj)
        elif how == "generic_columns":
            return self.attach_generic_columns(obj, names)
        elif how == "generic_columns_2d":
            return self.attach_generic_columns_2d(obj, names)
        elif how == "ynames":
            return self.attach_ynames(obj)
        elif how == "multivariate_confint":
            return self.attach_mv_confint(obj)
        elif how == "categories":
            return self.attach_categories(obj)
        else:
            return obj

    def attach_columns(self, result):
        return result

    def attach_columns_eq(self, result):
        return result

    def attach_cov(self, result):
        return result

    def attach_cov_eq(self, result):
        return result

    def attach_rows(self, result):
        return result

    def attach_rows_params(self, result):
        return result

    def attach_in_sample(self, result):
        return result

    def attach_dates(self, result):
        return result

    def attach_mv_confint(self, result):
        return result

    def attach_categories(self, result):
        return result

    def attach_generic_columns(self, result, *args, **kwargs):
        return result

    def attach_generic_columns_2d(self, result, *args, **kwargs):
        return result

    def attach_ynames(self, result):
        return result


class PatsyData(ModelData):
    def _get_names(self, arr):
        return arr.design_info.column_names


class FormulaicData(ModelData):
    def _get_names(self, arr):
        return arr.model_spec.column_names


class PandasData(ModelData):
    """
    Data handling class which knows how to reattach pandas metadata to model
    results
    """

    def _convert_endog_exog(self, endog, exog=None):
        # A DataFrame with nullable columns is an object array, and one with NA
        # cannot be converted to float: convert the columns, NA becomes NaN
        endog = np.asarray(_to_float(endog))
        if exog is not None:
            exog = _to_float(exog)
            if isinstance(exog, DataFrame):
                # np.asarray reads the dtypes of a DataFrame, which is slow
                values = exog.to_numpy()
                # other dtypes, such as dates with a time zone, convert
                # differently
                if values.dtype.kind == "f":
                    exog = values
            exog = np.asarray(exog, dtype=float)
        if endog.dtype == object:
            raise ValueError(
                "Pandas data cast to numpy dtype of object. "
                "Check input data with np.asarray(data)."
            )
        return super()._convert_endog_exog(endog, exog)

    @classmethod
    def _drop_nans(cls, x, nan_mask):
        if isinstance(x, (Series, DataFrame)):
            return x.loc[nan_mask]
        else:  # extra arguments could be plain ndarrays
            return super()._drop_nans(x, nan_mask)

    @classmethod
    def _drop_nans_2d(cls, x, nan_mask):
        if isinstance(x, (Series, DataFrame)):
            return x.loc[nan_mask].loc[:, nan_mask]
        else:  # extra arguments could be plain ndarrays
            return super()._drop_nans_2d(x, nan_mask)

    def _check_integrity(self):
        endog, exog = self.orig_endog, self.orig_exog
        # exog can be None and we could be upcasting one or the other
        if (
            exog is not None
            and (hasattr(endog, "index") and hasattr(exog, "index"))
            and not self.orig_endog.index.equals(self.orig_exog.index)
        ):
            raise ValueError(_NOT_ALIGNED)
        super()._check_integrity()

    def _get_row_labels(self, arr):
        try:
            return arr.index
        except AttributeError:
            # if we've gotten here it's because endog is pandas and
            # exog is not, so just return the row labels from endog
            return self.orig_endog.index

    def attach_generic_columns(self, result, names):
        # get the attribute to use
        column_names = getattr(self, names, None)
        return Series(result, index=column_names)

    def attach_generic_columns_2d(self, result, rownames, colnames=None):
        colnames = colnames or rownames
        rownames = getattr(self, rownames, None)
        colnames = getattr(self, colnames, None)
        return DataFrame(result, index=rownames, columns=colnames)

    def attach_columns(self, result):
        # this can either be a 1d array or a scalar
        # do not squeeze because it might be a 2d row array
        # if it needs a squeeze, the bug is elsewhere
        if result.ndim <= 1:
            return Series(result, index=self.param_names)
        else:  # for e.g., confidence intervals
            return DataFrame(result, index=self.param_names)

    def attach_columns_eq(self, result):
        return DataFrame(result, index=self.xnames, columns=self.ynames)

    def attach_cov(self, result):
        names = self.cov_names
        # cov_params(r_matrix=..., other=... or column=...) returns the
        # covariance of linear combinations or of a subset of the parameters,
        # which the parameter names do not label
        if result is None or (
            names is not None and np.shape(result) != (len(names), len(names))
        ):
            return result
        return DataFrame(result, index=names, columns=names)

    def attach_cov_eq(self, result):
        return DataFrame(result, index=self.ynames, columns=self.ynames)

    def attach_rows(self, result):
        # assumes if len(row_labels) > len(result) it's bc it was truncated
        # at the front, for AR lags, for example
        squeezed = result.squeeze()
        k_endog = np.array(self.ynames, ndmin=1).shape[0]
        if k_endog > 1 and squeezed.shape == (k_endog,):
            squeezed = squeezed[None, :]
        # May be zero-dim, for example in the case of forecast one step in tsa
        if squeezed.ndim < 2:
            # a Series of a 0-d array has dtype object
            name = getattr(squeezed, "name", None)
            out = Series(np.atleast_1d(squeezed), name=name)
        else:
            out = DataFrame(result)
            out.columns = self.ynames
        out.index = self.row_labels[-len(result) :]
        return out

    def attach_rows_params(self, result):
        # one row for each observation and one column for each parameter
        index = self.row_labels[-len(result) :]
        return DataFrame(result, index=index, columns=self.param_names)

    def attach_in_sample(self, result):
        # predictions for the data of the model, labelled as those for a
        # pandas exog. Other results, for example the Bunch of PHReg, are
        # returned unchanged.
        index = self.row_labels
        if (
            index is None
            or not isinstance(result, np.ndarray)
            or result.ndim not in (1, 2)
            or len(index) != len(result)
        ):
            return result
        klass = Series if result.ndim == 1 else DataFrame
        return klass(result, index=index)

    def attach_dates(self, result):
        squeezed = result.squeeze()
        k_endog = np.array(self.ynames, ndmin=1).shape[0]
        if k_endog > 1 and squeezed.shape == (k_endog,):
            squeezed = np.asarray(squeezed)[None, :]
        # May be zero-dim, for example in the case of forecast one step in tsa
        if squeezed.ndim < 2:
            return Series(squeezed, index=self.predict_dates)
        else:
            return DataFrame(
                np.asarray(result), index=self.predict_dates, columns=self.ynames
            )

    def attach_mv_confint(self, result):
        return DataFrame(
            result.reshape((-1, 2)), index=self.cov_names, columns=["lower", "upper"]
        )

    def attach_categories(self, result):
        # results without a column for the reference category, the first one,
        # have the labels of the others
        columns = self.category_names
        if columns is not None:
            columns = columns[-result.shape[1] :]
        return DataFrame(result, index=self.row_labels[-len(result) :], columns=columns)

    def attach_ynames(self, result):
        squeezed = result.squeeze()
        # May be zero-dim, for example in the case of forecast one step in tsa
        if squeezed.ndim < 2:
            return Series(squeezed, name=self.ynames)
        else:
            return DataFrame(result, columns=self.ynames)


def _make_endog_names(endog):
    if endog.ndim == 1 or endog.shape[1] == 1:
        ynames = ["y"]
    else:  # for VAR
        ynames = [f"y{i + 1:d}" for i in range(endog.shape[1])]

    return ynames


def _make_exog_names(exog):
    exog_var = exog.var(0)
    if (exog_var == 0).any():
        # assumes one constant in first or last position
        # avoid exception if more than one constant
        const_idx = exog_var.argmin()
        exog_names = [f"x{i:d}" for i in range(1, exog.shape[1])]
        exog_names.insert(const_idx, "const")
    else:
        exog_names = [f"x{i:d}" for i in range(1, exog.shape[1] + 1)]

    return exog_names


def _missing_option(missing):
    """
    Check the value of the `missing` argument

    None, which is read as "none", is deprecated.
    """
    if missing is None:
        warnings.warn(
            "Passing missing=None is deprecated and will raise a TypeError in "
            "statsmodels 0.18. It is treated as missing='none'. Use "
            "missing='none' or leave out the argument.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return "none"
    return string_like(
        missing, "missing", options=("none", "drop", "raise"), lower=False
    )


def handle_missing(endog, exog=None, missing="none", **kwargs):
    klass = handle_data_class_factory(endog, exog)
    missing = _missing_option(missing)
    if missing == "none":
        ret_dict = dict(endog=endog, exog=exog)
        ret_dict.update(kwargs)
        return ret_dict, None
    return klass.handle_missing(endog, exog, missing=missing, **kwargs)


def handle_data_class_factory(endog, exog):
    """
    Given the inputs, select the appropriate data handling class

    Parameters
    ----------
    endog : array_like
        The dependent variable data.
    exog : array_like or None
        The independent variable data.

    Returns
    -------
    ModelData
        The data handling class appropriate for the type of `endog` and
        `exog`, e.g., `PandasData` if either is a pandas object.
    """
    if data_util._is_using_ndarray_type(endog, exog):
        klass = ModelData
    elif data_util._is_using_pandas(endog, exog):
        klass = PandasData
    elif data_util._is_using_patsy(endog, exog):
        klass = PatsyData
    elif data_util._is_using_formulaic(endog, exog):
        klass = FormulaicData
    elif data_util._is_using_ndarray_like(endog, exog):
        klass = ModelData
    elif data_util._is_using_pandas_like(endog, exog):
        klass = PandasData
    # keep this check last
    elif data_util._is_using_ndarray(endog, exog):
        klass = ModelData
    else:
        raise ValueError(
            f"unrecognized data structures: {type(endog)} / {type(exog)}"
        )
    return klass


def handle_data(endog, exog, missing="none", hasconst=None, **kwargs):
    """
    Create the data handling instance for the data of a model

    Parameters
    ----------
    endog : array_like
        The dependent variable data.
    exog : array_like or None
        The independent variable data.
    missing : {"none", "drop", "raise"}, optional
        How to handle missing data.

        .. deprecated:: 0.16.0

           None, which is read as "none", and another value for arrays without
           missing values are deprecated and will raise in 0.18.
    hasconst : bool, optional
        Whether exog includes a constant. It is checked if None.
    **kwargs
        Extra arrays with one row for each observation.

    Returns
    -------
    ModelData
        The data handling instance.
    """
    option_error = None
    try:
        missing = _missing_option(missing)
    except (TypeError, ValueError) as exc:
        # from_formula has dropped the rows with missing values already
        if "formula" in kwargs:
            raise
        # Without missing values the option has no effect, which "raise" checks
        option_error, missing, invalid = exc, "raise", missing

    # Convert Polars objects to pandas
    endog = data_util._to_pandas(endog)
    exog = data_util._to_pandas(exog)

    # deal with lists and tuples up-front
    if isinstance(endog, (list, tuple)):
        endog = np.asarray(endog)
    if isinstance(exog, (list, tuple)):
        exog = np.asarray(exog)

    klass = handle_data_class_factory(endog, exog)
    try:
        data = klass(
            endog, exog=exog, missing=missing, hasconst=hasconst, **kwargs
        )
    except MissingDataError:
        if option_error is None:
            raise
        raise option_error from None
    if option_error is not None:
        warnings.warn(
            f"missing={invalid!r} is deprecated and will raise a "
            f"{type(option_error).__name__} in statsmodels 0.18. The data have "
            "no missing values, so it has no effect. Use 'none', 'drop' or "
            "'raise'.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    return data


def _match_extra_rows(
    func, endog, extras, kwargs=None, square=(), reference_name="endog.index"
):
    """
    Match the rows of pandas inputs of a model to the index of endog

    The one place where the inputs with one row for each observation are
    matched to row labels, also by ``covtype._match_model_rows``.

    Parameters
    ----------
    func : str
        The name of the model or function, for the messages.
    endog : array_like or Index
        The endog given to the model. Its index, before missing values are
        handled, is the reference; extras of models whose endog is not a
        pandas object are returned unchanged. An Index is the reference
        itself.
    extras : dict
        The inputs with one row for each observation, by name.
    kwargs : dict, optional
        The keyword arguments of the model. Models created from a formula,
        whose extras ``from_formula`` matches to the rows of the data, are
        returned unchanged.
    square : tuple of str
        The names of the inputs whose columns belong to the observations as
        well, such as a 2-d ``sigma``.
    reference_name : str
        The name of the reference, for the messages.

    Returns
    -------
    dict
        `extras`, with the pandas inputs reordered to the rows of `endog` if
        they are matched. With the option ``future.match_labels`` off they
        are unchanged, with a ``LabelMatchingWarning`` where matching would
        change them. Inputs with one row, which some models broadcast, are
        returned unchanged.
    """
    from pandas import Index

    index = endog if isinstance(endog, Index) else getattr(endog, "index", None)
    if not isinstance(index, Index) or (kwargs and "formula" in kwargs):
        return extras
    names = [
        name
        for name, value in extras.items()
        if isinstance(value, (Series, DataFrame)) and len(value) != 1
    ]
    if not names:
        return extras
    from statsmodels.tools._validation import match_by_labels

    axes = [
        (0, 1) if name in square and np.ndim(extras[name]) == 2 else 0
        for name in names
    ]
    match = match_by_labels(
        *[extras[name] for name in names],
        names=names,
        func=func,
        reference=index,
        reference_name=reference_name,
        axis=axes,
        stacklevel=None,
    )
    out = dict(extras)
    out.update(zip(names, match.arrays, strict=True))
    return out
