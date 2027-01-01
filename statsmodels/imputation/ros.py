"""
Implementation of Regression on Order Statistics for imputing left-
censored (non-detect data)

Method described in *Nondetects and Data Analysis* by Dennis R.
Helsel (John Wiley, 2005) to estimate the left-censored (non-detect)
values of a dataset.

Author: Paul M. Hobson
Company: Geosyntec Consultants (Portland, OR)
Date: 2016-06-14

"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.tools._validation import array_like, match_by_labels
from statsmodels.tools.sm_exceptions import (
    ValueWarning,
    _stacklevel_outside_statsmodels,
)


def _ros_sort(df, observations, censorship):
    """
    Prepare a dataframe for ROS

    It sorts ascending with
    left-censored observations first. Censored observations larger than
    the maximum uncensored observations are removed from the dataframe.
    The sort is stable, so equal observations keep their order in `df`,
    and the rows keep their index labels.

    Parameters
    ----------
    df : DataFrame
        The data to be sorted.

    observations : str
        Name of the column in the dataframe that contains observed
        values. Censored values should be set to the detection (upper)
        limit.

    censorship : str
        Name of the column in the dataframe that indicates that a
        observation is left-censored. (i.e., True -> censored,
        False -> uncensored)

    Returns
    -------
    sorted_df : DataFrame
        The sorted dataframe with all columns dropped except the
        observation and censorship columns, with the index labels of
        `df`.
    """

    # separate uncensored data from censored data; the sort is stable so that
    # tied observations keep their input order whatever sort numpy uses
    censored = df[df[censorship]].sort_values(observations, axis=0, kind="mergesort")
    uncensored = df[~df[censorship]].sort_values(observations, axis=0, kind="mergesort")

    if censored[observations].max() > uncensored[observations].max():
        censored = censored[censored[observations] <= uncensored[observations].max()]

    combined = pd.concat([censored, uncensored], axis=0)
    return combined[[observations, censorship]]


def cohn_numbers(df, observations, censorship):
    r"""
    Compute the Cohn numbers for the detection limits in the dataset

    The Cohn Numbers are:

        - :math:`A_j =` the number of uncensored obs above the jth
          threshold.
        - :math:`B_j =` the number of observations (cen & uncen) below
          the jth threshold.
        - :math:`C_j =` the number of censored observations at the jth
          threshold.
        - :math:`\mathrm{PE}_j =` the probability of exceeding the jth
          threshold
        - :math:`\mathrm{DL}_j =` the unique, sorted detection limits
        - :math:`\mathrm{DL}_{j+1} = \mathrm{DL}_j` shifted down a
          single index (row)

    Parameters
    ----------
    df : DataFrame
        The data used to compute the Cohn numbers.

    observations : str
        Name of the column in the dataframe that contains observed
        values. Censored values should be set to the detection (upper)
        limit.

    censorship : str
        Name of the column in the dataframe that indicates that a
        observation is left-censored. (i.e., True -> censored,
        False -> uncensored)

    Returns
    -------
    cohn : DataFrame
        The dataframe of Cohn numbers.
    """

    def nuncen_above(row):
        """A, the number of uncensored obs above the given threshold"""

        # index of observations above the lower_dl DL
        above = df[observations] >= row["lower_dl"]

        # index of observations below the upper_dl DL
        below = df[observations] < row["upper_dl"]

        # index of non-detect observations
        detect = ~df[censorship]

        # return the number of observations where all conditions are True
        return df[above & below & detect].shape[0]

    def nobs_below(row):
        """B, the number of observations (cen and uncen) below the given threshold"""

        # index of data less than the lower_dl DL
        less_than = df[observations] < row["lower_dl"]

        # index of data less than or equal to the lower_dl DL
        less_thanequal = df[observations] <= row["lower_dl"]

        # index of detects, non-detects
        uncensored = ~df[censorship]
        censored = df[censorship]

        # number observations less than or equal to lower_dl DL and non-detect
        LTE_censored = df[less_thanequal & censored].shape[0]

        # number of observations less than lower_dl DL and detected
        LT_uncensored = df[less_than & uncensored].shape[0]

        # return the sum
        return LTE_censored + LT_uncensored

    def ncen_equal(row):
        """C, the number of censored observations at the given threshold"""

        censored_index = df[censorship]
        censored_data = df[observations][censored_index]
        censored_below = censored_data == row["lower_dl"]
        return censored_below.sum()

    def set_upper_limit(cohn):
        """Set the upper_dl DL for each row of the Cohn dataframe"""
        if cohn.shape[0] > 1:
            return cohn["lower_dl"].shift(-1).fillna(value=np.inf)
        else:
            return [np.inf]

    def compute_PE(A, B):
        """Compute the probability of exceedance for each row of the Cohn dataframe"""
        N = len(A)
        PE = np.empty(N, dtype="float64")
        PE[-1] = 0.0
        for j in range(N - 2, -1, -1):
            PE[j] = PE[j + 1] + (1 - PE[j + 1]) * A[j] / (A[j] + B[j])

        return PE

    # unique, sorted detection limts
    censored_data = df[censorship]
    DLs = pd.unique(df.loc[censored_data, observations])
    DLs.sort()

    # if there is a observations smaller than the minimum detection limit,
    # add that value to the array
    if DLs.shape[0] > 0:
        if df[observations].min() < DLs.min():
            DLs = np.hstack([df[observations].min(), DLs])

        # create a dataframe
        # (editted for pandas 0.14 compatibility; see commit 63f162e
        #  when `pipe` and `assign` are available)
        cohn = pd.DataFrame(DLs, columns=["lower_dl"])
        cohn.loc[:, "upper_dl"] = set_upper_limit(cohn)
        cohn.loc[:, "nuncen_above"] = cohn.apply(nuncen_above, axis=1)
        cohn.loc[:, "nobs_below"] = cohn.apply(nobs_below, axis=1)
        cohn.loc[:, "ncen_equal"] = cohn.apply(ncen_equal, axis=1)
        cohn = cohn.reindex(range(DLs.shape[0] + 1))
        cohn.loc[:, "prob_exceedance"] = compute_PE(
            cohn["nuncen_above"], cohn["nobs_below"]
        )

    else:
        dl_cols = [
            "lower_dl",
            "upper_dl",
            "nuncen_above",
            "nobs_below",
            "ncen_equal",
            "prob_exceedance",
        ]
        cohn = pd.DataFrame(np.empty((0, len(dl_cols))), columns=dl_cols)

    return cohn


def _detection_limit_index(obs, cohn):
    """
    Locates the corresponding detection limit for each observation.

    Basically, creates an array of indices for the detection limits
    (Cohn numbers) corresponding to each data point.

    Parameters
    ----------
    obs : float
        A single observation from the larger dataset.

    cohn : DataFrame
        DataFrame of Cohn numbers.

    Returns
    -------
    det_limit_index : int
        The index of the corresponding detection limit in `cohn`

    See Also
    --------
    cohn_numbers
    """

    if cohn.shape[0] > 0:
        (index,) = np.where(cohn["lower_dl"] <= obs)
        det_limit_index = index[-1]
    else:
        det_limit_index = 0

    return det_limit_index


def _ros_group_rank(df, dl_idx, censorship):
    """
    Ranks each observation within the data groups.

    In this case, the groups are defined by the record's detection
    limit index and censorship status.

    Parameters
    ----------
    df : DataFrame

    dl_idx : str
        Name of the column in the dataframe the index of the
        observations' corresponding detection limit in the `cohn`
        dataframe.

    censorship : str
        Name of the column in the dataframe that indicates that a
        observation is left-censored. (i.e., True -> censored,
        False -> uncensored)

    Returns
    -------
    ranks : Series
        Series of ranks for the dataset.
    """

    # (editted for pandas 0.14 compatibility; see commit 63f162e
    #  when `pipe` and `assign` are available)
    ranks = df.copy()
    ranks.loc[:, "rank"] = 1
    ranks = ranks.groupby(by=[dl_idx, censorship])["rank"].transform(
        lambda g: g.cumsum()
    )
    return ranks


def _ros_plot_pos(row, censorship, cohn):
    """
    ROS-specific plotting positions.

    Computes the plotting position for an observation based on its rank,
    censorship status, and detection limit index.

    Parameters
    ----------
    row : Series or dict
        Full observation (row) from a censored dataset. Requires a
        'rank', 'det_limit_index', and `censorship` column.

    censorship : str
        Name of the column in the dataframe that indicates that a
        observation is left-censored. (i.e., True -> censored,
        False -> uncensored)

    cohn : DataFrame
        DataFrame of Cohn numbers.

    Returns
    -------
    plotting_position : float

    See Also
    --------
    cohn_numbers
    """

    DL_index = row["det_limit_index"]
    rank = row["rank"]
    censored = row[censorship]

    dl_1 = cohn.iloc[DL_index]
    dl_2 = cohn.iloc[DL_index + 1]
    if censored:
        return (1 - dl_1["prob_exceedance"]) * rank / (dl_1["ncen_equal"] + 1)
    else:
        return (1 - dl_1["prob_exceedance"]) + (
            dl_1["prob_exceedance"] - dl_2["prob_exceedance"]
        ) * rank / (dl_1["nuncen_above"] + 1)


def _norm_plot_pos(observations):
    """
    Computes standard normal (Gaussian) plotting positions using scipy.

    Parameters
    ----------
    observations : array_like
        Sequence of observed quantities.

    Returns
    -------
    plotting_position : ndarray
        Array of standard normal plotting positions.
    """
    ppos, sorted_res = stats.probplot(observations, fit=False)
    return stats.norm.cdf(ppos)


def plotting_positions(df, censorship, cohn):
    """
    Compute the plotting positions for the observations.

    The ROS-specific plotting positions are based on the observations'
    rank, censorship status, and corresponding detection limit.

    Parameters
    ----------
    df : DataFrame
        The sorted data with the "det_limit_index" and "rank" columns of
        each observation.

    censorship : str
        Name of the column in the dataframe that indicates that a
        observation is left-censored. (i.e., True -> censored,
        False -> uncensored)

    cohn : DataFrame
        DataFrame of Cohn numbers.

    Returns
    -------
    plotting_position : Series
        Series of plotting positions.

    See Also
    --------
    cohn_numbers
    """

    plot_pos = df.apply(lambda r: _ros_plot_pos(r, censorship, cohn), axis=1)

    # correctly sort the plotting positions of the ND data:
    ND_plotpos = plot_pos[df[censorship]]
    ND_plotpos_arr = np.sort(np.array(ND_plotpos))
    plot_pos.loc[df[censorship].index[df[censorship]]] = ND_plotpos_arr

    return plot_pos


def _impute(df, observations, censorship, transform_in, transform_out):
    """
    Execute the basic regression on order stat (ROS) procedure

    Uses ROS to impute censored from the best-fit line of a
    probability plot of the uncensored values.

    Parameters
    ----------
    df : DataFrame
        The data to be imputed. Must contain a "Zprelim" column of
        normal scores used to fit the regression line.
    observations : str
        Name of the column in the dataframe that contains observed
        values. Censored values should be set to the detection (upper)
        limit.
    censorship : str
        Name of the column in the dataframe that indicates that a
        observation is left-censored. (i.e., True -> censored,
        False -> uncensored)
    transform_in, transform_out : callable
        Transformations to be applied to the data prior to fitting
        the line and after estimated values from that line. Typically,
        `np.log` and `np.exp` are used, respectively.

    Returns
    -------
    estimated : DataFrame
        A new dataframe with two new columns: "estimated" and "final".
        The "estimated" column contains of the values inferred from the
        best-fit line. The "final" column contains the estimated values
        only where the original observations were censored, and the original
        observations everywhere else.
    """

    # detect/non-detect selectors
    uncensored_mask = ~df[censorship]
    censored_mask = df[censorship]

    # fit a line to the logs of the detected data
    fit_params = stats.linregress(
        df["Zprelim"][uncensored_mask], transform_in(df[observations][uncensored_mask])
    )

    # pull out the slope and intercept for use later
    slope, intercept = fit_params[:2]

    # model the data based on the best-fit curve
    # (editted for pandas 0.14 compatibility; see commit 63f162e
    #  when `pipe` and `assign` are available)
    df.loc[:, "estimated"] = transform_out(
        slope * df["Zprelim"][censored_mask] + intercept
    )
    df.loc[:, "final"] = np.where(df[censorship], df["estimated"], df[observations])

    return df


def _do_ros(df, observations, censorship, transform_in, transform_out):
    """
    DataFrame-centric function to impute censored values with ROS

    Prepares a dataframe for, and then estimates the values of a censored
    dataset using Regression on Order Statistics.

    Parameters
    ----------
    df : DataFrame
        The data to be imputed.

    observations : str
        Name of the column in the dataframe that contains observed
        values. Censored values should be set to the detection (upper)
        limit.

    censorship : str
        Name of the column in the dataframe that indicates that a
        observation is left-censored. (i.e., True -> censored,
        False -> uncensored)

    transform_in, transform_out : callable
        Transformations to be applied to the data prior to fitting
        the line and after estimated values from that line. Typically,
        `np.log` and `np.exp` are used, respectively.

    Returns
    -------
    estimated : DataFrame
        A new dataframe with the observation and censorship columns of
        `df`, the intermediate columns of ROS and two new columns:
        "estimated" and "final". The "estimated" column contains the
        values inferred from the best-fit line. The "final" column
        contains the estimated values only where the original observations
        were censored, and the original observations everywhere else. The
        rows are in the order of `df` and have its index. Censored
        observations larger than the largest uncensored observation
        cannot be imputed, and the new columns are NaN in their rows.
    """

    # compute the Cohn numbers
    cohn = cohn_numbers(df, observations=observations, censorship=censorship)

    # work on positions, so that the input order can be restored at the end
    # even if the index of df has duplicate labels
    data = df[[observations, censorship]].reset_index(drop=True)

    # (editted for pandas 0.14 compatibility; see commit 63f162e
    #  when `pipe` and `assign` are available)
    modeled = _ros_sort(data, observations=observations, censorship=censorship)
    modeled.loc[:, "det_limit_index"] = modeled[observations].apply(
        _detection_limit_index, args=(cohn,)
    )
    modeled.loc[:, "rank"] = _ros_group_rank(modeled, "det_limit_index", censorship)
    modeled.loc[:, "plot_pos"] = plotting_positions(modeled, censorship, cohn)
    modeled.loc[:, "Zprelim"] = stats.norm.ppf(modeled["plot_pos"])
    modeled = _impute(modeled, observations, censorship, transform_in, transform_out)

    # _ros_sort drops the censored observations that are larger than the
    # largest uncensored observation
    n_dropped = data.shape[0] - modeled.shape[0]
    if n_dropped > 0:
        n_censored = data[censorship].sum()
        warnings.warn(
            "ROS cannot impute censored observations larger than the largest "
            f"uncensored observation; the imputed values of {n_dropped} of the "
            f"{n_censored} censored observations are NaN.",
            ValueWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    # restore the input order and index, with NaN in the dropped rows
    estimated = data.join(modeled.drop(columns=[observations, censorship]))
    estimated.index = df.index
    return estimated


def impute_ros(
    observations,
    censorship,
    df=None,
    min_uncensored=2,
    max_fraction_censored=0.8,
    substitution_fraction=0.5,
    transform_in=np.log,
    transform_out=np.exp,
    as_array=True,
):
    """
    Impute censored dataset using Regression on Order Statistics (ROS)

    Method described in *Nondetects and Data Analysis* by Dennis R.
    Helsel (John Wiley, 2005) to estimate the left-censored (non-detect)
    values of a dataset. When there is insufficient non-censored data,
    simple substitution is used.

    Parameters
    ----------
    observations : str or array_like
        Label of the column or the float array of censored observations.
        Missing values (NaN or ``pd.NA``) are not supported.

    censorship : str or array_like
        Label of the column or the bool array of the censorship
        status of the observations.

          * True if censored,
          * False if uncensored

        .. versionchanged:: 0.16.0

           A Series ``censorship`` is matched with a Series
           ``observations`` by their index: the same labels in another
           order are reordered, other labels raise a ``ValueError``, and a
           default index is paired by position (see
           :ref:`labelled_inputs`). pandas aligned them: the same labels in
           another order gave the observations in sorted label order, and
           other labels or a default index next to labels raised an error
           about missing values.

        .. versionchanged:: 0.16.0

           Numbers that are all 0 or 1 are used as bools, 1 for censored,
           and so are bools of object dtype. Before, substitution scaled
           the observations labelled 0 and 1 instead of the censored ones,
           and ROS raised a ``KeyError`` or ``TypeError``. Other numbers
           and missing values raise a ``ValueError``. The censorship column
           of the returned DataFrame holds bools.

    df : DataFrame, optional
        If `observations` and `censorship` are labels, this is the
        DataFrame that contains those columns.

    min_uncensored : int, optional
        The minimum number of uncensored values required before ROS
        can be used to impute the censored observations. When this
        criterion is not met, simple substitution is used instead.
        Default is 2.

    max_fraction_censored : float, optional
        The maximum fraction of censored data below which ROS can be
        used to impute the censored observations. When this fraction is
        exceeded, simple substitution is used instead. Default is 0.8.

    substitution_fraction : float, optional
        The fraction of the detection limit to be used during simple
        substitution of the censored values. Default is 0.5.

    transform_in : callable, optional
        Transformation to be applied to the values prior to fitting a
        line to the plotting positions vs. uncensored values. Default
        is ``np.log``.

    transform_out : callable, optional
        Transformation to be applied to the imputed censored values
        estimated from the previously computed best-fit line. Default
        is ``np.exp``.

    as_array : bool, optional
        When True, a numpy array of the imputed observations is
        returned. Otherwise, a modified copy of the original dataframe
        with all of the intermediate calculations is returned. Default
        is True.

    Returns
    -------
    imputed : ndarray or DataFrame
        The final observations where the censored values have either been
        imputed through ROS or substituted as a fraction of the
        detection limit. The observations are in the input order, and the
        DataFrame has the index of the input. ROS cannot impute censored
        observations that are larger than the largest uncensored
        observation. Their imputed values are NaN, and a ``ValueWarning``
        is issued.

        .. versionchanged:: 0.16.0

           ROS returns the observations in the input order, with the
           index of the input, as substitution does. Before, ROS returned
           them sorted, censored observations first, with a new index,
           and left out the censored observations larger than the largest
           uncensored observation.

    Notes
    -----
    ROS imputes different values for censored observations that have the
    same detection limit. They are assigned to these observations in input
    order, in increasing order of their plotting positions.

    .. versionchanged:: 0.16.0

       Integer observations are converted to double. Substitution raised a
       ``TypeError`` for integer observations, and the log of small integer
       observations, such as int8, was computed in half precision.

       Complex observations give a ``FutureWarning`` before they fail as
       before. They will raise a ``TypeError`` where they enter after
       statsmodels 0.18 is released.

    .. versionchanged:: 0.16.0

       Missing values (NaN or ``pd.NA``) in the observations raise a
       ``ValueError``. Before, ROS raised an unclear ``IndexError``, and
       substitution and data without censored observations returned NaN
       for them, although they counted as observations in the choice
       between ROS and substitution.

    .. deprecated:: 0.16.0

       Missing values of uncensored observations, in data without censored
       observations or when substitution is used, are returned as NaN with
       a ``FutureWarning``. They will raise a ``ValueError`` in statsmodels
       0.18.
    """
    # process arrays into a dataframe, if necessary
    if df is None:
        # the censorship is matched with the observations by label, and then
        # used by position next to a Series of observations, so that the
        # frame does not align them with a union
        m = match_by_labels(
            observations,
            censorship,
            names=["observations", "censorship"],
            func="impute_ros",
            reference=(
                observations.index if isinstance(observations, pd.Series) else None
            ),
            reference_name="observations.index",
            always=True,
        )
        observations, censorship = m.arrays
        if isinstance(observations, pd.Series) and isinstance(censorship, pd.Series):
            # its values with their dtype, another length raises below
            censorship = censorship.array
        df = pd.DataFrame({"obs": observations, "cen": censorship})
        observations = "obs"
        censorship = "cen"
    # a copy, with the observations as floating point numbers, which are
    # transformed and scaled
    df = df.copy()
    df[observations] = array_like(
        df[observations], "observations", dtype=np.floating, allow_complex=False
    )
    # the censorship as bools: 0/1 numbers selected the rows labelled 0 and 1
    # in substitution and raised in ROS, as did bools of object dtype in ROS
    if not pd.api.types.is_bool_dtype(df[censorship]):
        try:
            cens = df[censorship].to_numpy(dtype=float)
        except (TypeError, ValueError):
            cens = None
        if cens is None or not np.isin(cens, (0.0, 1.0)).all():
            raise ValueError(
                "censorship must be bools, or numbers that are all 0 or 1 (1 for "
                "censored), without missing values."
            )
        df[censorship] = cens == 1.0

    # basic counts/metrics of the dataset
    N_observations = df.shape[0]
    N_censored = df[censorship].astype(int).sum()
    N_uncensored = N_observations - N_censored
    fraction_censored = N_censored / N_observations
    substitute = (N_uncensored < min_uncensored) or (
        fraction_censored > max_fraction_censored
    )

    missing = np.isnan(df[observations])
    if missing.any():
        # An uncensored missing value stays NaN and does not change the other
        # values unless ROS is used. A censored one counts in the choice
        # between ROS and substitution.
        ros = N_censored > 0 and not substitute
        if ros or missing.all() or (missing & df[censorship]).any():
            raise ValueError(
                "observations contains missing values (NaN or pd.NA), which are "
                "not supported. Remove the observations with missing values first."
            )
        warnings.warn(
            "Missing values in observations are deprecated and will raise a "
            "ValueError in statsmodels 0.18. They are returned as NaN. Remove "
            "the observations with missing values first.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    # add plotting positions if there are no censored values
    # (editted for pandas 0.14 compatibility; see commit 63f162e
    #  when `pipe` and `assign` are available)
    if N_censored == 0:
        output = df[[observations, censorship]].copy()
        output.loc[:, "final"] = df[observations]

    # substitute w/ fraction of the DLs if there's insufficient
    # uncensored data
    # (editted for pandas 0.14 compatibility; see commit 63f162e
    #  when `pipe` and `assign` are available)
    elif substitute:
        output = df[[observations, censorship]].copy()
        output.loc[:, "final"] = df[observations]
        output.loc[df[censorship], "final"] *= substitution_fraction

    # normal ROS stuff
    else:
        output = _do_ros(df, observations, censorship, transform_in, transform_out)

    # convert to an array if necessary
    if as_array:
        output = output["final"].values

    return output


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "SpecificationWarning": "statsmodels.tools.sm_exceptions:SpecificationWarning",
    },
)
