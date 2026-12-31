"""
Utilities for cross validation.

taken from scikits.learn

# Author: Alexandre Gramfort <alexandre.gramfort@inria.fr>,
#         Gael Varoquaux    <gael.varoquaux@normalesup.org>
# License: BSD Style.
# $Id$

changes to code by josef-pktd:
 - docstring formatting: underlines of headers

"""

from statsmodels.compat.python import lrange

from itertools import combinations
import warnings

import numpy as np

from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _deprecated(name, replacement):
    warnings.warn(
        f"statsmodels.sandbox.tools.cross_val.{name} is deprecated and will be "
        f"removed in statsmodels 0.18.0. Use {replacement} "
        "instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


class LeaveOneOut:
    """
    Leave-One-Out cross validation iterator:
    Provides train/test indexes to split data in train test sets

    .. deprecated:: 0.16.0

       ``LeaveOneOut`` is deprecated and will be removed in statsmodels
       0.18.0. Use ``sklearn.model_selection.LeaveOneOut``
       instead.
    """

    def __init__(self, n):
        """
        Leave-One-Out cross validation iterator:
        Provides train/test indexes to split data in train test sets

        Parameters
        ----------
        n: int
            Total number of elements

        Examples
        --------
        >>> import numpy as np
        >>> from statsmodels.sandbox.tools import cross_val
        >>> X = np.array([[1, 2], [3, 4]])
        >>> y = np.array([1, 2])
        >>> loo = cross_val.LeaveOneOut(2)
        >>> for train_index, test_index in loo:
        ...    print("TRAIN:", train_index, "TEST:", test_index)
        ...    X_train, X_test = X[train_index], X[test_index]
        ...    y_train, y_test = y[train_index], y[test_index]
        ...    print(X_train, X_test, y_train, y_test)
        TRAIN: [False  True] TEST: [ True False]
        [[3 4]] [[1 2]] [2] [1]
        TRAIN: [ True False] TEST: [False  True]
        [[1 2]] [[3 4]] [1] [2]
        """
        _deprecated(type(self).__name__, "sklearn.model_selection.LeaveOneOut")
        self.n = n

    def __iter__(self):
        n = self.n
        for i in range(n):
            test_index = np.zeros(n, dtype=bool)
            test_index[i] = True
            train_index = np.logical_not(test_index)
            yield train_index, test_index

    def __repr__(self):
        return f"{self.__class__.__module__}.{self.__class__.__name__}(n={self.n:d})"


class LeavePOut:
    """
    Leave-P-Out cross validation iterator:
    Provides train/test indexes to split data in train test sets

    .. deprecated:: 0.16.0

       ``LeavePOut`` is deprecated and will be removed in statsmodels
       0.18.0. Use ``sklearn.model_selection.LeavePOut`` instead.
    """

    def __init__(self, n, p):
        """
        Leave-P-Out cross validation iterator:
        Provides train/test indexes to split data in train test sets

        Parameters
        ----------
        n: int
            Total number of elements
        p: int
            Size test sets

        Examples
        --------
        >>> import numpy as np
        >>> from statsmodels.sandbox.tools import cross_val
        >>> X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        >>> y = np.array([1, 2, 3, 4])
        >>> lpo = cross_val.LeavePOut(4, 2)
        >>> for train_index, test_index in lpo:
        ...    print("TRAIN:", train_index, "TEST:", test_index)
        ...    X_train, X_test = X[train_index], X[test_index]
        ...    y_train, y_test = y[train_index], y[test_index]
        TRAIN: [False False  True  True] TEST: [ True  True False False]
        TRAIN: [False  True False  True] TEST: [ True False  True False]
        TRAIN: [False  True  True False] TEST: [ True False False  True]
        TRAIN: [ True False False  True] TEST: [False  True  True False]
        TRAIN: [ True False  True False] TEST: [False  True False  True]
        TRAIN: [ True  True False False] TEST: [False False  True  True]
        """
        _deprecated(type(self).__name__, "sklearn.model_selection.LeavePOut")
        self.n = n
        self.p = p

    def __iter__(self):
        n = self.n
        p = self.p
        comb = combinations(lrange(n), p)
        for idx in comb:
            test_index = np.zeros(n, dtype=bool)
            test_index[np.array(idx)] = True
            train_index = np.logical_not(test_index)
            yield train_index, test_index

    def __repr__(self):
        return f"{self.__class__.__module__}.{self.__class__.__name__}(n={self.n:d}, p={self.p:d})"


class KFold:
    """
    K-Folds cross validation iterator:
    Provides train/test indexes to split data in train test sets

    .. deprecated:: 0.16.0

       ``KFold`` is deprecated and will be removed in statsmodels 0.18.0.
       Use ``sklearn.model_selection.KFold`` instead. It is known
       to return empty test folds, whose training set is the whole sample,
       when ``(k - 1) * ceil(n / k) >= n``, for example for ``n=10`` and
       ``k=6``.
    """

    def __init__(self, n, k):
        """
        K-Folds cross validation iterator:
        Provides train/test indexes to split data in train test sets

        Parameters
        ----------
        n: int
            Total number of elements
        k: int
            number of folds

        Examples
        --------
        >>> import numpy as np
        >>> from statsmodels.sandbox.tools import cross_val
        >>> X = np.array([[1, 2], [3, 4], [1, 2], [3, 4]])
        >>> y = np.array([1, 2, 3, 4])
        >>> kf = cross_val.KFold(4, k=2)
        >>> for train_index, test_index in kf:
        ...    print("TRAIN:", train_index, "TEST:", test_index)
        ...    X_train, X_test = X[train_index], X[test_index]
        ...    y_train, y_test = y[train_index], y[test_index]
        TRAIN: [False False  True  True] TEST: [ True  True False False]
        TRAIN: [ True  True False False] TEST: [False False  True  True]

        Notes
        -----
        All the folds have size trunc(n/k), the last one has the complementary
        """
        _deprecated(type(self).__name__, "sklearn.model_selection.KFold")
        assert k > 0, ValueError("cannot have k below 1")
        assert k < n, ValueError(f"cannot have k={k:d} greater than {n:d}")
        self.n = n
        self.k = k

    def __iter__(self):
        n = self.n
        k = self.k
        j = int(np.ceil(n / k))

        for i in range(k):
            test_index = np.zeros(n, dtype=bool)
            if i < k - 1:
                test_index[i * j : (i + 1) * j] = True
            else:
                test_index[i * j :] = True
            train_index = np.logical_not(test_index)
            yield train_index, test_index

    def __repr__(self):
        return f"{self.__class__.__module__}.{self.__class__.__name__}(n={self.n:d}, k={self.k:d})"


class LeaveOneLabelOut:
    """
    Leave-One-Label_Out cross-validation iterator:
    Provides train/test indexes to split data in train test sets

    .. deprecated:: 0.16.0

       ``LeaveOneLabelOut`` is deprecated and will be removed in
       statsmodels 0.18.0. Use
       ``sklearn.model_selection.LeaveOneGroupOut`` instead.
    """

    def __init__(self, labels):
        """
        Leave-One-Label_Out cross validation:
        Provides train/test indexes to split data in train test sets

        Parameters
        ----------
        labels : list
                List of labels

        Examples
        --------
        >>> import numpy as np
        >>> from statsmodels.sandbox.tools import cross_val
        >>> X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        >>> y = np.array([1, 2, 1, 2])
        >>> labels = [1, 1, 2, 2]
        >>> lol = cross_val.LeaveOneLabelOut(labels)
        >>> for train_index, test_index in lol:
        ...    print("TRAIN:", train_index, "TEST:", test_index)
        ...    X_train, X_test = X[train_index], X[test_index]
        ...    y_train, y_test = y[train_index], y[test_index]
        ...    print(X_train, X_test, y_train, y_test)
        TRAIN: [False False  True  True] TEST: [ True  True False False]
        [[5 6]
         [7 8]] [[1 2]
         [3 4]] [1 2] [1 2]
        TRAIN: [ True  True False False] TEST: [False False  True  True]
        [[1 2]
         [3 4]] [[5 6]
         [7 8]] [1 2] [1 2]
        """
        _deprecated(type(self).__name__, "sklearn.model_selection.LeaveOneGroupOut")
        self.labels = labels

    def __iter__(self):
        # We make a copy here to avoid side-effects during iteration
        labels = np.array(self.labels, copy=True)
        for i in np.unique(labels):
            test_index = np.zeros(len(labels), dtype=bool)
            test_index[labels == i] = True
            train_index = np.logical_not(test_index)
            yield train_index, test_index

    def __repr__(self):
        return f"{self.__class__.__module__}.{self.__class__.__name__}(labels={self.labels})"


def split(train_indexes, test_indexes, *args):
    """
    For each arg return a train and test subsets defined by indexes provided
    in train_indexes and test_indexes

    .. deprecated:: 0.16.0

       ``split`` is deprecated and will be removed in statsmodels 0.18.0.
       Use indexing, ``arg[train_indexes]`` and
       ``arg[test_indexes]``, instead.
    """
    _deprecated("split", "indexing, arg[train_indexes] and arg[test_indexes],")
    ret = []
    for arg in args:
        arg = np.asanyarray(arg)
        arg_train = arg[train_indexes]
        arg_test = arg[test_indexes]
        ret.append(arg_train)
        ret.append(arg_test)
    return ret


#
# below: Author: josef-pktd


class KStepAhead:
    """
    KStepAhead cross validation iterator:
    Provides fit/test indexes to split data in sequential sets

    .. deprecated:: 0.16.0

       ``KStepAhead`` is deprecated and will be removed in statsmodels
       0.18.0. Use ``sklearn.model_selection.TimeSeriesSplit``
       instead.

    .. versionchanged:: 0.16.0

       The last split, with the last observation in the test set, is included.
    """

    def __init__(self, n, k=1, start=None, kall=True, return_slice=True):
        """
        KStepAhead cross validation iterator:
        Provides train/test indexes to split data in train test sets

        Parameters
        ----------
        n: int
            Total number of elements
        k : int
            number of steps ahead
        start : int
            initial size of data for fitting
        kall : bool
            if true. all values for up to k-step ahead are included in the test index.
            If false, then only the k-th step ahead value is returned
        return_slice : bool
            if true, then the iterator returns slice objects for train and
            test indexes. If false, then boolean index arrays are returned
            instead, for compatibility with the other iterators in this
            module.


        Notes
        -----
        I do not think this is really useful, because it can be done with
        a very simple loop instead.
        Useful as a plugin, but it could return slices instead for faster array access.

        Examples
        --------
        >>> import numpy as np
        >>> from statsmodels.sandbox.tools import cross_val
        >>> X = np.array([[1, 2], [3, 4]])
        >>> y = np.array([1, 2])
        >>> loo = cross_val.LeaveOneOut(2)
        >>> for train_index, test_index in loo:
        ...    print("TRAIN:", train_index, "TEST:", test_index)
        ...    X_train, X_test = X[train_index], X[test_index]
        ...    y_train, y_test = y[train_index], y[test_index]
        ...    print(X_train, X_test, y_train, y_test)
        TRAIN: [False  True] TEST: [ True False]
        [[3 4]] [[1 2]] [2] [1]
        TRAIN: [ True False] TEST: [False  True]
        [[1 2]] [[3 4]] [1] [2]
        """
        _deprecated(type(self).__name__, "sklearn.model_selection.TimeSeriesSplit")
        self.n = n
        self.k = k
        if start is None:
            start = int(np.trunc(n * 0.25))  # pick something arbitrary
        self.start = start
        self.kall = kall
        self.return_slice = return_slice

    def __iter__(self):
        n = self.n
        k = self.k
        start = self.start
        if self.return_slice:
            for i in range(start, n - k + 1):
                train_slice = slice(None, i, None)
                if self.kall:
                    test_slice = slice(i, i + k)
                else:
                    test_slice = slice(i + k - 1, i + k)
                yield train_slice, test_slice

        else:  # for compatibility with other iterators
            for i in range(start, n - k + 1):
                train_index = np.zeros(n, dtype=bool)
                train_index[:i] = True
                test_index = np.zeros(n, dtype=bool)
                if self.kall:
                    test_index[i : i + k] = True  # np.logical_not(test_index)
                else:
                    test_index[i + k - 1 : i + k] = True
                # or faster to return np.arange(i,i+k) ?
                # returning slice should be faster in this case
                yield train_index, test_index

    def __repr__(self):
        return f"{self.__class__.__module__}.{self.__class__.__name__}(n={self.n:d})"
