import functools
import inspect
from textwrap import dedent
import warnings

from statsmodels._options import get_option
from statsmodels.base.data import PandasData
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


class ResultsWrapper:
    """
    Class which wraps a statsmodels estimation Results class and steps in to
    reattach metadata to results (if available)
    """
    _wrap_attrs = {}
    _wrap_methods = {}

    def __init__(self, results):
        self._results = results
        self.__doc__ = results.__doc__

    def __dir__(self):
        return list(dir(self._results))

    def __getattribute__(self, attr):
        def get(name):
            return object.__getattribute__(self, name)

        try:
            results = get("_results")
        except AttributeError:
            pass

        try:
            return get(attr)
        except AttributeError:
            pass

        obj = getattr(results, attr)
        data = results.model.data
        how = self._wrap_attrs.get(attr)
        if how and isinstance(how, tuple):
            obj = data.wrap_output(obj, how[0], *how[1:])
        elif how:
            obj = data.wrap_output(obj, how=how)
        elif attr == "predict" and isinstance(data, PandasData):
            # only pandas data have row labels to attach
            obj = _label_in_sample(obj, data)

        return obj

    def __getstate__(self):
        # print 'pickling wrapper', self.__dict__
        return self.__dict__

    def __setstate__(self, dict_):
        # print 'unpickling wrapper', dict_
        self.__dict__.update(dict_)

    def save(self, fname, remove_data=False):
        """
        Save a pickle of this instance.

        Parameters
        ----------
        fname : str or handle
            Either a filename or a valid file handle.
        remove_data : bool, optional
            If False (default), then the instance is pickled without changes.
            If True, then all arrays with length nobs are set to None before
            pickling. See the remove_data method.
            In some cases not all arrays will be set to None.
        """
        from statsmodels.iolib.smpickle import save_pickle

        if remove_data:
            self.remove_data()

        save_pickle(self, fname)

    @classmethod
    def load(cls, fname):
        """
        Load a pickled results instance

        .. warning::

           Loading pickled models is not secure against erroneous or
           maliciously constructed data. Never unpickle data received from
           an untrusted or unauthenticated source.

        Parameters
        ----------
        fname : str or handle
            A string filename or a file handle.

        Returns
        -------
        Results
            The unpickled results instance.
        """
        from statsmodels.iolib.smpickle import load_pickle
        return load_pickle(fname)


def union_dicts(*dicts):
    result = {}
    for d in dicts:
        result.update(d)
    return result


def _warn_predict_array():
    """
    Warn that predictions for pandas data will be labelled

    Used where ``results.predict()`` returns an array because the option
    ``future.pandas_predict`` is False.
    """
    warnings.warn(
        "predict without exog returns an array for a model with pandas data. "
        "In statsmodels 0.18 it will return a Series or DataFrame with the "
        "index of the data. Set the option future.pandas_predict to True, for "
        'example with statsmodels.set_option("future.pandas_predict", True), '
        "to get that now, and use np.asarray(results.predict()) where an "
        "array is needed.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def _label_in_sample(predict, data):
    """
    Wrap predict to attach the row labels of the data to in-sample predictions

    The labels are only attached with the option ``future.pandas_predict``.
    Without it, the predictions are returned unchanged with a FutureWarning.

    Parameters
    ----------
    predict : method
        The predict method of a results instance. It labels predictions for
        new data itself.
    data : ModelData
        The data of the model.

    Returns
    -------
    callable
        The wrapped method.
    """

    @functools.wraps(predict)
    def wrapper(*args, **kwargs):
        predicted = predict(*args, **kwargs)
        # reading the signature is slow, and without arguments there is no
        # new data
        if args or kwargs:
            given = inspect.signature(predict).bind(*args, **kwargs).arguments
            # exog_smooth is the new data of the smooth terms of a GAM
            if not (given.get("exog") is None and given.get("exog_smooth") is None):
                return predicted
        labelled = data.attach_in_sample(predicted)
        if labelled is predicted or get_option("future.pandas_predict"):
            return labelled
        _warn_predict_array()
        return predicted

    return wrapper


def make_wrapper(func, how):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        results = object.__getattribute__(self, "_results")
        data = results.model.data
        return data.wrap_output(func(results, *args, **kwargs), how)

    sig = inspect.signature(func)
    formatted = str(sig)

    doc = dedent(wrapper.__doc__) if wrapper.__doc__ else ""
    wrapper.__doc__ = f"\n{func.__name__}{formatted}\n{doc}"

    return wrapper


def populate_wrapper(klass, wrapping):
    for meth, how in klass._wrap_methods.items():
        if not hasattr(wrapping, meth):
            continue

        func = getattr(wrapping, meth)
        wrapper = make_wrapper(func, how)
        setattr(klass, meth, wrapper)
