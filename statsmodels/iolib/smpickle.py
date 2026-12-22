"""Helper files for pickling"""

import pickle

from statsmodels.iolib.openfile import get_file_obj


def save_pickle(obj, fname):
    """
    Save the object to file via pickling

    Parameters
    ----------
    obj : object
        Any object that can be pickled
    fname : str, path object or file-like object
        File to pickle to. A file-like object must be opened in binary mode
        and is not closed. If the name ends in ``.gz``, the file is saved in
        gzip compressed format.

        .. versionchanged:: 0.16.0

           A name that ends in ``.gz`` is compressed. Previously, the file
           was not compressed.
    """
    with get_file_obj(fname, "wb") as fout:
        pickle.dump(obj, fout, protocol=-1)


class _CompatUnpickler(pickle.Unpickler):
    """
    Unpickler that remaps module paths for backward compatibility

    statsmodels.tools.decorators was renamed to
    statsmodels.tools._decorators. Pickle files created with older
    versions of statsmodels reference the old module path by name,
    so we remap it here during loading.
    """

    _MODULE_REMAP = {
        "statsmodels.tools.decorators": "statsmodels.tools._decorators",
    }

    def find_class(self, module, name):
        module = self._MODULE_REMAP.get(module, module)
        return super().find_class(module, name)


def load_pickle(fname):
    """
    Load a previously saved object

    .. warning::

       Loading pickled models is not secure against erroneous or maliciously
       constructed data. Never unpickle data received from an untrusted or
       unauthenticated source.

    Parameters
    ----------
    fname : str, path object or file-like object
        File to unpickle. A file-like object must be opened in binary mode
        and is not closed. If the name ends in ``.gz``, the file is read as
        a gzip compressed file.

        .. versionchanged:: 0.16.0

           A name that ends in ``.gz`` is read as a gzip file. Reading a file
           with this name that is not compressed is deprecated and warns.
           It will raise an error after statsmodels 0.18 is released.

    Returns
    -------
    object
        The object that was pickled.

    Notes
    -----
    This method can be used to load *both* models and results.
    """
    with get_file_obj(fname, "rb") as fin:
        return _CompatUnpickler(fin).load()
