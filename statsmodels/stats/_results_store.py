class ResultsStore:
    """
    Container for the intermediate results of a statistical test

    The results are stored as attributes. Its string representation is the
    ``_str`` attribute if a test sets one, and the class name otherwise.
    """

    def __str__(self):
        return getattr(self, "_str", self.__class__.__name__)


__all__ = ["ResultsStore"]
