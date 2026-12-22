Developer Page
==============

This page explains how you can contribute to the development of `statsmodels`
by submitting patches, statistical tests, new models, or examples.

`statsmodels` is developed on `Github
<https://github.com/statsmodels/statsmodels>`_ using the `Git
<https://git-scm.com/>`_ version control system.

Submitting a Bug Report
-----------------------

- Include a short, self-contained code snippet that reproduces the problem
- Specify the statsmodels version used. You can do this with ``sm.version.full_version``
- If the issue looks to involve other dependencies, also include the output of ``sm.show_versions()``

Use of AI Tools
---------------
See the :ref:`statsmodels AI policy <ai-policy-label>` for guidance on using AI tools
in development and testing.

Making Changes to the Code
--------------------------

First, review the :ref:`git_notes` section for an intro to the git version
control system.

For a pull request to be accepted, you must meet the below requirements. This
greatly helps keep the job of maintaining and releasing the software a shared
effort. `AGENTS.md <https://github.com/statsmodels/statsmodels/blob/main/AGENTS.md>`__,
at the root of the repository, is a condensed checklist of these requirements
and of the conventions for docstrings, input validation and tests. Despite its
name, it is written for human contributors as well as for AI coding agents.

- **One branch. One feature.** Branches are cheap and github makes it easy to
  merge and delete branches with a few clicks. Avoid the temptation to lump in a
  bunch of unrelated changes when working on a feature, if possible. This helps
  us keep track of what has changed when preparing a release.
- Commit messages should be clear and concise. This means a subject line of
  less than 80 characters, and, if necessary, a blank line followed by a commit
  message body. We have an
  `informal commit format standard <https://www.statsmodels.org/devel/dev/maintainer_notes.html#commit-comments>`_
  that we try to adhere to. You can see what this looks like in practice by
  ``git log --oneline -n 10``. If your commit references or closes a specific
  issue, you can close it by mentioning it in the
  `commit message <https://help.github.com/articles/closing-issues-via-commit-messages/>`_.
  (*For maintainers*: These suggestions go for Merge commit comments too. These are partially the record for release notes.)
- Code submissions must always include tests. See our notes on :ref:`testing`.
- Each function, class, method, and attribute needs to be documented using
  docstrings. We conform to the
  `numpy docstring standard <https://numpydoc.readthedocs.io/en/latest/format.html>`_.
- If you are adding new functionality, you need to add it to the documentation
  by editing (or creating) the appropriate file in ``docs/source``.
- Make sure your documentation changes parse correctly. Change into the
  top-level ``docs/`` directory and type::

    make clean
    make html

  Check that the build output does not have *any* warnings due to your changes.

  Generating the docs requires additional dependencies, see ``docs/README.md`` for details.
- Follow `PEP8 <https://peps.python.org/pep-0008/>`_ style guidelines wherever possible.
  Code must pass ``ruff``, which is configured in ``pyproject.toml``. From the
  root of the repository, run::

    ruff check .

  This command must pass without errors; the ``Lint`` workflow of the
  continuous integration runs it on every pull request. Adding ``--fix``
  (``ruff check . --fix``) also corrects the problems that ``ruff`` can fix
  automatically. ``ruff`` is in the ``lint`` dependency group of
  ``pyproject.toml``, which the ``dev`` group includes, so it is already
  installed if you followed :ref:`dev-environment`. To install only the
  linter, run ``python -m pip install --group lint``.
- Mark new public functions, classes, methods and arguments in their
  docstrings with ``.. versionadded::``, and changed behavior with
  ``.. versionchanged::``. Use the version of the next release, which is in
  development on ``main``. It is the version of the release notes file listed
  first in ``docs/source/release/index.rst``, and the version of
  ``statsmodels.__version__`` without its ``.dev`` part. For example, while
  ``statsmodels.__version__`` on ``main`` is ``0.16.0.dev…``, write
  ``.. versionadded:: 0.16.0``.
- Compare your changes to what’s in main by running
  ``git diff upstream/main...HEAD``.
- Finally, please add your changes to the release notes. Add a fragment file
  ``docs/upcoming_changes/<PR number>.<section>.rst`` with your bullets, as
  described in ``docs/upcoming_changes/README.rst``. The fragments are collected
  into ``docs/source/release/versionX.Y.Z.rst`` at release time, so pull
  requests do not conflict there. The file name needs the number of the pull
  request, so add the fragment in a new commit right after you open the pull
  request (see :ref:`release-note-fragment`).

How to Submit a Pull Request
----------------------------

So you want to submit a patch to `statsmodels` but are not too familiar with
github? Here are the steps you need to take.

1. `Fork <https://help.github.com/articles/fork-a-repo/>`_ the
   `statsmodels repository <https://github.com/statsmodels/statsmodels>`_ on Github.
2. Clone your fork and set up a development environment with an editable
   install of statsmodels, see :ref:`git_notes` and :ref:`dev-environment`.
3. `Create a new feature branch <https://git-scm.com/book/en/v2/Git-Branching-Basic-Branching-and-Merging>`_.
   Each branch must be self-contained, with a single new feature or bugfix.
4. Make sure that ``ruff check .`` and the tests pass. Run ``pytest`` locally
   on the tests that your change affects (see :ref:`run-tests`). The
   continuous integration runs the whole test suite on every pull request.
5. `Submit a pull request <https://help.github.com/articles/about-pull-requests/>`_,
   see :ref:`pull-requests`.
6. Add the release-note fragment, named with the number of the pull request,
   in a new commit (see :ref:`release-note-fragment`).

Pull requests are thoroughly reviewed before being accepted into the codebase.
If your pull request has conflicts with ``main``, merge the latest ``main``
into your branch, as described in :ref:`updating-a-pull-request`.


Discussion
----------

Development discussion takes place on GitHub, in the
`issue tracker <https://github.com/statsmodels/statsmodels/issues>`__ and in
pull requests. Open an issue to discuss a bug or a new feature before you
start work on a large pull request. Ask questions about using statsmodels on
`Stack Overflow <https://stackoverflow.com/questions/tagged/statsmodels>`__
with the ``statsmodels`` tag. The
`pystatsmodels mailing list <https://groups.google.com/g/pystatsmodels>`__
is also available for general discussion.

License
-------

statsmodels is released under
the `Modified (3-clause) BSD license <https://opensource.org/licenses/BSD-3-Clause>`_.

Contents
--------

.. toctree::
   :maxdepth: 1

   ai-policy
   git_notes
   maintainer_notes
   test_notes
   naming_conventions
   warnings-and-exceptions
   dataset_notes
   examples
   get_involved
   internal
   testing
