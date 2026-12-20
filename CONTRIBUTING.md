# Contributing guidelines

This page explains how you can contribute to the development of
[statsmodels](https://statsmodels.org) by submitting patches, statistical tests, new
models, or examples.

[statsmodels](https://statsmodels.org) is developed on
[Github](https://github.com/statsmodels/statsmodels) using the
[Git](https://git-scm.com/) version control system.

## Submitting a Bug Report

- Include a short, self-contained code snippet that reproduces the
  problem
- Specify the statsmodels version used. You can do this with
  `sm.version.full_version`
- If the issue looks to involve other dependencies, also include the
  output of `sm.show_versions()`

## Making Changes to the Code

For a pull request to be accepted, you must meet the below requirements.
This greatly helps in keeping the job of maintaining and releasing the
software a shared effort.

- **One branch. One feature.** Branches are cheap and github makes it
  easy to merge and delete branches with a few clicks. Avoid the
  temptation to lump in a bunch of unrelated changes when working on a
  feature, if possible. This helps us keep track of what has changed
  when preparing a release.

- Commit messages should be clear and concise. This means a subject line
  of less than 80 characters, and, if necessary, a blank line followed
  by a commit message body. We have an [informal commit format
  standard](https://www.statsmodels.org/devel/dev/maintainer_notes.html#commit-comments)
  that we try to adhere to. You can see what this looks like in practice
  by `git log --oneline -n 10`. If your commit references or closes a
  specific issue, you can close it by mentioning it in the [commit
  message](https://help.github.com/articles/closing-issues-via-commit-messages).
  (*For maintainers*: These suggestions go for Merge commit comments
  too. These are partially the record for release notes.)

- Code submissions must always include tests. See our [notes on
  testing](https://www.statsmodels.org/devel/dev/test_notes.html).

- Each function, class, method, and attribute needs to be documented
  using docstrings. We conform to the [numpy docstring
  standard](https://numpydoc.readthedocs.io/en/latest/format.html#docstring-standard).

- If you are adding new functionality, you need to add it to the
  documentation by editing (or creating) the appropriate file in
  `docs/source`.

- Make sure your documentation changes parse correctly. Change into the
  top-level `docs/` directory and type:

      make clean
      make html

  Check that the build output does not have *any* warnings due to your
  changes.

- Finally, please add your changes to the release notes. Add a fragment file
  `docs/upcoming_changes/<PR number>.<section>.rst` with your bullets, as
  described in `docs/upcoming_changes/README.rst`. The fragments are collected
  into `docs/source/release/versionX.Y.Z.rst` at release time, so pull
  requests do not conflict there.

## Linting

Code must pass `ruff`, which is configured in `pyproject.toml`. From the root
of the repository, run

```bash
ruff check .
```

This command must pass without errors; the `Lint` workflow of the continuous
integration runs it on every pull request. Adding `--fix`
(`ruff check . --fix`) also corrects the problems that `ruff` can fix
automatically.

- Dependencies: `ruff`, in the `lint` dependency group. The `dev` group
  includes it, so `python -m pip install --group dev` installs it. To install
  only the linter, run `python -m pip install --group lint`.

## How to Submit a Pull Request

So you want to submit a patch to [statsmodels](https://statsmodels.org) but are not
too familiar with github? Here are the steps you need to take.

1.  [Fork](https://help.github.com/articles/fork-a-repo) the
    [statsmodels repository](https://github.com/statsmodels/statsmodels)
    on Github.
2.  Clone your fork and set up a development environment with an editable
    install of statsmodels, as described in the
    [testing notes](https://www.statsmodels.org/devel/dev/test_notes.html#setting-up-development-environment-locally).
3.  [Create a new feature branch](https://git-scm.com/book/en/Git-Branching-Basic-Branching-and-Merging).
    Each branch must be self-contained, with a single new feature or
    bugfix.
4.  Make sure that `ruff check .` and the test suite pass. Prior to
    submitting a PR you should always run pytest locally on the tests that
    your change affects. The standard command to run a single test file is:

    ```bash
    pytest path/to/test_file.py
    ```

    The continuous integration runs the whole test suite on every pull
    request.
5.  Document your changes by editing the appropriate file in
    `docs/source/`.
6.  Add an example. If it is a big, new feature please submit an example
    notebook by following [these instructions](https://www.statsmodels.org/devel/dev/examples.html).
7.  [Submit a pull request](https://help.github.com/articles/using-pull-requests).
    Keep the `AI Disclosure` section of the pull request template and tick
    exactly one of its boxes.
8.  Add the release-note fragment `docs/upcoming_changes/<PR number>.<section>.rst`
    in a new commit. The file name needs the number of the pull request, so
    add it right after you open the pull request.

## Discussion

Development discussion takes place on GitHub, in the
[issue tracker](https://github.com/statsmodels/statsmodels/issues) and in pull
requests. Open an issue to discuss a bug or a new feature before you start work
on a large pull request. Ask questions about using statsmodels on
[Stack Overflow](https://stackoverflow.com/questions/tagged/statsmodels) with
the `statsmodels` tag. The
[pystatsmodels mailing list](https://groups.google.com/g/pystatsmodels) is also
available for general discussion.

## Learn More

The `statsmodels` documentation's [developer page](https://www.statsmodels.org/stable/dev/index.html) offers much
more detailed information about the process.

## License

statsmodels is released under the [Modified (3-clause) BSD license](https://www.opensource.org/licenses/BSD-3-Clause).
