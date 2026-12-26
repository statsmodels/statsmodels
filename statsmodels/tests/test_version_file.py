import importlib.util
import os
from pathlib import Path
import runpy
import sys

import pytest

import statsmodels

GIT_VERSION = Path(statsmodels.__file__).parent / "_build" / "git_version.py"


@pytest.fixture(scope="module")
def git_version():
    pytest.importorskip("setuptools_scm")
    if not GIT_VERSION.exists():
        pytest.skip("The build scripts are not installed")
    spec = importlib.util.spec_from_file_location("sm_git_version", GIT_VERSION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_write_version_file(git_version, tmp_path):
    # The editable install rewrites the version file whenever a process imports
    # statsmodels, while other processes may import it at the same time. The
    # file must never be truncated: an unchanged file is not written again and
    # a changed one is replaced in one step.
    target = tmp_path / "_version.py"
    git_version.write_version_file(str(target), "1.2.3", (1, 2, 3))
    assert "__version__ = version = '1.2.3'" in target.read_text()

    old = 1_000_000_000
    os.utime(target, (old, old))
    git_version.write_version_file(str(target), "1.2.3", (1, 2, 3))
    assert target.stat().st_mtime == old

    file_id = target.stat().st_ino
    git_version.write_version_file(str(target), "1.2.4", (1, 2, 4))
    assert "__version__ = version = '1.2.4'" in target.read_text()
    assert target.stat().st_ino != file_id
    assert [p.name for p in tmp_path.iterdir()] == ["_version.py"]


SCM_VERSION = "0.16.0.dev3154+g575ec7e77"
SCM_VERSION_FIELDS = (0, 16, 0, "dev3154", "g575ec7e77")

# (version as setuptools_scm reports it, version_tuple), written by hand from
# PEP 440: the release numbers, then a non-zero epoch as "<epoch>!", the pre
# release as "a1"/"b1"/"rc1", "post<N>", "dev<N>" and the local version.
VERSIONS = [
    pytest.param("1.2.3", (1, 2, 3), id="release"),
    pytest.param("0.16", (0, 16), id="two-part-release"),
    pytest.param("0.16.0", (0, 16, 0), id="release-0.16.0"),
    pytest.param("1!2.0", ("1!", 2, 0), id="epoch"),
    pytest.param("0!2.0", (2, 0), id="zero-epoch-is-dropped"),
    pytest.param("0.16.0a1", (0, 16, 0, "a1"), id="alpha"),
    pytest.param("0.16.0b2", (0, 16, 0, "b2"), id="beta"),
    pytest.param("0.16.0rc3", (0, 16, 0, "rc3"), id="release-candidate"),
    pytest.param("1.0a0", (1, 0, "a0"), id="pre-number-zero"),
    pytest.param("0.16.0.post4", (0, 16, 0, "post4"), id="post"),
    pytest.param("1.0.post0", (1, 0, "post0"), id="post-number-zero"),
    pytest.param("0.16.0.dev3154", (0, 16, 0, "dev3154"), id="dev"),
    pytest.param("1.0.dev0", (1, 0, "dev0"), id="dev-number-zero"),
    pytest.param(
        "0.16.0+g1234.d20261130",
        (0, 16, 0, "g1234.d20261130"),
        id="local",
    ),
    pytest.param(SCM_VERSION, SCM_VERSION_FIELDS, id="dev-local"),
    pytest.param("1.0rc1.post5", (1, 0, "rc1", "post5"), id="pre-post"),
    pytest.param(
        "1!2.0a1.post2.dev3+g1.d2",
        ("1!", 2, 0, "a1", "post2", "dev3", "g1.d2"),
        id="all-fields",
    ),
    # The string is returned as setuptools_scm gave it, the tuple is
    # normalized
    pytest.param("1.0.0-alpha.1", (1, 0, 0, "a1"), id="unnormalized-spelling"),
]


@pytest.fixture
def setuptools_scm(git_version):
    # git_version skips the tests when setuptools_scm is missing
    return pytest.importorskip("setuptools_scm")


@pytest.fixture
def scm_calls(setuptools_scm, monkeypatch):
    """Make setuptools_scm.get_version report SCM_VERSION, keep the calls."""
    calls = []

    def fake_get_version(**kwargs):
        calls.append(kwargs)
        return SCM_VERSION

    monkeypatch.setattr(setuptools_scm, "get_version", fake_get_version)
    return calls


def run_script(monkeypatch, script, *args):
    """Run the script as a program: ``python script *args``."""
    monkeypatch.setattr(sys, "argv", [str(script), *args])
    runpy.run_path(str(script), run_name="__main__")


def check_version_file(path, version, version_fields):
    """Execute a written version file and compare all of its names."""
    namespace = runpy.run_path(str(path))
    assert namespace["__version__"] == version
    assert namespace["version"] == version
    assert namespace["__version_tuple__"] == version_fields
    assert namespace["version_tuple"] == version_fields
    assert namespace["__all__"] == [
        "__version__",
        "__version_tuple__",
        "version",
        "version_tuple",
    ]


@pytest.mark.parametrize("version, expected", VERSIONS)
def test_get_version(git_version, setuptools_scm, monkeypatch, version, expected):
    calls = []

    def fake_get_version(**kwargs):
        calls.append(kwargs)
        return version

    monkeypatch.setattr(setuptools_scm, "get_version", fake_get_version)
    assert git_version.get_version() == (version, expected)
    # setuptools_scm is asked about the repository that holds the script, three
    # folders above it (statsmodels/_build/git_version.py)
    assert list(calls[0]) == ["root"]
    assert Path(calls[0]["root"]).samefile(Path(statsmodels.__file__).parent.parent)


@pytest.mark.parametrize("version, fields", VERSIONS)
def test_write_version_file_fields(git_version, tmp_path, version, fields):
    path = tmp_path / "_version.py"
    git_version.write_version_file(str(path), version, fields)
    check_version_file(path, version, fields)
    assert [p.name for p in tmp_path.iterdir()] == ["_version.py"]


def test_write_version_file_last_line(git_version, tmp_path):
    # The file ends with the version tuple and a newline, not with a line of
    # spaces and no newline
    path = tmp_path / "_version.py"
    git_version.write_version_file(str(path), "1.2.3", (1, 2, 3))
    text = path.read_text()
    assert text.endswith("\n")
    assert text.splitlines()[-1] == "__version_tuple__ = version_tuple = (1, 2, 3)"


def test_write_version_file_unchanged(git_version, tmp_path):
    # An editable install runs the script whenever statsmodels is imported, so
    # an unchanged file must not be written again.
    write = git_version.write_version_file
    path = tmp_path / "_version.py"
    write(str(path), "1.2.3", (1, 2, 3))
    old = 10**18  # a whole second in 2001, in ns
    os.utime(path, ns=(old, old))
    write(str(path), "1.2.3", (1, 2, 3))
    assert path.stat().st_mtime_ns == old
    check_version_file(path, "1.2.3", (1, 2, 3))
    assert [p.name for p in tmp_path.iterdir()] == ["_version.py"]


@pytest.mark.parametrize(
    "version, fields",
    [("1.2.4", (1, 2, 3)), ("1.2.3", (1, 2, 4)), ("1.2.4", (1, 2, 4))],
    ids=["version", "tuple", "both"],
)
def test_write_version_file_changed(git_version, tmp_path, version, fields):
    write = git_version.write_version_file
    path = tmp_path / "_version.py"
    write(str(path), "1.2.3", (1, 2, 3))
    old = 10**18
    os.utime(path, ns=(old, old))
    write(str(path), version, fields)
    check_version_file(path, version, fields)
    assert path.stat().st_mtime_ns != old
    assert [p.name for p in tmp_path.iterdir()] == ["_version.py"]


def test_write_version_file_replace_fails(git_version, tmp_path, monkeypatch):
    # A reader must never see a partial file, and nothing is left behind when
    # the final step fails
    write = git_version.write_version_file
    path = tmp_path / "_version.py"
    write(str(path), "1.2.3", (1, 2, 3))
    temporary = []

    def fail_replace(self, target):
        temporary.append(self.name)
        raise OSError("cannot replace")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="cannot replace"):
        write(str(path), "1.2.4", (1, 2, 4))
    # Written next to the target, under a name that no other process uses
    assert temporary == [f"_version.py.{os.getpid()}.tmp"]
    check_version_file(path, "1.2.3", (1, 2, 3))
    assert [p.name for p in tmp_path.iterdir()] == ["_version.py"]


def test_write_version_file_missing_folder(git_version, tmp_path):
    # Nothing was created, so there is no temporary file to remove
    path = tmp_path / "missing" / "_version.py"
    with pytest.raises(FileNotFoundError):
        git_version.write_version_file(str(path), "1.2.3", (1, 2, 3))
    assert list(tmp_path.iterdir()) == []


def test_cli_prints_version(monkeypatch, tmp_path, capsys, scm_calls):
    # meson.build: run_command(['statsmodels/_build/git_version.py'])
    monkeypatch.chdir(tmp_path)
    run_script(monkeypatch, GIT_VERSION)
    captured = capsys.readouterr()
    assert captured.out == SCM_VERSION + "\n"
    assert captured.err == ""
    assert len(scm_calls) == 1
    assert list(tmp_path.iterdir()) == []


def test_cli_meson_dist_without_write_prints_version(
    monkeypatch, tmp_path, capsys, scm_calls
):
    monkeypatch.chdir(tmp_path)
    run_script(monkeypatch, GIT_VERSION, "--meson-dist")
    assert capsys.readouterr().out == SCM_VERSION + "\n"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["_version.py", "gen/_version.py"])
def test_cli_write_relative(monkeypatch, tmp_path, capsys, scm_calls, name):
    # statsmodels/meson.build: custom_target 'generate-version' runs
    # git_version.py --write @OUTPUT@, a path relative to the build folder
    build = tmp_path / "build"
    (build / "gen").mkdir(parents=True)
    monkeypatch.chdir(build)
    run_script(monkeypatch, GIT_VERSION, "--write", name)
    assert capsys.readouterr().out == ""
    check_version_file(build / name, SCM_VERSION, SCM_VERSION_FIELDS)
    assert [p.name for p in tmp_path.iterdir()] == ["build"]


@pytest.mark.parametrize("absolute", [True, False], ids=["absolute", "relative"])
def test_cli_write_outside_cwd(monkeypatch, tmp_path, capsys, scm_calls, absolute):
    # The file is written where it was asked to, also when it is outside the
    # current folder
    build = tmp_path / "build"
    out = tmp_path / "out"
    build.mkdir()
    out.mkdir()
    monkeypatch.chdir(build)
    name = str(out / "_version.py") if absolute else "../out/_version.py"
    run_script(monkeypatch, GIT_VERSION, "--write", name)
    assert capsys.readouterr().out == ""
    check_version_file(out / "_version.py", SCM_VERSION, SCM_VERSION_FIELDS)
    assert list(build.iterdir()) == []


def test_cli_write_other_drive(monkeypatch, tmp_path, capsys, scm_calls):
    # os.path.relpath raises ValueError on Windows when the file and the
    # current folder are on different drives, and the file must be written
    # at the path that was given
    def relpath(path, start=None):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    build = tmp_path / "build"
    out = tmp_path / "out"
    build.mkdir()
    out.mkdir()
    monkeypatch.chdir(build)
    monkeypatch.setattr(os.path, "relpath", relpath)
    run_script(monkeypatch, GIT_VERSION, "--write", str(out / "_version.py"))
    assert capsys.readouterr().out == ""
    check_version_file(out / "_version.py", SCM_VERSION, SCM_VERSION_FIELDS)
    assert list(build.iterdir()) == []


@pytest.mark.parametrize("cwd", ["root", "elsewhere"])
def test_cli_meson_dist_root(monkeypatch, tmp_path, capsys, scm_calls, cwd):
    # statsmodels/meson.build: meson.add_dist_script(['_build/git_version.py',
    # '--meson-dist', '--write', 'statsmodels/_version.py']), run with the
    # environment variable MESON_DIST_ROOT set to the folder of the sdist
    dist = tmp_path / "dist"
    (dist / "statsmodels").mkdir(parents=True)
    (tmp_path / "build").mkdir()
    monkeypatch.setenv("MESON_DIST_ROOT", str(dist))
    monkeypatch.chdir(tmp_path if cwd == "root" else tmp_path / "build")
    run_script(
        monkeypatch,
        GIT_VERSION,
        "--meson-dist",
        "--write",
        "statsmodels/_version.py",
    )
    assert capsys.readouterr().out == ""
    check_version_file(
        dist / "statsmodels" / "_version.py", SCM_VERSION, SCM_VERSION_FIELDS
    )
    assert list((tmp_path / "build").iterdir()) == []


def test_cli_meson_dist_without_root(monkeypatch, tmp_path, capsys, scm_calls):
    # Without MESON_DIST_ROOT the path stays relative to the current folder
    (tmp_path / "statsmodels").mkdir()
    monkeypatch.delenv("MESON_DIST_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    run_script(
        monkeypatch,
        GIT_VERSION,
        "--meson-dist",
        "--write",
        "statsmodels/_version.py",
    )
    assert capsys.readouterr().out == ""
    check_version_file(
        tmp_path / "statsmodels" / "_version.py", SCM_VERSION, SCM_VERSION_FIELDS
    )
