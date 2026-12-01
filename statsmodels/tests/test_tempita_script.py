"""
Tests of the build script statsmodels/_build/tempita.py.

meson runs the script as a program for every .pyx.in and .pxi.in template, so
it is never imported and the folder is not installed (an editable install
cannot import ``statsmodels._build``). The tests find the script on disk and
run the command line in the current process, with the arguments that the
meson.build files use, so that the coverage of the script is measured.
"""

from pathlib import Path
import re
import runpy
import sys

import pytest

import statsmodels

TEMPITA = Path(statsmodels.__file__).parent / "_build" / "tempita.py"

if not TEMPITA.is_file():
    pytest.skip("The build scripts are not installed", allow_module_level=True)

pytest.importorskip("Cython.Tempita")


def run_script(monkeypatch, script, *args):
    """Run the script as a program: ``python script *args``."""
    monkeypatch.setattr(sys, "argv", [str(script), *args])
    runpy.run_path(str(script), run_name="__main__")


# A Tempita template: a code block that defines the data, and a loop
TEMPLATE = """\
{{py: dtypes = [("float", "s"), ("double", "d")]}}
{{for dtype, prefix in dtypes}}
cdef {{dtype}} {{prefix}}_twice({{dtype}} x):
    return 2 * x
{{endfor}}
"""
EXPECTED = """\
cdef float s_twice(float x):
    return 2 * x
cdef double d_twice(double x):
    return 2 * x
"""
OTHER_EXPECTED = "cdef int i_twice(int x):\n    return 2 * x\n"
OTHER_TEMPLATE = (
    "{{for dtype, prefix in [('int', 'i')]}}\n"
    "cdef {{dtype}} {{prefix}}_twice({{dtype}} x):\n"
    "    return 2 * x\n"
    "{{endfor}}\n"
)


@pytest.fixture
def tempita():
    return runpy.run_path(str(TEMPITA))


@pytest.fixture
def template(tmp_path):
    # Bytes, so that the line endings are the same on every platform
    path = tmp_path / "x.pyx.in"
    path.write_bytes(TEMPLATE.encode())
    return path


@pytest.mark.parametrize("as_path", [True, False], ids=["path", "str"])
def test_process_tempita(tempita, template, tmp_path, as_path):
    out = tmp_path / "x.pyx"
    tempita["process_tempita"](str(template), out if as_path else str(out))
    assert out.read_text() == EXPECTED
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.pyx", "x.pyx.in"]


def test_process_tempita_overwrites(tempita, template, tmp_path):
    out = tmp_path / "x.pyx"
    out.write_text("stale\n" * 100)
    tempita["process_tempita"](str(template), out)
    assert out.read_text() == EXPECTED


@pytest.fixture
def ascii_default_encoding(monkeypatch):
    # A file opened without an encoding uses the one of the locale. Make it
    # ASCII, as it is in a C locale or with PYTHONUTF8=0 on a platform whose
    # locale is not UTF-8.
    path_open = Path.open

    def open_ascii(self, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if encoding is None and "b" not in mode:
            encoding = "ascii"
        return path_open(self, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_ascii)


def test_process_tempita_non_ascii(tempita, tmp_path, ascii_default_encoding):
    # The template is read as UTF-8, and the output must be UTF-8 as well
    # whatever the locale, because Cython reads the generated file as UTF-8
    template = tmp_path / "x.pyx.in"
    template.write_bytes(
        b"# caf\xc3\xa9 {{for i in range(2)}}x{{i}} {{endfor}}\n# \xe2\x86\x92\n"
    )
    out = tmp_path / "x.pyx"
    tempita["process_tempita"](str(template), out)
    assert out.read_bytes() == b"# caf\xc3\xa9 x0 x1 \n# \xe2\x86\x92\n"


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_process_tempita_keeps_line_endings(tempita, tmp_path, eol):
    # A template checked out with CRLF must not give CR CR LF, and a template
    # with LF must not give CRLF, on Windows
    template = tmp_path / "x.pyx.in"
    template.write_bytes(b"a {{for i in range(2)}}x{{i}}{{endfor}}" + eol + b"b" + eol)
    out = tmp_path / "x.pyx"
    tempita["process_tempita"](str(template), out)
    assert out.read_bytes() == b"a x0x1" + eol + b"b" + eol


def test_cli_outfile(monkeypatch, tmp_path, template):
    # The meson.build files: tempita @INPUT@ --outfile @OUTPUT@
    out = tmp_path / "generated.pyx"
    monkeypatch.chdir(tmp_path)
    run_script(monkeypatch, TEMPITA, str(template), "--outfile", str(out))
    assert out.read_text() == EXPECTED
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "generated.pyx",
        "x.pyx.in",
    ]


@pytest.mark.parametrize("flag", ["-o", "--outdir"])
def test_cli_outdir(monkeypatch, tmp_path, template, flag):
    # The output is named after the template without ".in", in the folder,
    # which is relative to the current folder
    (tmp_path / "gen").mkdir()
    monkeypatch.chdir(tmp_path)
    run_script(monkeypatch, TEMPITA, str(template), flag, "gen")
    assert (tmp_path / "gen" / "x.pyx").read_text() == EXPECTED
    assert sorted(p.name for p in tmp_path.iterdir()) == ["gen", "x.pyx.in"]


def test_cli_outdir_absolute(monkeypatch, tmp_path, template):
    (tmp_path / "gen").mkdir()
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    run_script(monkeypatch, TEMPITA, str(template), "-o", str(tmp_path / "gen"))
    assert (tmp_path / "gen" / "x.pyx").read_text() == EXPECTED
    assert list((tmp_path / "cwd").iterdir()) == []


def test_cli_outfile_wins_over_outdir(monkeypatch, tmp_path, template):
    (tmp_path / "gen").mkdir()
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "chosen.pyx"
    run_script(
        monkeypatch,
        TEMPITA,
        str(template),
        "--outdir",
        "gen",
        "--outfile",
        str(out),
    )
    assert out.read_text() == EXPECTED
    assert list((tmp_path / "gen").iterdir()) == []


@pytest.mark.parametrize("flag", ["-i", "--ignore"])
def test_cli_ignore(monkeypatch, tmp_path, template, flag):
    # An input that only adds a dependency between meson targets: it is not
    # read, it need not exist
    out = tmp_path / "x.pyx"
    monkeypatch.chdir(tmp_path)
    run_script(
        monkeypatch,
        TEMPITA,
        str(template),
        flag,
        "no-such-file.txt",
        "--outfile",
        str(out),
    )
    assert out.read_text() == EXPECTED


def test_cli_other_template(monkeypatch, tmp_path):
    # The output depends on the template, not only on the loop above
    template = tmp_path / "other.pxd.in"
    template.write_bytes(OTHER_TEMPLATE.encode())
    monkeypatch.chdir(tmp_path)
    run_script(monkeypatch, TEMPITA, str(template), "-o", ".")
    assert (tmp_path / "other.pxd").read_text() == OTHER_EXPECTED


@pytest.mark.parametrize("name", ["template.txt", "template.pyx", "template.in.pyx"])
def test_cli_extension(monkeypatch, tmp_path, name):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=re.escape(f"Unexpected extension: {name}")):
        run_script(monkeypatch, TEMPITA, name, "--outfile", "out.pyx")
    assert list(tmp_path.iterdir()) == []


def test_cli_extension_checked_first(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(
        ValueError, match=re.escape("Unexpected extension: template.txt")
    ):
        run_script(monkeypatch, TEMPITA, "template.txt")


def test_cli_missing_output(monkeypatch, tmp_path, template):
    monkeypatch.chdir(tmp_path)
    match = "Missing `--outdir` or `--outfile` argument to tempita.py"
    with pytest.raises(ValueError, match=match):
        run_script(monkeypatch, TEMPITA, str(template))
    with pytest.raises(ValueError, match=match):
        run_script(monkeypatch, TEMPITA, str(template), "-i", "dep.txt")
    assert [p.name for p in tmp_path.iterdir()] == ["x.pyx.in"]
