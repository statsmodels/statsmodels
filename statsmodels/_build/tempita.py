#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

import Cython.Tempita


def process_tempita(fromfile, outfile):
    """Process tempita templated file and write out the result.

    The template file is expected to end in `.in` (for example `.c.in` or
    `.pyx.in`). `main` names the output after it: processing `template.c.in`
    generates `template.c`.

    Parameters
    ----------
    fromfile : str or path-like
        The template.
    outfile : str or path-like
        The file to write. It is replaced if it exists.
    """
    from_filename = Cython.Tempita.Template.from_filename
    template = from_filename(fromfile, encoding=sys.getdefaultencoding())

    content = template.substitute()

    # The template is decoded as UTF-8 above and Cython reads the output as
    # UTF-8, not in the encoding of the locale. Text mode would also turn the
    # line endings of the template into those of the platform (a CRLF
    # template gave CR CR LF on Windows).
    with Path(outfile).open("w", encoding="utf-8", newline="") as f:
        f.write(content)


def main():
    """Process the template given on the command line.

    The output is `--outfile`, or the template without ".in" in `--outdir`
    (`--outfile` is used if both are given).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("infile", type=str, help="Path to the input file")
    parser.add_argument("-o", "--outdir", type=str, help="Path to the output directory")
    parser.add_argument(
        "--outfile",
        type=str,
        help="Path to the output file (use either this or outdir)",
    )
    parser.add_argument(
        "-i",
        "--ignore",
        type=str,
        help="An ignored input - may be useful to add a "
        "dependency between custom targets",
    )
    args = parser.parse_args()

    if not args.infile.endswith(".in"):
        raise ValueError(f"Unexpected extension: {args.infile}")

    if not (args.outdir or args.outfile):
        raise ValueError("Missing `--outdir` or `--outfile` argument to tempita.py")

    if args.outfile:
        outfile = args.outfile
    else:
        outdir_abs = Path.cwd() / args.outdir
        outfile = outdir_abs / Path(args.infile).stem

    process_tempita(args.infile, outfile)


if __name__ == "__main__":
    main()
