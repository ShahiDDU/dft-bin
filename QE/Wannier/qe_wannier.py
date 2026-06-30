#!/usr/bin/env python3
"""
QE_Wannier — combined interactive driver for Quantum ESPRESSO + Wannier90.

Mirrors the VASP_Wannier layout under /home/shahi/bin/VASP/Wannier/.
Dispatches to two underlying modules:

  1) wannier_qe_single.py   — single-folder Wannier setup, run, patch, plot.
                              (Was /home/shahi/bin/QE/W90/Wannier.py)

  2) wannier_qe_pressure.py — multi-pressure QE workflow generator
                              with Wannier mode enabled.
                              (Was /home/shahi/bin/QE/setup_bulk_pressure_wannier.py)

Standing rule: bugs found in either underlying module must be fixed in
/home/shahi/bin/QE/Wannier/, never just in a case folder.  See CHANGELOG.md.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SINGLE  = HERE / "wannier_qe_single.py"
PRESSURE = HERE / "wannier_qe_pressure.py"


MENU = """
================================================================
  QE_Wannier — Quantum ESPRESSO + Wannier90 interactive driver
================================================================
  Run from the case folder (containing pw.scf.in / espresso.* or a
  pre-existing Wannier subfolder).

  1) Prepare a fresh Wannier workflow from this QE/NanoLabo folder
     (auto-detects SOC, builds pw.scf.in / pw.nscf.in / seedname.win)

  2) Patch / validate an existing seedname.win in this folder
     (windows, mp_grid, kpoints block, fix common bugs)

  3) Run the 4-stage chain in this folder
     wannier90 -pp  ->  pw2wannier90  ->  wannier90  ->  postw90

  4) Plot Wannier bands and DOS from the current folder
     (uses wannier_qe_single.py plotting subcommand)

  5) Generate a multi-pressure QE+Wannier workflow tree from a base
     geometry (relax / SCF / NSCF / DOS / BANDS / Wannier per pressure)

  6) Show CHANGELOG (bug history of this tool)

  q) Quit
================================================================
"""


def run_single(extra_args):
    cmd = [sys.executable, str(SINGLE)] + list(extra_args)
    return subprocess.call(cmd)


def run_pressure(extra_args):
    cmd = [sys.executable, str(PRESSURE)] + list(extra_args)
    return subprocess.call(cmd)


def show_changelog():
    cl = HERE / "CHANGELOG.md"
    if cl.exists():
        subprocess.call([os.environ.get("PAGER", "less"), str(cl)])
    else:
        print("No CHANGELOG.md found in", HERE)


def menu_loop():
    while True:
        print(MENU)
        choice = input("Choose [1-6, q]: ").strip().lower()
        if choice in ("q", "quit", "exit", ""):
            return 0
        if choice == "1":
            # Prepare-from-QE: forward to wannier_qe_single with --prepare-from-qe .
            qe_dir = input("QE/NanoLabo folder [default: current dir]: ").strip() or "."
            outdir = input("Output Wannier folder [default: ./wannier]: ").strip() or "./wannier"
            args = ["--prepare-from-qe", qe_dir, "--outdir", outdir]
            extra = input("Extra flags (e.g. --soc on  --num-wann 116): ").strip()
            if extra:
                args += extra.split()
            run_single(args)
        elif choice == "2":
            args = []
            tmpl = input("Template .win to copy from (blank = skip): ").strip()
            if tmpl:
                args += ["--win-template", tmpl, "--fix-win-only"]
            else:
                args += ["--fix-win-only"]
            run_single(args)
        elif choice == "3":
            run_single([])  # default mode: detect & run chain in cwd
        elif choice == "4":
            # Plot-only mode is implemented inside wannier_qe_single; pass --plot-only.
            run_single(["--plot-only"])
        elif choice == "5":
            run_pressure([])
        elif choice == "6":
            show_changelog()
        else:
            print(f"Unrecognised choice: {choice!r}")


def main() -> int:
    # If any CLI args are given, treat them as a passthrough to wannier_qe_single
    # (so existing scripted callers keep working).
    if len(sys.argv) > 1:
        return run_single(sys.argv[1:])
    return menu_loop()


if __name__ == "__main__":
    sys.exit(main() or 0)
