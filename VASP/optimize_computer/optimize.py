#!/usr/bin/env python3
"""
Interactive launcher for VASP plotting scripts.

- Scans /home/shahi/bin/VASP/plot/ for *.py files
- Shows a numbered menu
- Runs the selected script using the current Python interpreter
- Keeps your current working directory (important for DOSCAR/EIGENVAL/etc.)

Usage:
  python3 vasp_plot_menu.py
  python3 vasp_plot_menu.py --dir /some/other/folder
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

SELF_PATH = Path(__file__).resolve()
DEFAULT_SCRIPT_DIR = Path("/home/shahi/bin/VASP/optimize_computer").expanduser().resolve()


def scan_py_files(script_dir: Path) -> List[Path]:
    """Return sorted list of .py files in script_dir (non-recursive)."""
    if not script_dir.is_dir():
        return []
    files = sorted([p for p in script_dir.iterdir() if p.is_file() and p.suffix == ".py" and p.resolve() != SELF_PATH])
    return files


def nice_name(p: Path) -> str:
    """Pretty display name for menu."""
    return p.name


def run_script(script_path: Path, extra_args: List[str]) -> int:
    """
    Run a python script with the current interpreter.
    Returns the process return code.
    """
    cmd = [sys.executable, str(script_path), *extra_args]
    print("\n" + "-" * 70)
    print(f"Running: {' '.join(shlex.quote(x) for x in cmd)}")
    print(f"CWD    : {Path.cwd()}")
    print("-" * 70 + "\n")
    try:
        completed = subprocess.run(cmd, check=False)
        return completed.returncode
    except FileNotFoundError:
        print(f"ERROR: Could not find script: {script_path}")
        return 127
    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C).")
        return 130


def print_menu(script_dir: Path, scripts: List[Path]) -> None:
    print("\n==================== VASP Plot Script Launcher ====================")
    print(f"Script folder: {script_dir}")
    print(f"Current CWD  : {Path.cwd()}")
    print("-------------------------------------------------------------------")
    if not scripts:
        print("No .py files found in the script folder.")
        print("-------------------------------------------------------------------")
        print("Commands: [r] refresh   [q] quit")
        return

    for i, s in enumerate(scripts, start=1):
        print(f"{i:3d}) {nice_name(s)}")

    print("-------------------------------------------------------------------")
    print("Commands:")
    print("  [number]  run that script")
    print("  a         run ALL scripts (in the listed order)")
    print("  r         refresh list")
    print("  q         quit")
    print("-------------------------------------------------------------------")


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive runner for .py scripts in a folder.")
    parser.add_argument(
        "--dir",
        dest="script_dir",
        default=str(DEFAULT_SCRIPT_DIR),
        help=f"Folder containing .py scripts (default: {DEFAULT_SCRIPT_DIR})",
    )
    args = parser.parse_args()

    script_dir = Path(args.script_dir).expanduser().resolve()
    scripts = scan_py_files(script_dir)

    # Main loop
    while True:
        print_menu(script_dir, scripts)
        choice = input("Select option: ").strip().lower()

        if choice in {"q", "quit", "exit"}:
            print("Bye.")
            return 0

        if choice in {"r", "refresh"}:
            scripts = scan_py_files(script_dir)
            continue

        if choice in {"a", "all"}:
            if not scripts:
                print("No scripts to run.")
                continue
            args_line = input("Extra arguments for ALL scripts (blank for none): ").strip()
            extra_args = shlex.split(args_line) if args_line else []
            for s in scripts:
                rc = run_script(s, extra_args)
                print(f"Exit code: {rc}")
            input("\nDone. Press Enter to return to menu...")
            continue

        # numeric selection
        try:
            idx = int(choice)
        except ValueError:
            print("Invalid input. Enter a number, or 'r', 'a', 'q'.")
            continue

        if idx < 1 or idx > len(scripts):
            print(f"Invalid number. Choose 1..{len(scripts)}.")
            continue

        selected = scripts[idx - 1]
        args_line = input("Extra arguments for this script (blank for none): ").strip()
        extra_args = shlex.split(args_line) if args_line else []

        rc = run_script(selected, extra_args)
        print(f"Exit code: {rc}")
        input("\nPress Enter to return to menu...")


if __name__ == "__main__":
    raise SystemExit(main())

