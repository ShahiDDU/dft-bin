#!/usr/bin/env python3
"""
wienflow_step01_structure.py

STEP 01 (terminal-first):
- Create a WIEN2k case directory
- Copy/import a CIF file
- Generate the master WIEN2k structure file: case.struct (via cif2struct if available)
- Optionally open case.struct in $EDITOR and/or view with XCrysDen

This script is INTERACTIVE by default (no required CLI args).
You can still pass --case/--cif/--workdir if you want to automate.

Notes:
- In WIEN2k, the "case" is usually the directory name. Many WIEN2k scripts assume you are inside
  the case directory and use that name for case.* files.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


# -----------------------------
# Terminal helpers (VASP-like)
# -----------------------------
def hr(char: str = "-", n: int = 78) -> str:
    return char * n


def ask(prompt: str, default: Optional[str] = None) -> str:
    if default is not None:
        s = input(f"{prompt} [{default}]: ").strip()
        return s if s else default
    return input(f"{prompt}: ").strip()


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    d = "Y/n" if default else "y/N"
    while True:
        s = input(f"{prompt} ({d}): ").strip().lower()
        if s == "":
            return default
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        print("Please answer y or n.")


def ask_choice(prompt: str, options: Sequence[Tuple[str, str]], default_index: int = 0) -> str:
    """
    options: list of (label, value)
    returns chosen value
    """
    if not options:
        raise ValueError("ask_choice(): empty options")

    while True:
        print(prompt)
        for i, (label, _) in enumerate(options, start=1):
            star = " *" if (i - 1) == default_index else ""
            print(f"  {i}. {label}{star}")
        s = input(f"Select 1-{len(options)} [{default_index+1}]: ").strip()
        if s == "":
            return options[default_index][1]
        try:
            idx = int(s)
        except ValueError:
            print("Please enter a number.")
            continue
        if 1 <= idx <= len(options):
            return options[idx - 1][1]
        print("Out of range.")


def eprint(msg: str) -> None:
    print(msg, file=sys.stderr)


def which(cmd: str) -> Optional[str]:
    return shutil.which(cmd)


def sanitize_case_name(name: str) -> str:
    """
    WIEN2k case names are typically simple folder/file stems (letters/numbers/_/-).
    We'll also strip spaces.
    """
    name = name.strip()
    name = name.replace(" ", "_")
    name = re.sub(r"[^A-Za-z0-9._-]+", "", name)
    return name


def run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None, check: bool = False) -> subprocess.CompletedProcess:
    """
    Run a command and stream output to the terminal (interactive-friendly).
    """
    cmd_str = " ".join(cmd)
    print(f"\n$ {cmd_str}")
    try:
        p = subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, check=check)
        return p
    except FileNotFoundError:
        raise FileNotFoundError(f"Command not found: {cmd[0]!r}. Make sure WIEN2k is in your PATH.")


def open_in_editor(path: Path) -> None:
    editor = os.environ.get("EDITOR", "").strip() or "nano"
    print(f"\nOpening in editor: {editor} {path}")
    subprocess.run([editor, str(path)], check=False)


# -----------------------------
# Core step: make case + import CIF
# -----------------------------
def create_case_directory(root: Path, case: str, force: bool = False) -> Path:
    case_dir = root / case
    if case_dir.exists():
        if not force:
            print(f"\nDirectory already exists: {case_dir}")
            if not ask_yes_no("Use this existing directory anyway?", default=False):
                raise SystemExit("Aborted by user.")
        else:
            print(f"\n[force] Using existing directory: {case_dir}")
    else:
        case_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nCreated directory: {case_dir}")
    return case_dir


def copy_cif_into_case(cif_path: Path, case_dir: Path, case: str, force: bool = False) -> Path:
    dest = case_dir / f"{case}.cif"
    if dest.exists() and not force:
        print(f"\nCIF already exists in case directory: {dest}")
        if ask_yes_no("Overwrite it?", default=False):
            shutil.copy2(cif_path, dest)
    else:
        shutil.copy2(cif_path, dest)
    print(f"Imported CIF -> {dest}")
    return dest


def _pick_newest(paths: List[Path]) -> Path:
    return max(paths, key=lambda p: p.stat().st_mtime)


def generate_struct_from_cif(case_dir: Path, case: str, cif_file: Path) -> Path:
    """
    Best-effort wrapper around WIEN2k's cif2struct.

    We don't assume a specific cif2struct syntax (varies across installations).
    Strategy:
      1) Snapshot existing *.struct
      2) Try a few common invocation patterns
      3) After running, detect which *.struct was created/updated
      4) Ensure final file is named case.struct

    Returns: Path to case.struct
    """
    target = case_dir / f"{case}.struct"

    if which("cif2struct") is None:
        raise FileNotFoundError(
            "cif2struct not found in PATH. "
            "You can still create case.struct using w2web StructGen or makestruct_lapw."
        )

    before = {p.resolve() for p in case_dir.glob("*.struct")}
    before_mtimes = {p: p.stat().st_mtime for p in case_dir.glob("*.struct")}

    # Try a few patterns; many installations accept: cif2struct <file.cif>
    tried: List[List[str]] = [
        ["cif2struct", cif_file.name],
        ["cif2struct", str(cif_file)],
        ["cif2struct"],  # fully interactive fallback
    ]

    print("\n" + hr("="))
    print("Generating WIEN2k structure (case.struct) from CIF via cif2struct")
    print("If cif2struct asks questions, answer them in the terminal.")
    print("Tip: when asked for RMT, start with large spheres but avoid overlaps; many users reduce by ~3%.")
    print(hr("="))

    for cmd in tried:
        p = run_cmd(cmd, cwd=case_dir, check=False)

        # If it returned 0, stop trying other patterns.
        if p.returncode == 0:
            break

        # Otherwise keep trying; some installations error out if file is not passed,
        # and then the next pattern may work.
        print(f"(cif2struct returned {p.returncode}; trying next pattern...)")

    # Find candidate struct outputs
    structs = list(case_dir.glob("*.struct"))
    if not structs:
        raise RuntimeError(
            "No *.struct file found after running cif2struct. "
            "Check cif2struct output above; you may need to run cif2struct manually in this directory."
        )

    # Prefer newly created/modified files
    candidates: List[Path] = []
    for p in structs:
        rp = p.resolve()
        if rp not in before:
            candidates.append(p)
        else:
            # updated?
            old = before_mtimes.get(p, 0.0)
            if p.stat().st_mtime > old + 1e-6:
                candidates.append(p)

    if not candidates:
        # nothing obviously new, pick newest anyway
        candidates = structs

    produced = _pick_newest(candidates)
    print(f"\nDetected struct file from cif2struct: {produced.name}")

    if produced.resolve() != target.resolve():
        print(f"Renaming/copying to WIEN2k case name: {target.name}")
        if target.exists():
            bak = target.with_suffix(target.suffix + f".bak_{int(time.time())}")
            shutil.copy2(target, bak)
            print(f"  Backup created: {bak.name}")
        # copy (safer than rename if produced is a generic shared name)
        shutil.copy2(produced, target)

    if not target.exists():
        raise RuntimeError("Expected case.struct was not created.")

    print(f"\nOK: {target}")
    return target


def step01_make_case_from_cif(
    case: Optional[str] = None,
    cif: Optional[str] = None,
    workdir: Optional[str] = None,
    force: bool = False,
) -> Path:
    print(hr("="))
    print("WIEN2k terminal workflow - STEP 01: case directory + CIF -> case.struct")
    print(hr("="))

    # Determine workdir
    default_root = Path.cwd()
    root = Path(workdir).expanduser().resolve() if workdir else default_root

    if not root.exists():
        if ask_yes_no(f"Work directory {root} does not exist. Create it?", default=True):
            root.mkdir(parents=True, exist_ok=True)
        else:
            raise SystemExit("Aborted (no workdir).")

    # CIF path
    if cif is None or cif.strip() == "":
        cif_in = ask("Path to CIF file", "")
    else:
        cif_in = cif.strip()

    cif_path = Path(cif_in).expanduser()
    if not cif_path.is_file():
        raise SystemExit(f"CIF file not found: {cif_path}")

    # Case name
    suggested_case = sanitize_case_name(case or cif_path.stem)
    if not suggested_case:
        suggested_case = "case1"

    case_name = sanitize_case_name(ask("WIEN2k case name (directory + file stem)", suggested_case))
    if not case_name:
        raise SystemExit("Invalid empty case name.")

    # Create dir and copy CIF
    case_dir = create_case_directory(root, case_name, force=force)
    cif_in_case = copy_cif_into_case(cif_path, case_dir, case_name, force=force)

    # Generate struct
    struct_path = generate_struct_from_cif(case_dir, case_name, cif_in_case)

    # Optional edit/view
    print("\nNext (recommended): check spheres/symmetry BEFORE init_lapw.")
    if ask_yes_no("Open case.struct in editor now?", default=False):
        open_in_editor(struct_path)

    # View with XCrysDen if present
    if which("xcrysden") is not None:
        if ask_yes_no("View structure with XCrysDen now?", default=False):
            # Typical usage: xcrysden --wien_struct case.struct
            subprocess.run(["xcrysden", "--wien_struct", struct_path.name], cwd=str(case_dir), check=False)
    else:
        print("XCrysDen not found in PATH (skipping view).")

    print("\n" + hr("-"))
    print("STEP 01 finished.")
    print(f"Case directory: {case_dir}")
    print("Next typical manual checks:")
    print(f"  cd {case_dir}")
    print("  x nn   # nearest neighbors (helps choose RMT, checks overlaps)")
    print("  x sgroup / x symmetry  # symmetry checks (optional, but recommended)")
    print(hr("-"))

    return case_dir


# -----------------------------
# CLI wrapper (optional, not required)
# -----------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wienflow_step01_structure.py",
        description="STEP 01: Create WIEN2k case dir and generate case.struct from CIF (interactive by default).",
    )
    p.add_argument("--case", default=None, help="Case name (directory + file stem). If omitted, prompted.")
    p.add_argument("--workdir", default=None, help="Root work directory where case folder will be created (default: cwd).")
    p.add_argument("--cif", default=None, help="Path to CIF file. If omitted, prompted.")
    p.add_argument("--force", action="store_true", help="Reuse/overwrite existing files without prompting where possible.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    step01_make_case_from_cif(case=args.case, cif=args.cif, workdir=args.workdir, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

