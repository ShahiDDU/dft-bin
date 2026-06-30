#!/usr/bin/env python3
"""
Interactive Quantum ESPRESSO workflow for LDOS (boxes) + PDOS + plotting.

It runs steps in the exact "show command -> type run" style:
  mpirun -np 4 pw.x -in scf.in | tee scf.out
  Type 'run' to execute ...

Basic steps included:
  1) SCF  (pw.x)
  2) NSCF (pw.x)
  3) LDOS in boxes (projwfc.x, tdosinboxes=.true.)
  4) PDOS (projwfc.x, tdosinboxes=.false.)
  5) sumpdos.x to sum PDOS channels for chosen atoms
  6) Plot PDOS + LDOS like the example gnuplot

Notes:
- pw.x and projwfc.x are often MPI-parallel -> run with mpirun -np N
- sumpdos.x is typically SERIAL; running it under mpirun -np N is NOT recommended.
"""

from __future__ import annotations

import glob
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple, List, Optional

# Plotting dependencies
try:
    import numpy as np
    import matplotlib.pyplot as plt
except ImportError:
    np = None
    plt = None


# ---------------------------
# Small utilities
# ---------------------------
def prompt(msg: str, default: Optional[str] = None) -> str:
    """Prompt user with a default value."""
    if default is None:
        s = input(msg).strip()
        return s
    s = input(f"{msg} [{default}]: ").strip()
    return s if s else default


def ask_run(step_name: str, cmd_printable: str) -> str:
    """
    Show command and ask user to type run/skip/quit.
    Returns: 'run' or 'skip' (exits program on quit).
    """
    print("\n" + "=" * 80)
    print(f"STEP: {step_name}")
    print("-" * 80)
    print(cmd_printable)
    print("-" * 80)
    while True:
        ans = input("Type 'run' to execute, 'skip' to skip, or 'quit' to stop: ").strip().lower()
        if ans in ("run", "skip"):
            return ans
        if ans in ("quit", "exit"):
            print("Exiting.")
            sys.exit(0)
        print("Please type exactly: run / skip / quit")


def run_with_tee(cmd_list: List[str], log_path: Path) -> None:
    """
    Execute a command, printing output to screen while also writing to log (like | tee).
    Raises RuntimeError on failure.
    """
    print(f"\n[EXEC] {' '.join(cmd_list)}")
    print(f"[LOG ] {log_path}")

    log_path.parent.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen(
        cmd_list,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )

    assert proc.stdout is not None
    with log_path.open("w", encoding="utf-8", errors="replace") as f:
        for line in proc.stdout:
            print(line, end="")
            f.write(line)

    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit code {rc}). See log: {log_path}")


def check_job_done(log_path: Path) -> None:
    """
    Simple sanity check: look for 'JOB DONE.' in QE output log.
    Prints warning if not found (does not stop).
    """
    try:
        txt = log_path.read_text(errors="replace")
    except Exception:
        print(f"[WARN] Could not read log file to check JOB DONE: {log_path}")
        return

    if "JOB DONE" not in txt:
        print(f"[WARN] 'JOB DONE' not found in {log_path}. Check for errors/warnings.")
    else:
        print(f"[OK]   JOB DONE found in {log_path}")


def parse_fermi_energy_ev(nscf_out: Path) -> float:
    """
    Extract Fermi energy from NSCF pw.x output (in eV).
    """
    text = nscf_out.read_text(errors="replace")

    patterns = [
        r"the\s+Fermi\s+energy\s+is\s+([-+]?\d+(\.\d+)?([eEdD][-+]?\d+)?)\s*ev",
        r"Fermi\s+energy\s+is\s+([-+]?\d+(\.\d+)?([eEdD][-+]?\d+)?)\s*ev",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            val = float(m.group(1).replace("D", "E").replace("d", "e"))
            print(f"[INFO] E_F parsed from {nscf_out}: {val:.6f} eV")
            return val

    # If not found, ask user (interactive)
    print(f"[WARN] Could not parse E_F from {nscf_out}.")
    ef = float(prompt("Enter Fermi energy E_F in eV", "0.0"))
    return ef


def read_numeric_table(path: Path):
    """
    Read whitespace numeric table, skipping non-numeric/comment lines.
    Returns numpy array.
    """
    if np is None:
        raise RuntimeError("numpy is not available; cannot read/plot data.")
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            continue
    if not rows:
        raise RuntimeError(f"No numeric data found in {path}")
    return np.array(rows, dtype=float)


# ---------------------------
# Box parsing (so we can compute normalization factor like 54 automatically)
# ---------------------------
def parse_boxes_from_projwfc_input(inp: Path) -> Dict[int, Dict[str, Tuple[int, int]]]:
    """
    Parse irmin/irmax definitions from a projwfc boxes input file.

    Returns:
      boxes[ibox]["x"] = (irmin_x, irmax_x)
      boxes[ibox]["y"] = (irmin_y, irmax_y)
      boxes[ibox]["z"] = (irmin_z, irmax_z)

    Works for lines like:
      irmin(1,4)= 1, irmax(1,4)=18, ...
    """
    text = inp.read_text(errors="replace")

    # maps: (axis_index, box_index) -> value
    irmin = {}
    irmax = {}

    # capture e.g. irmin(1,4)= 1
    for m in re.finditer(r"irmin\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(-?\d+)", text):
        axis = int(m.group(1))
        box = int(m.group(2))
        val = int(m.group(3))
        irmin[(axis, box)] = val

    for m in re.finditer(r"irmax\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(-?\d+)", text):
        axis = int(m.group(1))
        box = int(m.group(2))
        val = int(m.group(3))
        irmax[(axis, box)] = val

    boxes: Dict[int, Dict[str, Tuple[int, int]]] = {}
    for (_, box) in irmin.keys():
        boxes.setdefault(box, {})

    # axis 1->x, 2->y, 3->z
    axis_map = {1: "x", 2: "y", 3: "z"}

    for (axis, box), vmin in irmin.items():
        vmax = irmax.get((axis, box))
        if vmax is None:
            continue
        boxes[box][axis_map[axis]] = (vmin, vmax)

    return boxes


def box_points(box_xyz: Dict[str, Tuple[int, int]]) -> int:
    """
    Compute number of FFT grid points in box (inclusive indices):
      N = (xmax-xmin+1)*(ymax-ymin+1)*(zmax-zmin+1)
    """
    (xmin, xmax) = box_xyz["x"]
    (ymin, ymax) = box_xyz["y"]
    (zmin, zmax) = box_xyz["z"]
    nx = xmax - xmin + 1
    ny = ymax - ymin + 1
    nz = zmax - zmin + 1
    return nx * ny * nz


def compute_normalization_factor_from_input(box_inp: Path,
                                            small_box: int = 1, big_box: int = 4) -> float:
    """
    Compute the '54' normalization factor from the boxes input file.

    Example (your file):
      small box #1: 0..2, 0..2, 63..65 -> 3*3*3 = 27
      big   box #4: 1..18,1..27,63..65 -> 18*27*3 = 1458
      ratio = 1458/27 = 54
    """
    boxes = parse_boxes_from_projwfc_input(box_inp)
    if small_box not in boxes or big_box not in boxes:
        raise RuntimeError(f"Could not find box {small_box} or {big_box} in {box_inp}")

    n_small = box_points(boxes[small_box])
    n_big = box_points(boxes[big_box])
    ratio = n_big / n_small

    print(f"[INFO] Box#{small_box} points = {n_small}")
    print(f"[INFO] Box#{big_box} points = {n_big}")
    print(f"[INFO] Normalization factor = (big/small) = {ratio:g}")
    return ratio


# ---------------------------
# Plotting (like the gnuplot part)
# ---------------------------
def make_plots(
    ef: float,
    ldos_boxes_file: Path,
    pdos_al_sum: Path,
    pdos_as_sum: Path,
    out_ps: Path,
    out_png: Path,
    norm_factor: float,
    cols: Tuple[int, int, int, int, int, int],  # 1-indexed columns like gnuplot
) -> None:
    """
    Make three stacked plots (similar to your gnuplot section):
      1) PDOS: surface Al vs surface As
      2) LDOS: first vacuum layer (Above Al, Above As, Surface average)
      3) LDOS: second vacuum layer (Above Al, Above As, Surface average)

    Calculations included explicitly:
      x = E - E_F
      surface_average = (big_box_column) / norm_factor
    """
    if np is None or plt is None:
        raise RuntimeError("numpy/matplotlib not available; cannot plot.")

    # Read sumpdos outputs: assume col1=E(eV), col2=DOS
    al = read_numeric_table(pdos_al_sum)
    ase = read_numeric_table(pdos_as_sum)
    E_al, DOS_al = al[:, 0], al[:, 1]
    E_as, DOS_as = ase[:, 0], ase[:, 1]

    # ENERGY SHIFT:
    #   x = E - E_F
    x_al = E_al - ef
    x_as = E_as - ef

    # Read LDOS boxes file
    ldos = read_numeric_table(ldos_boxes_file)
    E = ldos[:, 0]
    x = E - ef

    # Columns are given 1-indexed like gnuplot; convert to 0-indexed for numpy:
    cA1, cAs1, cAvg1, cA2, cAs2, cAvg2 = (c - 1 for c in cols)

    # LDOS curves (no extra “magic”, exactly the math used in gnuplot):
    #   Above Al  = column
    #   Above As  = column
    #   Average   = column / norm_factor   (norm_factor ~ 54 in your case)
    ldos_A1 = ldos[:, cA1]
    ldos_As1 = ldos[:, cAs1]
    ldos_avg1 = ldos[:, cAvg1] / norm_factor

    ldos_A2 = ldos[:, cA2]
    ldos_As2 = ldos[:, cAs2]
    ldos_avg2 = ldos[:, cAvg2] / norm_factor

    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 11), sharex=True)

    axes[0].plot(x_al, DOS_al, label="Surface Al")
    axes[0].plot(x_as, DOS_as, label="Surface As")
    axes[0].set_title("Projected DOS")
    axes[0].set_ylabel("DOS (states/eV)")
    axes[0].legend(loc="upper left")
    axes[0].set_xlim(-5, 5)

    axes[1].plot(x, ldos_A1, label="Above Al")
    axes[1].plot(x, ldos_As1, label="Above As")
    axes[1].plot(x, ldos_avg1, label="Surface average")
    axes[1].set_title("Local DOS centered in the first vacuum layer")
    axes[1].set_ylabel("Local DOS (states/eV)")
    axes[1].legend(loc="upper left")
    axes[1].set_xlim(-5, 5)

    axes[2].plot(x, ldos_A2, label="Above Al")
    axes[2].plot(x, ldos_As2, label="Above As")
    axes[2].plot(x, ldos_avg2, label="Surface average")
    axes[2].set_title("Local DOS centered in the second vacuum layer")
    axes[2].set_xlabel("Energy - E_F (eV)")
    axes[2].set_ylabel("Local DOS (states/eV)")
    axes[2].legend(loc="upper left")
    axes[2].set_xlim(-5, 5)

    fig.tight_layout()
    fig.savefig(out_ps, format="ps")
    fig.savefig(out_png, dpi=200)
    print(f"[PLOT] Wrote: {out_ps}")
    print(f"[PLOT] Wrote: {out_png}")


# ---------------------------
# Main interactive flow
# ---------------------------
def main() -> None:
    print("\nInteractive QE workflow: SCF -> NSCF -> LDOS(boxes) -> PDOS -> sumpdos -> plot\n")

    # --- MPI prefix like "mpirun -np 4"
    mpi_prefix = prompt("MPI prefix (e.g. 'mpirun -np 4', blank for serial)", "mpirun -np 4")
    mpi_tokens = shlex.split(mpi_prefix) if mpi_prefix.strip() else []

    # --- executables (either in PATH or provide full path)
    pw = prompt("pw.x executable (name or full path)", "pw.x")
    projwfc = prompt("projwfc.x executable (name or full path)", "projwfc.x")
    sumpdos = prompt("sumpdos.x executable (name or full path)", "sumpdos.x")

    # -----------------------
    # STEP 1: SCF
    # -----------------------
    scf_in = prompt("SCF input file name", "scf.in")
    scf_out = prompt("SCF output log file name", "scf.out")

    cmd1_list = mpi_tokens + [pw, "-in", scf_in]
    cmd1_print = f"{mpi_prefix} {pw} -in {scf_in} | tee {scf_out}".strip()
    if ask_run("SCF (pw.x)", cmd1_print) == "run":
        run_with_tee(cmd1_list, Path(scf_out))
        check_job_done(Path(scf_out))

    # -----------------------
    # STEP 2: NSCF
    # -----------------------
    nscf_in = prompt("NSCF input file name", "nscf.in")
    nscf_out = prompt("NSCF output log file name", "nscf.out")

    cmd2_list = mpi_tokens + [pw, "-in", nscf_in]
    cmd2_print = f"{mpi_prefix} {pw} -in {nscf_in} | tee {nscf_out}".strip()
    if ask_run("NSCF (pw.x)", cmd2_print) == "run":
        run_with_tee(cmd2_list, Path(nscf_out))
        check_job_done(Path(nscf_out))

    # -----------------------
    # STEP 3: LDOS in boxes (projwfc)
    # -----------------------
    box_in = prompt("LDOS(boxes) input file (projwfc) name", "AlAs110.box.projwfc.in")
    box_out = prompt("LDOS(boxes) output log file name", "AlAs110.box.projwfc.out")

    cmd3_list = mpi_tokens + [projwfc, "-in", box_in]
    cmd3_print = f"{mpi_prefix} {projwfc} -in {box_in} | tee {box_out}".strip()
    if ask_run("LDOS in boxes (projwfc.x)", cmd3_print) == "run":
        run_with_tee(cmd3_list, Path(box_out))
        check_job_done(Path(box_out))

    # Expected LDOS output:
    ldos_boxes_file = prompt("LDOS boxes data file name (output of projwfc)", "AlAs110.ldos_boxes")

    # -----------------------
    # STEP 4: PDOS (projwfc)
    # -----------------------
    pdos_in = prompt("PDOS input file (projwfc) name", "AlAs110.projwfc.in")
    pdos_out = prompt("PDOS output log file name", "AlAs110.projwfc.out")

    cmd4_list = mpi_tokens + [projwfc, "-in", pdos_in]
    cmd4_print = f"{mpi_prefix} {projwfc} -in {pdos_in} | tee {pdos_out}".strip()
    if ask_run("PDOS (projwfc.x)", cmd4_print) == "run":
        run_with_tee(cmd4_list, Path(pdos_out))
        check_job_done(Path(pdos_out))

    # -----------------------
    # STEP 5: sumpdos (SUM PDOS channels)
    # -----------------------
    print("\nNOTE: sumpdos.x is usually SERIAL. We will run it WITHOUT mpirun.\n")

    default_pat1 = "AlAs110.pdos_atm#10(Al)_wfc*"
    default_out1 = "AlAs110.pdos_atm#10(Al)"
    default_pat2 = "AlAs110.pdos_atm#11(As)_wfc*"
    default_out2 = "AlAs110.pdos_atm#11(As)"

    pat1 = prompt("Pattern for Al atom PDOS channels to sum", default_pat1)
    out1 = prompt("Output file name for summed Al PDOS", default_out1)

    pat2 = prompt("Pattern for As atom PDOS channels to sum", default_pat2)
    out2 = prompt("Output file name for summed As PDOS", default_out2)

    files1 = sorted(glob.glob(pat1))
    files2 = sorted(glob.glob(pat2))

    if not files1:
        print(f"[WARN] No files match pattern: {pat1}")
    if not files2:
        print(f"[WARN] No files match pattern: {pat2}")

    # show "command like ..." for the user, but we execute safely using the expanded file list:
    cmd5a_print = f"{sumpdos} {pat1} | tee {out1}"
    cmd5b_print = f"{sumpdos} {pat2} | tee {out2}"

    if files1:
        if ask_run("sumpdos for Al PDOS", cmd5a_print) == "run":
            run_with_tee([sumpdos] + files1, Path(out1))

    if files2:
        if ask_run("sumpdos for As PDOS", cmd5b_print) == "run":
            run_with_tee([sumpdos] + files2, Path(out2))

    # -----------------------
    # STEP 6: Plot (Python)
    # -----------------------
    if np is None or plt is None:
        print("\n[SKIP] numpy/matplotlib not installed -> cannot plot.\n"
              "Install them or plot with gnuplot instead.")
        return

    nscf_out_for_ef = prompt("NSCF output file to read E_F from", nscf_out)
    ef = parse_fermi_energy_ev(Path(nscf_out_for_ef))

    # Columns in ldos_boxes (gnuplot example used 4,5,7 and 8,9,11)
    cols_str = prompt(
        "LDOS column numbers (1-indexed) as: A1 As1 Avg1 A2 As2 Avg2",
        "4 5 7 8 9 11"
    )
    cols = tuple(int(x) for x in cols_str.split())
    if len(cols) != 6:
        raise RuntimeError("You must provide exactly 6 integers for the LDOS columns.")

    # Normalization factor (54 in your case) computed from the box input file by default:
    try:
        norm = compute_normalization_factor_from_input(Path(box_in), small_box=1, big_box=4)
    except Exception as e:
        print(f"[WARN] Could not compute normalization from {box_in}: {e}")
        norm = float(prompt("Enter normalization factor for surface average (e.g. 54)", "54"))

    out_ps = prompt("Output plot PostScript file name", "AlAs110.box.projwfc.ps")
    out_png = prompt("Output plot PNG file name", "AlAs110.box.projwfc.png")

    cmd6_print = f"python3 (plot) -> {out_ps} and {out_png}"
    if ask_run("Plot PDOS + LDOS (Python)", cmd6_print) == "run":
        make_plots(
            ef=ef,
            ldos_boxes_file=Path(ldos_boxes_file),
            pdos_al_sum=Path(out1),
            pdos_as_sum=Path(out2),
            out_ps=Path(out_ps),
            out_png=Path(out_png),
            norm_factor=norm,
            cols=cols,
        )

    print("\nDONE.")
    print(f"LDOS file: {ldos_boxes_file}")
    print(f"PDOS sums: {out1}, {out2}")
    print(f"Plot:      {out_ps} (and {out_png})")
    print("\nTo visualize the boxes in XCrySDen:")
    print("  xcrysden --xsf AlAs110.box#1.xsf")


if __name__ == "__main__":
    main()
