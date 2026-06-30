#!/usr/bin/env python3
"""
qe_fatband_plotband_workflow_interactive.py

Interactive (step-by-step) Quantum ESPRESSO workflow to generate a "projected band"
(color-by-weight) plot using:

  pw.x        (SCF)
  pw.x        (BANDS on k-path)
  projwfc.x   (projections, produces <filproj>.projwfc_up)
  bands.x     (produces <filband>)
  plotband.x  (reads <filband> and <filband>.proj)
  gnuplot     (plots <plotband_out>.all to PNG with palette)

Key features requested by the user:
- Search inputs in the folder: espresso.scf.in and espresso.band.in (fallback patterns supported)
- Generate the other needed input files using PREFIX and OUTDIR from scf.in
- KEEP THE SAME OUTDIR for ALL generated .in files (taken from scf.in)
- DO NOT run everything automatically: prompt before each execution step
- Parse Fermi energy from SCF output; ask if missing
- (Optional) Auto-group projwfc states by orbital (s/p/d/f) and let user pick which to color
- Generate gnuplot script with k-labels when possible (from K_POINTS {crystal_b} in band.in)

Outputs (default base name from scf input name, e.g. espresso.scf.in -> "espresso"):
- <base>.fatband.projwfc.in
- <base>.fatband.bandsx.in
- <base>.fatband.plotband.in
- <base>.gnuplot
- <base>.projbands.all
- <base>.projbands.png

Usage:
  python qe_fatband_plotband_workflow_interactive.py --path .

Common:
  python qe_fatband_plotband_workflow_interactive.py --path . --np 8 --mpirun mpirun
"""

from __future__ import annotations
import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ----------------------------- parsing helpers -----------------------------

_RE_STR = r"""['"]([^'"]+)['"]"""
_RE_NUM = r"""([-+]?\d+(?:\.\d+)?(?:[eEdD][-+]?\d+)?)"""


def _read_text(path: Path) -> str:
    return path.read_text(errors="ignore")


def _find_var_in_control(text: str, var: str) -> Optional[str]:
    """
    Find variables like prefix='Pt', outdir='./tmp' in QE input text.
    Works across &control/&system/&electrons blocks.
    """
    # Accept: var = 'x' or var='x' or var = "x" (case-insensitive)
    pat = re.compile(rf"\b{re.escape(var)}\s*=\s*{_RE_STR}", re.IGNORECASE)
    m = pat.search(text)
    return m.group(1).strip() if m else None


def _strip_trailing_slash(s: str) -> str:
    return s[:-1] if s.endswith("/") else s


def _find_default_base(scf_in: Path) -> str:
    name = scf_in.name
    if name.endswith(".scf.in"):
        return name[:-len(".scf.in")]
    # fallback: strip .in
    return scf_in.stem


def _guess_inputs(folder: Path) -> Tuple[Path, Path]:
    """Return (scf_in, band_in). Prefer espresso.scf.in / espresso.band.in."""
    scf_candidates = []
    band_candidates = []
    preferred_scf = folder / "espresso.scf.in"
    preferred_band = folder / "espresso.band.in"
    if preferred_scf.exists():
        scf_candidates.append(preferred_scf)
    scf_candidates += sorted(folder.glob("*.scf.in"))
    scf_candidates += sorted(folder.glob("*scf*.in"))

    if preferred_band.exists():
        band_candidates.append(preferred_band)
    band_candidates += sorted(folder.glob("*.band.in"))
    band_candidates += sorted(folder.glob("*band*.in"))

    # remove duplicates while preserving order
    def uniq(seq):
        seen = set()
        out = []
        for p in seq:
            rp = str(p.resolve())
            if rp not in seen:
                out.append(p)
                seen.add(rp)
        return out

    scf_candidates = uniq([p for p in scf_candidates if p.is_file()])
    band_candidates = uniq([p for p in band_candidates if p.is_file()])

    if not scf_candidates:
        raise FileNotFoundError(f"No SCF input found in {folder} (looked for espresso.scf.in, *.scf.in, *scf*.in)")
    if not band_candidates:
        raise FileNotFoundError(f"No BAND input found in {folder} (looked for espresso.band.in, *.band.in, *band*.in)")

    # If multiple, pick the preferred ordering (first in list)
    return scf_candidates[0], band_candidates[0]


def _ask_action(prompt: str, default: str = "run") -> str:
    """
    Prompt like NanoLabo screenshot: [Enter]=run [s]=skip [q]=quit
    Returns: "run" | "skip" | "quit"
    """
    mapping = {"": "run", "s": "skip", "q": "quit", "r": "run"}
    s = input(prompt).strip().lower()
    return mapping.get(s, default)


def _print_step_header(step_no: int, total: int, title: str, workdir: Path, exe: str, infile: Optional[Path], logfile: Optional[Path]) -> None:
    bar = "=" * 79
    print(bar)
    print(f"Step {step_no}/{total}: {title}")
    print(f"  Working dir : {workdir}")
    print(f"  Executable  : {exe}")
    if infile is not None:
        print(f"  Input file  : {infile.name}")
    if logfile is not None:
        print(f"  Log file    : {logfile.name}")
    print(bar)


def _which(exe: str) -> Optional[str]:
    return shutil.which(exe)


def _run_and_tee(cmd: List[str], cwd: Path, log_path: Path, stdin_path: Optional[Path] = None) -> int:
    """
    Run command, tee stdout+stderr to console and log file.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="ignore") as logf:
        if stdin_path is not None:
            stdin_f = open(stdin_path, "r", encoding="utf-8", errors="ignore")
        else:
            stdin_f = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdin=stdin_f,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                logf.write(line)
            proc.wait()
            return int(proc.returncode)
        finally:
            if stdin_f is not None:
                stdin_f.close()


def _parse_fermi_from_pw_output(pw_out: Path) -> Optional[float]:
    """
    Try to parse the Fermi energy from pw.x output.
    Typical line: "the Fermi energy is  17.7097 ev"
    """
    text = _read_text(pw_out)
    # QE uses "ev" in lower case usually, but be forgiving
    m = re.search(rf"Fermi\s+energy\s+is\s+{_RE_NUM}\s*e?v", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1).replace("D", "E").replace("d", "e"))
        except ValueError:
            return None
    # Some outputs have "the Fermi energy is"
    m = re.search(rf"the\s+Fermi\s+energy\s+is\s+{_RE_NUM}", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1).replace("D", "E").replace("d", "e"))
        except ValueError:
            return None
    return None



def _parse_fermi_from_any_text(text: str) -> Optional[float]:
    """
    Try a variety of patterns to extract EF from arbitrary QE-related logs or data files.
    This is useful when EF is not present in the SCF log but is available in e.g. espresso.dos.
    """
    patterns = [
        rf"Fermi\s+energy\s+is\s+{_RE_NUM}",
        rf"the\s+Fermi\s+energy\s+is\s+{_RE_NUM}",
        rf"E[-_ ]?Fermi\s*=\s*{_RE_NUM}",
        rf"\bEF\s*=\s*{_RE_NUM}",
        rf"\befermi\s*=\s*{_RE_NUM}",
        rf"\bEfermi\s*=\s*{_RE_NUM}",
        rf"fermi\s*level\s*[:=]\s*{_RE_NUM}",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1).replace("D", "E").replace("d", "e"))
            except Exception:
                continue
    return None


def _parse_fermi_from_file(path: Path) -> Optional[float]:
    try:
        return _parse_fermi_from_any_text(_read_text(path))
    except Exception:
        return None


@dataclass
class ProjState:
    idx: int
    element: str
    l: Optional[int]  # angular momentum (0=s,1=p,2=d,3=f)
    j: Optional[float]  # SOC total angular momentum if present


def _parse_projwfc_states(projwfc_out: Path) -> List[ProjState]:
    """
    Parse 'state #' lines printed by projwfc.x output to map state index -> (element, l, j).

    Examples vary, but common patterns are:
      state #  11: atom   1 (Pt ), wfc  5 (l=2 j=1.5 m_j=-1.5)
      state #   2: atom   1 (Si ), wfc  2 (l=1 m= 1)
    """
    states: List[ProjState] = []
    text = _read_text(projwfc_out).splitlines()
    for line in text:
        if "state #" not in line:
            continue
        # Extract state number
        m_idx = re.search(r"state\s*#\s*([0-9]+)", line)
        if not m_idx:
            continue
        idx = int(m_idx.group(1))
        # Extract element symbol in parentheses
        m_el = re.search(r"\(\s*([A-Za-z]{1,3})\s*\)", line)
        element = m_el.group(1) if m_el else "X"
        # l=
        m_l = re.search(r"l\s*=\s*([0-9]+)", line)
        l_val = int(m_l.group(1)) if m_l else None
        # j=
        m_j = re.search(r"j\s*=\s*([-0-9.]+)", line)
        j_val = float(m_j.group(1)) if m_j else None
        states.append(ProjState(idx=idx, element=element, l=l_val, j=j_val))
    # de-dup by idx (keep first)
    seen = set()
    out: List[ProjState] = []
    for s in states:
        if s.idx in seen:
            continue
        seen.add(s.idx)
        out.append(s)
    return out


def _orbital_label(l: int) -> str:
    return {0: "s", 1: "p", 2: "d", 3: "f", 4: "g", 5: "h"}.get(l, f"l{l}")


def _group_states_by_orbital(states: List[ProjState]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for st in states:
        if st.l is None:
            continue
        key = _orbital_label(st.l)
        groups.setdefault(key, []).append(st.idx)
    for k in list(groups.keys()):
        groups[k] = sorted(set(groups[k]))
    return groups


def _choose_orbital_group(groups: Dict[str, List[int]]) -> List[int]:
    """
    Ask user to choose which orbital group to plot. Returns list of state indices.
    """
    if not groups:
        print("[warn] Could not find any (l=...) states in projwfc output; you must enter indices manually.")
        txt = input("Enter state indices for plotband (e.g. '11 12'): ").strip()
        return [int(x) for x in txt.split() if x.isdigit()]

    keys = sorted(groups.keys(), key=lambda x: ["s", "p", "d", "f", "g", "h"].index(x) if x in ["s","p","d","f","g","h"] else 99)
    print("\nAvailable orbital groups (from projwfc output):")
    for i, k in enumerate(keys, 1):
        print(f"  {i}) {k:>2}  -> {len(groups[k])} state(s): {groups[k]}")
    print("  m) manual indices (type your own list)")
    choice = input("Choose orbital group to color by [default=d if available]: ").strip().lower()

    if choice == "" and "d" in groups:
        return groups["d"]
    if choice == "" and keys:
        return groups[keys[0]]
    if choice == "m":
        txt = input("Enter state indices for plotband (e.g. '11 12'): ").strip()
        return [int(x) for x in txt.split() if re.fullmatch(r"[0-9]+", x)]
    # numeric menu
    if re.fullmatch(r"[0-9]+", choice):
        idx = int(choice)
        if 1 <= idx <= len(keys):
            return groups[keys[idx-1]]
    # direct label
    if choice in groups:
        return groups[choice]
    print("[warn] Unrecognized choice; falling back to manual.")
    txt = input("Enter state indices for plotband (e.g. '11 12'): ").strip()
    return [int(x) for x in txt.split() if re.fullmatch(r"[0-9]+", x)]


# ----------------------------- input generators -----------------------------

def write_projwfc_in(path: Path, prefix: str, outdir: str, base: str) -> None:
    """
    Create projwfc input for fatband projections (compatible with Pt example).
    We keep outdir from scf.in exactly.
    """
    filproj = f"{base}.proj.dat"
    filpdos = f"{base}.k"  # will create k-resolved pdos files, harmless
    txt = f""" &projwfc
    outdir='{outdir}'
    prefix='{prefix}'
    ngauss=0, degauss=0.036748
    DeltaE=0.01
    kresolveddos=.true.
    filpdos='{filpdos}'
    lsym = .FALSE.,
    filproj = '{filproj}'
 /
"""
    path.write_text(txt)


def write_bandsx_in(path: Path, prefix: str, outdir: str, base: str) -> str:
    """
    Create bands.x input.
    Returns filband filename.
    """
    filband = f"{base}.bands.dat"
    txt = f""" &bands
    prefix = '{prefix}',
    outdir = '{outdir}',
    lsym = .TRUE.,
    filband = '{filband}',
 /
"""
    path.write_text(txt)
    return filband


def write_plotband_in(path: Path, filband: str, state_indices: List[int], emin_abs: float, emax_abs: float,
                      outroot: str, ef: float, delta_e: float = 2.0) -> None:
    """
    Create plotband.x input.
    This matches the style of pt.plotband.in you shared.

    Lines:
      filband
      state indices ...
      emin emax            (absolute energies, eV)
      outroot              (plotband output prefix)
      outroot.ps           (postscript output)
      ef                   (Fermi energy)
      delta_e  ef          (tick step and reference energy)
    """
    states_line = " ".join(str(i) for i in state_indices) if state_indices else ""
    psfile = f"{outroot}.ps"
    txt = f"""{filband}
{states_line}
{emin_abs:.6f} {emax_abs:.6f}
{outroot}
{psfile}
 {ef:.6f}
 {delta_e:.1f}  {ef:.6f}
"""
    path.write_text(txt)


def _safe_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src)
    except OSError:
        # fallback to copy
        shutil.copy2(src, dst)


# ----------------------------- gnuplot helpers -----------------------------

def _normalize_gnu_label(label: str) -> str:
    lab = label.strip()
    if lab in ["G", "Γ", "Gamma", "GAMMA", r"\Gamma", "GM"]:
        return "{/Symbol G}"
    # Keep underscores (gnuplot prints them literally)
    return lab


def _extract_kpath_labels_crystal_b(band_in: Path) -> Optional[List[Tuple[str, int]]]:
    """
    If band input uses K_POINTS {crystal_b}, return list of (label, npoints_to_next).
    label can be empty if missing.
    """
    lines = _read_text(band_in).splitlines()
    # find K_POINTS line
    kline_idx = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*K_POINTS\b", line, flags=re.IGNORECASE) and "crystal_b" in line.lower():
            kline_idx = i
            break
    if kline_idx is None:
        return None
    # next non-empty line should be number of special points
    j = kline_idx + 1
    while j < len(lines) and lines[j].strip() == "":
        j += 1
    if j >= len(lines):
        return None
    try:
        n_special = int(float(lines[j].split()[0]))
    except Exception:
        return None
    points: List[Tuple[str, int]] = []
    for k in range(n_special):
        j += 1
        if j >= len(lines):
            break
        raw = lines[j]
        if raw.strip() == "":
            continue
        # split label after !
        if "!" in raw:
            left, right = raw.split("!", 1)
            label = right.strip()
        else:
            left = raw
            label = ""
        parts = left.split()
        if len(parts) < 4:
            continue
        try:
            npts = int(float(parts[3]))
        except Exception:
            npts = 0
        points.append((_normalize_gnu_label(label) if label else "", npts))
    if len(points) < 2:
        return None
    return points


def _unique_x_from_all(all_file: Path) -> List[float]:
    xs = set()
    for line in _read_text(all_file).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 1:
            continue
        try:
            xs.add(float(parts[0]))
        except Exception:
            continue
    return sorted(xs)


def _build_xtics_from_band_in_and_all(band_in: Path, all_file: Path) -> Optional[str]:
    """
    Use K_POINTS {crystal_b} labels (and segment point counts) plus the actual x-grid
    from <outroot>.all to set xtics at the correct x positions.

    Returns the gnuplot xtics tuple string, e.g.:
      ("X" 0,"{/Symbol G}" 1,"K" 2.06,"X" 2.41)
    """
    spec = _extract_kpath_labels_crystal_b(band_in)
    if spec is None:
        return None
    xs = _unique_x_from_all(all_file)
    if len(xs) < 2:
        return None

    labels = [lab for (lab, _) in spec]
    npts_list = [n for (_, n) in spec]

    # Compute boundary indices in the k-grid using the common convention:
    # total points = 1 + Σ(npts_i - 1)
    boundaries = [0]
    cum = 0
    for seg in range(len(spec) - 1):
        npts = npts_list[seg]
        if npts <= 1:
            continue
        cum += (npts - 1)
        boundaries.append(cum)

    # Adjust to available x-grid length (clamp if mismatch)
    max_idx = len(xs) - 1
    boundaries = [min(max(b, 0), max_idx) for b in boundaries]
    # Ensure last boundary maps to last x
    if boundaries and boundaries[-1] != max_idx:
        boundaries[-1] = max_idx

    pairs = []
    for lab, bidx in zip(labels, boundaries):
        if lab == "":
            continue
        pairs.append((lab, xs[bidx]))

    if not pairs:
        return None

    # format
    xt = ",".join([f"\"{lab}\" {x:.6f}" for lab, x in pairs])
    return f"({xt})"


def write_gnuplot_script(path: Path, all_file: Path, ef: float, png_name: str,
                         yrange: Tuple[float, float], xtics_spec: Optional[str]) -> None:
    y0, y1 = yrange
    xtics_block = ""
    if xtics_spec:
        xtics_block = f"unset xtics\nset xtics out nomirror {xtics_spec}\nset grid xtics\n"
    else:
        xtics_block = "set xtics out nomirror\n"

    txt = f"""# Auto-generated gnuplot script for QE plotband.x projected bands
set term pngcairo size 900,650 enhanced font "Arial,18"
eFermi={ef:.6f}

set ylabel "E-E_F (eV)"
set xlabel "k-path"
set ytics out nomirror
set yrange [{y0:.3f}:{y1:.3f}]
unset key

# Only a Fermi line at 0 eV (no y-grid)
set arrow from graph 0, first 0 to graph 1, first 0 nohead dt 2 lw 2 lc rgb "black"
unset grid
{xtics_block}

set cbrange [0:1]
set cblabel "Projected weight"
set palette defined ( 0 "blue", 0.25 "black" , 0.5 "red", 1.0 "orange" )

set output "{png_name}"
plot "{all_file.name}" u 1:($2-eFermi):3 w l lw 2 palette
"""
    path.write_text(txt)


# ----------------------------- main workflow -----------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=".", help="Folder with espresso.scf.in and espresso.band.in")
    ap.add_argument("--pw", default="pw.x", help="pw.x executable (or full path)")
    ap.add_argument("--projwfc", default="projwfc.x", help="projwfc.x executable (or full path)")
    ap.add_argument("--bandsx", default="bands.x", help="bands.x executable (or full path)")
    ap.add_argument("--plotband", default="plotband.x", help="plotband.x executable (or full path)")
    ap.add_argument("--gnuplot", default="gnuplot", help="gnuplot executable (or full path)")
    ap.add_argument("--mpirun", default="", help="MPI launcher (e.g. mpirun). If empty, run executables directly.")
    ap.add_argument("--np", type=int, default=1, help="MPI ranks if --mpirun is set")
    ap.add_argument("--emin", type=float, default=-11.0, help="Ymin (E-EF) for plot (eV)")
    ap.add_argument("--emax", type=float, default=9.0, help="Ymax (E-EF) for plot (eV)")
    ap.add_argument("--dry-run", action="store_true", help="Only generate input files, do not run codes.")
    args = ap.parse_args()

    folder = Path(args.path).expanduser().resolve()
    if not folder.exists():
        print(f"[error] Folder not found: {folder}")
        return 2

    scf_in, band_in = _guess_inputs(folder)
    base = _find_default_base(scf_in)
    scf_text = _read_text(scf_in)
    prefix = _find_var_in_control(scf_text, "prefix") or base
    outdir = _find_var_in_control(scf_text, "outdir")
    if not outdir:
        print(f"[error] Could not find outdir=... in {scf_in.name}. Please add outdir in &control.")
        return 2

    # keep outdir exactly as in scf.in
    outdir = outdir.strip()
    print("\nDetected from SCF input:")
    print(f"  SCF input  : {scf_in.name}")
    print(f"  BAND input : {band_in.name}")
    print(f"  prefix     : {prefix}")
    print(f"  outdir     : {outdir}")
    print(f"  base name  : {base}\n")

    # Generate auxiliary input files (do not run yet)
    projwfc_in = folder / f"{base}.fatband.projwfc.in"
    bandsx_in = folder / f"{base}.fatband.bandsx.in"
    plotband_in = folder / f"{base}.fatband.plotband.in"  # generated later (needs EF + chosen states)
    gnuplot_script = folder / f"{base}.gnuplot"

    write_projwfc_in(projwfc_in, prefix=prefix, outdir=outdir, base=base)
    filband = write_bandsx_in(bandsx_in, prefix=prefix, outdir=outdir, base=base)

    print(f"[ok] Wrote: {projwfc_in.name}   (outdir from {scf_in.name})")
    print(f"[ok] Wrote: {bandsx_in.name}   (outdir from {scf_in.name})")

    if args.dry_run:
        print("\n[dry-run] Not running QE codes. You can now run steps manually.")
        return 0

    # Compose commands
    def maybe_mpi(exe: str) -> List[str]:
        if args.mpirun:
            return [args.mpirun, "-np", str(args.np), exe]
        return [exe]

    pw_cmd = maybe_mpi(args.pw)
    projwfc_cmd = maybe_mpi(args.projwfc)
    bandsx_cmd = maybe_mpi(args.bandsx)
    plotband_cmd = [args.plotband]  # serial, stdin

    # Logs
    scf_log = folder / f"{base}.log.scf"
    bands_log = folder / f"{base}.log.bands"
    projwfc_log = folder / f"{base}.log.fatband.projwfc"
    bandsx_log = folder / f"{base}.log.fatband.bandsx"
    plotband_log = folder / f"{base}.log.fatband.plotband"
    gnuplot_log = folder / f"{base}.log.fatband.plot"

    total_steps = 6

    # ---------------- Step 1: SCF ----------------
    _print_step_header(1, total_steps, "PW SCF", folder, " ".join(pw_cmd), scf_in, scf_log)
    act = _ask_action("Action: [Enter]=run  [s]=skip  [q]=quit > ")
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(pw_cmd + ["-in", scf_in.name], cwd=folder, log_path=scf_log)
        if rc != 0:
            print(f"[error] SCF failed with exit code {rc}")
            return rc
    else:
        print("[skip] SCF step skipped.")

    # Fermi energy (try SCF/BANDS logs first, then DOS-related files)
    ef: Optional[float] = None
    ef_src: Optional[str] = None

    # Candidate sources (ordered). User requested EF can be detected from "<base>.dos" when present.
    ef_candidates = [
        folder / f"{base}.dos",
        folder / f"{base}.log.dos",
        folder / f"{base}.log.fs.bands",
        scf_log,
        bands_log,
    ]

    for cand in ef_candidates:
        if cand.exists():
            ef_val = _parse_fermi_from_file(cand)
            if ef_val is not None:
                ef = ef_val
                ef_src = cand.name
                break

    if ef is not None:
        user = input(
            f"Detected possible Fermi energy EF={ef:.6f} eV from {ef_src}\n"
            "Press Enter to accept, or type EF value (eV): "
        ).strip()
        if user:
            try:
                ef = float(user)
            except ValueError:
                print("[error] Invalid EF.")
                return 2
    else:
        user = input("Could not detect Fermi energy from logs/files. Enter EF (eV): ").strip()
        try:
            ef = float(user)
        except ValueError:
            print("[error] Invalid EF.")
            return 2

    print(f"\nUsing Fermi energy EF = {ef:.6f} eV\n")
# ---------------- Step 2: BANDS ----------------
    _print_step_header(2, total_steps, "PW BANDS (k-path)", folder, " ".join(pw_cmd), band_in, bands_log)
    act = _ask_action("Action: [Enter]=run  [s]=skip  [q]=quit > ")
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(pw_cmd + ["-in", band_in.name], cwd=folder, log_path=bands_log)
        if rc != 0:
            print(f"[error] BANDS failed with exit code {rc}")
            return rc
    else:
        print("[skip] BANDS step skipped.")

    # ---------------- Step 3: PROJWFC ----------------
    _print_step_header(3, total_steps, "projwfc.x (fatband projections)", folder, " ".join(projwfc_cmd), projwfc_in, projwfc_log)
    act = _ask_action("Action: [Enter]=run  [s]=skip  [q]=quit > ")
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(projwfc_cmd + ["-in", projwfc_in.name], cwd=folder, log_path=projwfc_log)
        if rc != 0:
            print(f"[error] projwfc.x failed with exit code {rc}")
            return rc
    else:
        print("[skip] projwfc step skipped.")

    # Parse projwfc states -> choose orbital group for plotband
    if not projwfc_log.exists():
        print("[error] projwfc log not found; cannot auto-select orbital states.")
        chosen_states = []
    else:
        states = _parse_projwfc_states(projwfc_log)
        groups = _group_states_by_orbital(states)
        chosen_states = _choose_orbital_group(groups)

    if not chosen_states:
        print("[warn] No states chosen; plotband will likely fail. You can edit the generated plotband input later.")

    # ---------------- Step 4: BANDS.X ----------------
    _print_step_header(4, total_steps, "bands.x (extract bands)", folder, " ".join(bandsx_cmd), bandsx_in, bandsx_log)
    act = _ask_action("Action: [Enter]=run  [s]=skip  [q]=quit > ")
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(bandsx_cmd + ["-in", bandsx_in.name], cwd=folder, log_path=bandsx_log)
        if rc != 0:
            print(f"[error] bands.x failed with exit code {rc}")
            return rc
    else:
        print("[skip] bands.x step skipped.")

    filband_path = folder / filband
    if not filband_path.exists():
        print(f"[error] Expected bands file not found: {filband_path.name}")
        print("        You may have skipped bands.x or used a different filband.")
        return 2

    # Link proj file for plotband.x: <filband>.proj
    filproj = f"{base}.proj.dat"
    candidates = [
        folder / f"{filproj}.projwfc_up",
        folder / f"{filproj}.projwfc",
        folder / f"{filproj}.projwfc_down",
    ]
    proj_src = None
    for c in candidates:
        if c.exists():
            proj_src = c
            break
    if proj_src is None:
        print("[error] Could not find projwfc projection output file.")
        print("        Looked for: " + ", ".join(p.name for p in candidates))
        return 2
    proj_dst = folder / f"{filband}.proj"
    _safe_symlink(proj_src, proj_dst)
    print(f"[ok] Linked projection file: {proj_dst.name} -> {proj_src.name}")

    # Generate plotband input (needs EF + chosen states)
    outroot = f"{base}.projbands"
    emin_abs = ef + args.emin
    emax_abs = ef + args.emax
    write_plotband_in(plotband_in, filband=filband, state_indices=chosen_states,
                      emin_abs=emin_abs, emax_abs=emax_abs,
                      outroot=outroot, ef=ef, delta_e=2.0)
    print(f"[ok] Wrote: {plotband_in.name}  (energy window: {args.emin}..{args.emax} eV relative to EF)")

    # ---------------- Step 5: plotband.x ----------------
    _print_step_header(5, total_steps, "plotband.x (projected bands)", folder, " ".join(plotband_cmd), plotband_in, plotband_log)
    act = _ask_action("Action: [Enter]=run  [s]=skip  [q]=quit > ")
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(plotband_cmd, cwd=folder, log_path=plotband_log, stdin_path=plotband_in)
        if rc != 0:
            print(f"[error] plotband.x failed with exit code {rc}")
            return rc
    else:
        print("[skip] plotband.x step skipped.")

    # Merge plotband output chunks.
    # plotband.x output naming is not consistent across QE versions:
    #   - some runs produce files like:  <outroot>.1.1  <outroot>.1.2  ...  (two indices)
    #   - other runs also produce:       <outroot>.2    <outroot>.7    ...  (single index)
    # If we ignore the single-index files, the final <outroot>.all will miss k-path segments,
    # and the plot will look "broken". We therefore merge BOTH patterns in numeric order.
    chunk_re = re.compile(rf"^{re.escape(outroot)}\.(\d+)(?:\.(\d+))?$")
    chunk_items: List[Tuple[int, int, Path]] = []
    for p in folder.iterdir():
        if not p.is_file():
            continue
        m = chunk_re.match(p.name)
        if not m:
            continue
        i = int(m.group(1))
        j = int(m.group(2)) if m.group(2) is not None else 0
        chunk_items.append((i, j, p))

    chunk_items.sort(key=lambda t: (t[0], t[1]))
    chunks = [p for _, _, p in chunk_items]

    all_file = folder / f"{outroot}.all"
    if chunks:
        with open(all_file, "w", encoding="utf-8", errors="ignore") as fout:
            for ch in chunks:
                fout.write(_read_text(ch))
        print(f"[ok] Merged {len(chunks)} chunk file(s) -> {all_file.name}")
    else:
        print("[warn] No plotband chunk files found; expected something like:")
        print(f"       {outroot}.1.1, {outroot}.1.2, ...  and/or  {outroot}.2, {outroot}.7, ...")
        print("       If plotband ran, check its log.")
        return 2

    # Build xtics from band.in (crystal_b) + .all x-grid
    xtics_spec = _build_xtics_from_band_in_and_all(band_in, all_file)
    if xtics_spec:
        print(f"[ok] Extracted xtics from {band_in.name} (crystal_b).")
    else:
        # try to reuse an existing plotband gnuplot line if user has one
        legacy = folder / f"{base}.log.plotband"
        if legacy.exists():
            m = re.search(r"set\s+xtics.*", _read_text(legacy))
            if m:
                # crude extraction: take everything after 'set xtics'
                xt_line = m.group(0).strip()
                # If it already includes parentheses, reuse it
                m2 = re.search(r"\(.*\)", xt_line)
                if m2:
                    xtics_spec = m2.group(0)
                    print(f"[ok] Reused xtics from {legacy.name}.")
        if not xtics_spec:
            print("[warn] Could not build k-label xtics automatically (need K_POINTS {crystal_b} with ! labels).")

    # Generate gnuplot script
    png_name = f"{outroot}.png"
    write_gnuplot_script(gnuplot_script, all_file=all_file, ef=ef, png_name=png_name,
                         yrange=(args.emin, args.emax), xtics_spec=xtics_spec)
    print(f"[ok] Wrote: {gnuplot_script.name}")

    # ---------------- Step 6: gnuplot ----------------
    _print_step_header(6, total_steps, "gnuplot (PNG)", folder, args.gnuplot, gnuplot_script, gnuplot_log)
    act = _ask_action("Action: [Enter]=run  [s]=skip  [q]=quit > ")
    if act == "quit":
        return 0
    if act == "run":
        gp = args.gnuplot
        if not Path(gp).exists() and _which(gp) is None:
            print(f"[error] gnuplot not found: {gp}")
            return 2
        rc = _run_and_tee([gp, gnuplot_script.name], cwd=folder, log_path=gnuplot_log)
        if rc != 0:
            print(f"[error] gnuplot failed with exit code {rc}")
            return rc
        print(f"\n[done] Wrote plot: {png_name}\n")
    else:
        print("[skip] gnuplot skipped. You can run it later:\n  gnuplot " + gnuplot_script.name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

