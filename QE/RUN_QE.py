#!/usr/bin/env python3
"""RunQE_v4.py

Interactive Quantum ESPRESSO workflow runner (mpirun + tee), **menu-driven**.

You choose a workflow from a menu (SCF, VC-RELAX, DOS/PDOS, Bands/kPDOS,
Phonons, Fat-bands, Fermi surface, ...). The script then walks you step-by-step:

  - [Enter] run the step
  - [s] skip the step
  - [q] quit

Each executed step logs stdout/stderr to a logfile ("tee"-style).

Workflows implemented
---------------------
1. SCF
2. VC-RELAX
3. SCF + charge cube + potential cube
4. DOS / PDOS: SCF + NSCF + dos.x + projwfc.x + (auto) sumpdos.x
5. Bands: SCF + BANDS + bands.x + plotband.x  + k-resolved DOS (projwfc.x) + (auto) sumpdos.x
6. Phonon (single-q): SCF + ph.x + dynmat.x
7. Phonon dispersion: (optional SCF) + ph.x + q2r.x + matdyn.x (DOS) + matdyn.x (BAND)
8. Fat bands: SCF + BANDS + projwfc.x + (auto) sumpdos.x + bands.x + prepare(<filband>.proj) + plotband.x
9. Fermi surface: SCF + dense uniform-k bands + fs.x (BXSF) + fermi_velocity.x + (projwfc.x + fermi_proj.x) for FermiSurfer

Notes
-----
* By default the runner expects QE input files to already exist in the work directory.
  For the BANDS workflow it can also **generate minimal template inputs** for
  bands.x / plotband.x / kPDOS (projwfc.x) if they are missing.
* For PDOS and k-resolved DOS, the runner includes an **automatic sumpdos.x step**
  that detects projwfc output files and writes summed PDOS files.
  It supports SOC/noncollinear filenames like "p_j0.5", producing both:
    - j-resolved sums (p_j0.5, p_j1.5, ...)
    - j-collapsed sums (p, d, ...)
  and also produces **system-wide totals**: TOTAL_tot, TOTAL_p, TOTAL_d, ...

Executables expected in PATH (as needed by your chosen workflow)
--------------------------------------------------------------
pw.x, pp.x, dos.x, projwfc.x, sumpdos.x, bands.x, plotband.x,
ph.x, dynmat.x, q2r.x, matdyn.x,
fs.x, fermi_velocity.x, fermi_proj.x

Usage
-----
  python QE_series_menu_workflows_updated.py                # run in current folder
  python QE_series_menu_workflows_updated.py /path/to/run   # run in that folder
  python QE_series_menu_workflows_updated.py . --np 16
  python QE_series_menu_workflows_updated.py . --dry-run

Optional:
  --workflow N     run workflow N directly (skip menu)

"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import signal
import subprocess
import sys
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Step:
    """One runnable step.

    For most QE programs: we run "<exe> -in <infile>".
    For programs that read from STDIN only (plotband.x), set use_in_flag=False.
    For internal helper steps (prepare-fatband, sumpdos-auto, collect-frmsf), set internal=True.
    """

    name: str
    exe: str
    infiles: Tuple[str, ...]
    logfile: str
    mpi: bool = True
    use_in_flag: bool = True
    internal: bool = False


# ----------------------------
# Helpers: parsing QE namelist
# ----------------------------

_QE_STRING_RE = re.compile(r"^\s*(?:'([^']*)'|\"([^\"]*)\"|([^\s,]+))\s*$")


def _strip_inline_comment(line: str) -> str:
    """Remove QE comments starting with ! or # (simple, not quote-aware)."""
    for c in ("!", "#"):
        if c in line:
            line = line.split(c, 1)[0]
    return line


def _read_qe_param(path: Path, key: str) -> Optional[str]:
    """Read a QE namelist parameter value from an input file.

    Returns the unquoted value (no surrounding ' or ") or None if not found.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    pat = re.compile(rf"\b{re.escape(key)}\b\s*=\s*([^,\n\r]+)", re.IGNORECASE)

    for raw_line in text.splitlines():
        line = _strip_inline_comment(raw_line)
        m = pat.search(line)
        if not m:
            continue
        val = m.group(1).strip().rstrip(",")
        m2 = _QE_STRING_RE.match(val)
        if not m2:
            return val
        return m2.group(1) or m2.group(2) or m2.group(3)

    return None


def _extract_fermi_ev(log_path: Path) -> Optional[float]:
    """Extract Fermi energy in eV from QE output or data files."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    # Pattern 1: Standard pw.x log output
    m = re.search(r"the\s+Fermi\s+energy\s+is\s+([-+0-9.]+)\s*ev", text, re.IGNORECASE)
    if m:
        return float(m.group(1))

    # Pattern 2: dos.x or data file headers (e.g., # EFermi = 6.327 eV)
    m = re.search(r"EFermi\s*[:=]\s*([-+0-9.]+)", text, re.IGNORECASE)
    if m:
        return float(m.group(1))

    # Pattern 3: Simple colon format
    m = re.search(r"Fermi\s+energy\s*[:=]\s*([-+0-9.]+)", text, re.IGNORECASE)
    if m:
        return float(m.group(1))

    return None


# -------------------------------------------
# Helpers: generate missing input templates
# -------------------------------------------


def _guess_prefix_outdir(cwd: Path) -> Tuple[str, str]:
    """Best-effort: read prefix/outdir from common pw.x inputs."""
    for fname in (
        "espresso.scf.in",
        "espresso.band.in",
        "espresso.opt.in",
        "espresso.dos.in",
        "espresso.fs.band.in",
    ):
        p = cwd / fname
        if not p.exists():
            continue
        pref = _read_qe_param(p, "prefix")
        outd = _read_qe_param(p, "outdir")
        if pref or outd:
            return pref or "espresso", outd or "./tmp"
    return "espresso", "./tmp"


def _guess_filband(cwd: Path, prefix: str) -> str:
    """Best-effort: read filband from bands.x input (or from espresso.band.in)."""
    for fname in ("espresso.bandsx.in", "espresso.band.in", "espresso.fatband.bandsx.in"):
        p = cwd / fname
        if not p.exists():
            continue
        fb = _read_qe_param(p, "filband")
        if fb:
            return fb
    return f"{prefix}.bands.dat"


def _write_if_missing(path: Path, content: str) -> bool:
    """Write content only if file is missing. Returns True if created."""
    if path.exists():
        return False
    path.write_text(content, encoding="utf-8")
    return True


def generate_bandsx_in(cwd: Path) -> Optional[str]:
    """Create espresso.bandsx.in if missing. Returns created filename or None."""
    prefix, outdir = _guess_prefix_outdir(cwd)
    filband = _guess_filband(cwd, prefix)

    content = (
        "&BANDS\n"
        f"    prefix = '{prefix}',\n"
        f"    outdir = '{outdir}',\n"
        "    lsym   = .TRUE.,\n"
        f"    filband = '{filband}',\n"
        "/\n"
    )

    target = cwd / "espresso.bandsx.in"
    created = _write_if_missing(target, content)
    return target.name if created else None


def generate_plotband_in(cwd: Path) -> Optional[str]:
    """Create espresso.plotband.in if missing. Returns created filename or None."""
    prefix, _ = _guess_prefix_outdir(cwd)
    filband = _guess_filband(cwd, prefix)

    lines = [
        filband,
        "-10 10",
        f"{prefix}.bands",
        f"{prefix}.bands.ps",
        "0.0",
        "2.0 0.0",
        "",
    ]
    content = "\n".join(lines)

    target = cwd / "espresso.plotband.in"
    created = _write_if_missing(target, content)
    return target.name if created else None


def generate_kpdos_in(cwd: Path) -> Optional[str]:
    """Create espresso.kpdos.in if missing. Returns created filename or None."""
    prefix, outdir = _guess_prefix_outdir(cwd)

    content = (
        "&PROJWFC\n"
        f"    prefix = '{prefix}',\n"
        f"    outdir = '{outdir}',\n"
        "    kresolveddos = .true.,\n"
        "    lsym = .false.,\n"
        f"    filpdos = '{prefix}.k',\n"
        "    DeltaE = 0.01,\n"
        "    ngauss = 0,\n"
        "    degauss = 0.01,\n"
        "/\n"
    )

    target = cwd / "espresso.kpdos.in"
    created = _write_if_missing(target, content)
    return target.name if created else None


def _replace_calculation_to_bands(text: str) -> str:
    """Replace the first occurrence of calculation='...' with calculation='bands'."""

    def repl(m: re.Match) -> str:
        lhs = m.group(1)
        return f"{lhs}'bands'"

    return re.sub(
        r"(?i)(\bcalculation\s*=\s*)(?:'[^']*'|\"[^\"]*\"|[^,\s]+)",
        repl,
        text,
        count=1,
    )


def _replace_kpoints_with_automatic(lines: List[str], grid: Tuple[int, int, int], shift: Tuple[int, int, int]) -> List[str]:
    """Replace the K_POINTS block (from line starting with K_POINTS to end) with K_POINTS automatic."""
    idx = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*K_POINTS\b", line, re.IGNORECASE):
            idx = i
            break

    if idx is None:
        kept = lines
    else:
        kept = lines[:idx]

    kept += [
        "K_POINTS automatic",
        f" {grid[0]} {grid[1]} {grid[2]} {shift[0]} {shift[1]} {shift[2]}",
    ]
    return kept


def generate_fs_band_in(cwd: Path) -> Optional[str]:
    """Create espresso.fs.band.in (dense uniform-k bands) if missing.

    Strategy:
      - If espresso.scf.in exists, copy it, change calculation to 'bands'
        and replace K_POINTS with a dense uniform automatic grid.
      - Else, write a minimal stub (user must fill structure).
    """
    prefix, outdir = _guess_prefix_outdir(cwd)
    target = cwd / "espresso.fs.band.in"
    if target.exists():
        return None

    scf = cwd / "espresso.scf.in"
    grid = (30, 30, 30)
    shift = (0, 0, 0)

    if scf.exists():
        text = scf.read_text(encoding="utf-8", errors="replace")
        text = _replace_calculation_to_bands(text)
        lines = text.splitlines()
        lines = _replace_kpoints_with_automatic(lines, grid=grid, shift=shift)
        content = "\n".join(lines) + "\n"
        content = (
            "! Auto-generated dense uniform-k bands input for Fermi-surface tools\n"
            f"! Default grid: {grid[0]} {grid[1]} {grid[2]} {shift[0]} {shift[1]} {shift[2]} (edit if needed)\n"
            + content
        )
    else:
        content = (
            "! Auto-generated placeholder. Please fill your structure and system settings.\n"
            "&CONTROL\n"
            "  calculation = 'bands',\n"
            f"  prefix = '{prefix}',\n"
            f"  outdir = '{outdir}',\n"
            "/\n"
            "&SYSTEM\n"
            "  ! ...\n"
            "/\n"
            "&ELECTRONS\n"
            "  ! ...\n"
            "/\n\n"
            "K_POINTS automatic\n"
            f" {grid[0]} {grid[1]} {grid[2]} {shift[0]} {shift[1]} {shift[2]}\n"
        )

    target.write_text(content, encoding="utf-8")
    return target.name


def generate_fsx_in(cwd: Path) -> Optional[str]:
    """Create espresso.fs.in (fs.x input) if missing."""
    prefix, outdir = _guess_prefix_outdir(cwd)
    target = cwd / "espresso.fs.in"
    if target.exists():
        return None

    content = (
        "&fermi\n"
        f"  outdir = '{outdir}',\n"
        f"  prefix = '{prefix}',\n"
        "  ! filfermi = 'espresso',   ! optional\n"
        "  ! DeltaE  = 1.0,           ! optional (eV)\n"
        "/\n"
    )

    target.write_text(content, encoding="utf-8")
    return target.name


def generate_fs_proj_in(cwd: Path) -> Optional[str]:
    """Create espresso.fs.proj.in for (projwfc.x + fermi_proj.x) if missing.

    The same file can be used for both:
      - projwfc.x: reads the &PROJWFC namelist
      - fermi_proj.x: reads &PROJWFC + the target wavefunction indices after '/'

    You MUST edit the "Number of target wavefunctions" and their indices.
    """
    prefix, outdir = _guess_prefix_outdir(cwd)
    target = cwd / "espresso.fs.proj.in"
    if target.exists():
        return None

    content = (
        "&PROJWFC\n"
        f"  outdir = '{outdir}',\n"
        f"  prefix = '{prefix}',\n"
        "  ! Emin=-5.0, Emax=5.0, DeltaE=0.01,   ! optional\n"
        "/\n"
        "1\n"
        "1\n"
        "! After you run projwfc.x once, inspect its output for the WFC indices.\n"
        "! Then replace the lines above with: \n"
        "!   <Ntarget>\n"
        "!   <idx1> <idx2> ...\n"
    )

    target.write_text(content, encoding="utf-8")
    return target.name


# ----------------------
# Running commands + tee
# ----------------------


def _pick_first_existing(cwd: Path, candidates: Tuple[str, ...]) -> Optional[str]:
    for c in candidates:
        if (cwd / c).exists():
            return c
    return None


def build_cmd(
    *,
    mpirun: str,
    np: int,
    exe: str,
    infile: str,
    mpi: bool,
    use_in_flag: bool,
) -> Tuple[List[str], Optional[Path]]:
    """Return (cmd, stdin_path)."""
    if mpi:
        cmd = shlex.split(mpirun) + ["-np", str(np)]
        extra = os.environ.get("DFT_MPIRUN_EXTRA_ARGS", "").strip()
        if extra:
            cmd += shlex.split(extra)
        cmd += [exe]
    else:
        cmd = [exe]

    if use_in_flag:
        cmd += ["-in", infile]
        return cmd, None

    # stdin mode
    return cmd, Path(infile)


def run_and_tee(
    cmd: List[str],
    *,
    log_path: Path,
    cwd: Path,
    append: bool,
    stdin_path: Optional[Path],
) -> int:
    mode = "a" if append else "w"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    stdin_handle = None
    try:
        if stdin_path is not None:
            p = stdin_path if stdin_path.is_absolute() else (cwd / stdin_path)
            stdin_handle = p.open("r", encoding="utf-8", errors="replace")

        with log_path.open(mode, encoding="utf-8", errors="replace") as logf:
            logf.write(f"\n# --- CMD: {shlex.join(cmd)}\n")
            if stdin_path is not None:
                logf.write(f"# --- STDIN: {stdin_path}\n")
            logf.flush()

            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdin=stdin_handle,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
            )

            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    logf.write(line)
                    logf.flush()
            except KeyboardInterrupt:
                sys.stdout.write("\n[Interrupted] Sending SIGINT to the running process...\n")
                sys.stdout.flush()
                proc.send_signal(signal.SIGINT)
            finally:
                rc = proc.wait()
    finally:
        if stdin_handle is not None:
            try:
                stdin_handle.close()
            except Exception:
                pass

    return rc


def prompt_log_mode(log_path: Path) -> bool:
    """Return append=True/False."""
    if not log_path.exists():
        return False

    while True:
        print(f"\nLog already exists: {log_path}")
        print("Choose: [o]=overwrite  [a]=append  [q]=quit")
        ans = input("> ").strip().lower()
        if ans in {"o", "overwrite", ""}:
            return False
        if ans in {"a", "append"}:
            return True
        if ans in {"q", "quit"}:
            raise SystemExit(0)


def prompt_action(step_i: int, total: int, step: Step, cwd: Path, chosen_infile: Optional[str]) -> str:
    print("\n" + "=" * 80)
    print(f"Step {step_i}/{total}: {step.name}")
    print(f"  Working dir : {cwd}")
    if step.internal:
        print("  Type        : internal")
    else:
        print(f"  Executable   : {step.exe}")
        if chosen_infile is None:
            print(f"  Input file   : (missing) candidates: {', '.join(step.infiles)}")
        else:
            print(f"  Input file   : {chosen_infile}")
    print(f"  Log file     : {step.logfile}")
    print("=" * 80)
    print("Action: [Enter]=run  [s]=skip  [q]=quit")
    ans = input("> ").strip().lower()
    if ans == "":
        return "run"
    if ans in {"s", "skip"}:
        return "skip"
    if ans in {"q", "quit"}:
        return "quit"
    return "invalid"


# -----------------
# Internal: fatbands
# -----------------


def _find_existing(cwd: Path, candidates: List[str]) -> Optional[Path]:
    for name in candidates:
        p = cwd / name
        if p.exists():
            return p
    return None


def internal_prepare_fatband(
    *,
    cwd: Path,
    projwfc_in: str,
    bandsx_in: str,
    plotband_in: str,
    scf_log_candidates: List[str],
    prefer_proj: str,
    logfile: Path,
    append: bool,
) -> int:
    """Prepare helper files needed by plotband.x projected bands.

    1) Create <filband>.proj symlink pointing to the projwfc output file.
    2) Try to update E_Fermi inside plotband input (line 6 and reference energy in line 7).
    """

    logfile.parent.mkdir(parents=True, exist_ok=True)
    if not append:
        logfile.write_text("# prepare-fatband log\n", encoding="utf-8")
    else:
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write("\n# --- prepare-fatband (append) ---\n")

    def log(msg: str) -> None:
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write(msg + "\n")

    projwfc_path = cwd / projwfc_in
    bandsx_path = cwd / bandsx_in
    plotband_path = cwd / plotband_in

    missing = [p for p in (projwfc_path, bandsx_path, plotband_path) if not p.exists()]
    if missing:
        for p in missing:
            log(f"[missing] {p}")
        log("[hint] Create these fatband input files first, then re-run this step.")
        return 2

    filproj = _read_qe_param(projwfc_path, "filproj")
    filband = _read_qe_param(bandsx_path, "filband")

    if not filproj:
        log(f"[error] Could not find 'filproj' in {projwfc_path.name}")
        return 2
    if not filband:
        log(f"[error] Could not find 'filband' in {bandsx_path.name}")
        return 2

    candidates: List[str] = []
    if prefer_proj == "up":
        candidates.append(f"{filproj}.projwfc_up")
    elif prefer_proj == "down":
        candidates.append(f"{filproj}.projwfc_down")
    else:
        candidates.append(f"{filproj}.projwfc")

    candidates += [
        f"{filproj}.projwfc_up",
        f"{filproj}.projwfc",
        f"{filproj}.projwfc_down",
    ]

    proj_file = _find_existing(cwd, candidates)
    if proj_file is None:
        matches = sorted(cwd.glob(f"{filproj}.projwfc*"))
        proj_file = matches[0] if matches else None

    if proj_file is None:
        log("[error] Could not find projwfc projection output file.")
        log(f"        Looked for: {', '.join(candidates)}")
        log(f"        And glob: {filproj}.projwfc*")
        log("[hint] Make sure you ran projwfc.x for fatbands and it finished OK.")
        return 2

    link_name = cwd / f"{filband}.proj"

    log(f"[info] filproj  = {filproj}")
    log(f"[info] filband  = {filband}")
    log(f"[info] projfile = {proj_file.name}")
    log(f"[info] link     = {link_name.name}")

    if link_name.exists() or link_name.is_symlink():
        try:
            current = link_name.resolve()
            if current == proj_file.resolve():
                log("[ok]   Link already points to the correct projection file.")
            else:
                log(f"[warn] Link exists and points to: {current.name}")
                log("       Overwrite it? [y/N]")
                ans = input("> ").strip().lower()
                if ans in {"y", "yes"}:
                    link_name.unlink()
                    link_name.symlink_to(proj_file.name)
                    log("[write] Updated link.")
                else:
                    log("[skip] Keeping existing link.")
        except Exception:
            log("[warn] Could not resolve existing link; asking to overwrite.")
            log("       Overwrite it? [y/N]")
            ans = input("> ").strip().lower()
            if ans in {"y", "yes"}:
                try:
                    link_name.unlink()
                except Exception:
                    pass
                link_name.symlink_to(proj_file.name)
                log("[write] Updated link.")
            else:
                log("[skip] Keeping existing link.")
    else:
        link_name.symlink_to(proj_file.name)
        log("[write] Created link.")

    # --- Find E_Fermi (prefer SCF output, but fall back to DOS data files) ---
    # NOTE: for some setups (e.g., tetrahedra + separate DOS step) the SCF log may not contain
    # a clear "the Fermi energy is ..." line. In that case QE writes EFermi into the DOS data header:
    #   "# ... EFermi =    6.327 eV"

    # User-provided candidates first, then common fallbacks
    fermi_candidates = list(scf_log_candidates) + [
        "espresso.dos",
        "espresso.log.dos",
        "espresso.dos.out",
        "espresso.log.nscf",
        "espresso.log.bands",
        "espresso.log.fatband.projwfc",
        "espresso.log.pdos",
        "espresso.log.kpdos",
    ]

    ef = None
    ef_src = None
    checked = []
    for name in fermi_candidates:
        f = cwd / name
        if not f.exists():
            continue
        checked.append(name)
        ef = _extract_fermi_ev(f)
        if ef is not None:
            ef_src = f
            break

    if ef is None:
        log("[warn] Could not parse E_Fermi from any candidate file. Skipping plotband update.")
        if checked:
            log("       Checked: " + ", ".join(checked))
        else:
            log("       (No candidate files were found in the working directory.)")
        return 0

    try:
        lines = plotband_path.read_text(encoding="utf-8", errors="replace").splitlines(True)
    except Exception as e:
        log(f"[warn] Could not read {plotband_path.name}: {e}")
        return 0

    if len(lines) < 7:
        log(f"[warn] {plotband_path.name} has <7 lines. Not updating E_Fermi.")
        return 0

    lines[5] = f" {ef:.6f}\n"

    parts = lines[6].split()
    if len(parts) >= 1:
        estep = parts[0]
        lines[6] = f" {estep}  {ef:.6f}\n"
    else:
        lines[6] = f" 2.0  {ef:.6f}\n"

    plotband_path.write_text("".join(lines), encoding="utf-8")
    log(f"[write] Updated {plotband_path.name} with E_Fermi={ef:.6f} eV (from {ef_src.name}).")

    return 0


# -----------------------------------
# Internal: plotband helpers (.all + png)
# -----------------------------------

_PLOTBAND_CHUNK_RE = re.compile(r"^(?P<base>.+?)\.(?P<i>\d+)(?:\.(?P<j>\d+))?$")


def _detect_plotband_outbase(plotband_in_path: Path) -> Optional[str]:
    """Return the base output filename used by plotband.x (e.g. 'pt.bands').

    Strategy (robust for both normal and projected-band plotband inputs):
    - Read non-empty, non-comment lines from the plotband input file.
    - Take the 2nd line that contains at least one ASCII letter.

    This works because:
      - line #1 with letters is typically the filband (e.g. 'pt.bands.dat')
      - line #2 with letters is the gnuplot output base (e.g. 'pt.bands')
    """
    try:
        raw = plotband_in_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return None

    cleaned = []
    for ln in raw:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(("!", "#")):
            continue
        cleaned.append(s)

    text_lines = [ln.split()[0] for ln in cleaned if re.search(r"[A-Za-z]", ln)]
    if len(text_lines) < 2:
        return None

    return Path(text_lines[1]).name


def internal_plotband_make_all(
    *,
    cwd: Path,
    plotband_in: str,
    outfile: Optional[str] = None,
    logfile: Path,
    append: bool,
) -> int:
    """Merge plotband.x chunk outputs into a single '<base>.all' file.

    plotband.x writes a set of files like:
      <base>.1.1, <base>.1.2, ...

    We concatenate them (in numeric order) into:
      <base>.all

    The '<base>' is detected from the plotband input file.
    """

    logfile.parent.mkdir(parents=True, exist_ok=True)
    if not append:
        logfile.write_text("# plotband-make-all log\n", encoding="utf-8")
    else:
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write("\n# --- plotband-make-all (append) ---\n")

    def log(msg: str) -> None:
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write(msg + "\n")

    pb_path = cwd / plotband_in
    if not pb_path.exists():
        log(f"[missing] {plotband_in}")
        return 2

    outbase = _detect_plotband_outbase(pb_path)
    if not outbase:
        log(f"[warn] Could not detect plotband output base from: {plotband_in}")
        log("       Cannot build the '.all' file.")
        return 0

    chunks = []  # (i, j, Path)
    for f in cwd.iterdir():
        if not f.is_file():
            continue
        m = _PLOTBAND_CHUNK_RE.match(f.name)
        if not m:
            continue
        if m.group("base") != outbase:
            continue
        try:
            i = int(m.group("i"))
            j_str = m.group("j")
            j = int(j_str) if j_str is not None else -1 # Use -1 for single-index files
        except Exception:
            continue
        chunks.append((i, j, f))

    if not chunks:
        log(f"[warn] No plotband chunk files found for base '{outbase}'.")
        log(f"       Looked for files like: {outbase}.<i>.<j>")
        return 0

    chunks.sort(key=lambda t: (t[0], t[1] if t[1] is not None else 0))

    if outfile is None or str(outfile).strip() == "":
        outfile = f"{outbase}.all"

    out_path = cwd / outfile

    log(f"[info] Merging {len(chunks)} chunk files -> {out_path.name}")

    try:
        with out_path.open("w", encoding="utf-8", errors="replace") as out_f:
            for i, j, f in chunks:
                out_f.write(f"# --- {f.name}\n")
                data = f.read_text(encoding="utf-8", errors="replace")
                out_f.write(data)
                if not data.endswith("\n"):
                    out_f.write("\n")
        log(f"[write] {out_path.name}")
    except Exception as e:
        log(f"[error] Failed to write {out_path.name}: {e}")
        return 2

    return 0


def internal_plotband_gnuplot(
    *,
    cwd: Path,
    plotband_in: str,
    allfile: Optional[str] = None,
    pngfile: Optional[str] = None,
    logfile: Path,
    append: bool,
) -> int:
    """Generate and run a gnuplot script with symmetry labels."""
    logfile.parent.mkdir(parents=True, exist_ok=True)
    def log(msg: str):
        sys.stdout.write(msg + "\n")
        with logfile.open("a", encoding="utf-8") as f: f.write(msg + "\n")

    pb_path = cwd / plotband_in
    outbase = _detect_plotband_outbase(pb_path)
    if not outbase: return 0
    allfile = allfile or f"{outbase}.all"
    pngfile = pngfile or f"{outbase}.png"

    # --- 1. Get E_Fermi ---
    ef = 0.0
    for cand in ("espresso.dos", "espresso.log.scf", "espresso.scf.out"):
        v = _extract_fermi_ev(cwd / cand)
        if v is not None: ef = v; break

    # --- 2. Extract Labels from espresso.band.in ---
    labels = []
    band_in = cwd / "espresso.band.in"
    if band_in.exists():
        lines = band_in.read_text().splitlines()
        start = False
        for line in lines:
            if "K_POINTS" in line: start = True; continue
            if start:
                parts = line.split()
                if len(parts) >= 1 and not parts[0].isdigit():
                    # Handle 'gG' as Gamma
                    lab = "{/Symbol G}" if "gG" in parts[0] else parts[0]
                    labels.append(lab)

    # --- 3. Extract X-Coordinates from plotband log ---
    coords = []
    pb_log = cwd / "espresso.log.fatband.plotband"
    if pb_log.exists():
        log_text = pb_log.read_text()
        coords = re.findall(r"x coordinate\s+([-+0-9.]+)", log_text)

    # --- 4. Build xtics string ---
    xtics_str = ""
    if labels and coords:
        tics = [f'"{l}" {c}' for l, c in zip(labels, coords)]
        xtics_str = "set xtics (" + ", ".join(tics) + ")"

    gp_path = cwd / f"{outbase}.gnuplot"
    gp_content = f"""
set terminal pngcairo size 1200,800 enhanced font 'Arial,12'
set output '{pngfile}'
Efermi = {ef:.6f}
set ylabel "E - E_F (eV)"
set xlabel "K-Path"
{xtics_str}
set grid xtics ytics
set xzeroaxis lt -1
unset key
set palette defined (0 'blue', 0.5 'black', 1 'red')
plot '{allfile}' u 1:($2-Efermi):3 w l lw 2 palette
"""
    gp_path.write_text(gp_content)
    
    gp_exe = shutil.which("gnuplot")
    if gp_exe:
        subprocess.run([gp_exe, gp_path.name], cwd=str(cwd))
        log(f"[ok] Wrote plot with symmetry labels: {pngfile}")
    return 0

# -----------------------------------
# Internal: projwfc output -> projected bands (AWK helper)
# -----------------------------------


def internal_projwfc_to_bands(
    *,
    cwd: Path,
    projwfc_log: str,
    awk_script: str,
    outfile: str,
    logfile: Path,
    append: bool,
) -> int:
    """Silicene-style helper: convert projwfc.x stdout/log into a projected-bands file via AWK.

    Mirrors a manual command like:
      awk -v firststate=1 -v laststate=4 -v efermi=6.327 -f projwfc_to_bands.awk espresso.log.kpdos > espresso.projbands

    Notes
    -----
    * `firststate/laststate` depend on your system and which WFCs you want to project.
    * We try to guess E_F from common outputs (SCF/DOS/projwfc), but you can override it.
    """

    logfile.parent.mkdir(parents=True, exist_ok=True)
    if not append:
        logfile.write_text("# projwfc-to-bands log\n", encoding="utf-8")
    else:
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write("\n# --- projwfc-to-bands (append) ---\n")

    def log(msg: str) -> None:
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write(msg + "\n")

    proj_path = cwd / projwfc_log
    if not proj_path.exists():
        log(f"[missing] projwfc log not found: {proj_path}")
        return 2

    awk_path = Path(awk_script)
    if not awk_path.is_absolute():
        awk_path = cwd / awk_script
    if not awk_path.exists():
        log(f"[missing] AWK script not found: {awk_path}")
        log("[hint] Put 'projwfc_to_bands.awk' in this run folder, or edit the workflow to point to it.")
        return 2

    # Defaults (can be overridden interactively)
    firststate = 1
    laststate = 4

    # Try to get E_F from common outputs
    ef: Optional[float] = None
    for cand in (
        "espresso.dos",
        "espresso.log.dos",
        "espresso.log.scf",
        "espresso.scf.out",
        "scf.out",
        "espresso.log.bands",
        projwfc_log,
    ):
        pth = cwd / cand
        if not pth.exists():
            continue
        ef = _extract_fermi_ev(pth)
        if ef is not None:
            break
    if ef is None:
        ef = 0.0

    log("[info] Silicene-style projwfc->bands extraction")
    log(f"[info] Input   : {proj_path.name}")
    log(f"[info] Script  : {awk_path.name}")
    log(f"[info] Output  : {outfile}")
    log(f"[info] Defaults: firststate={firststate}, laststate={laststate}, efermi={ef:.6f} eV")

    # Let user override (press Enter to keep defaults)
    try:
        ans = input(f"firststate [{firststate}]: ").strip()
        if ans:
            firststate = int(ans)
        ans = input(f"laststate  [{laststate}]: ").strip()
        if ans:
            laststate = int(ans)
        ans = input(f"efermi (eV) [{ef:.6f}]: ").strip()
        if ans:
            ef = float(ans)
    except Exception as e:
        log(f"[warn] Could not parse your input; keeping defaults. ({e})")

    out_path = cwd / outfile

    cmd = [
        "awk",
        "-v",
        f"firststate={firststate}",
        "-v",
        f"laststate={laststate}",
        "-v",
        f"efermi={ef}",
        "-f",
        str(awk_path),
        str(proj_path),
    ]

    log(f"[cmd] {shlex.join(cmd)} > {out_path.name}")

    try:
        with out_path.open("w", encoding="utf-8", errors="replace") as out_f, logfile.open(
            "a", encoding="utf-8", errors="replace"
        ) as log_f:
            log_f.write(f"\n# --- CMD: {shlex.join(cmd)}\n")
            proc = subprocess.run(cmd, cwd=str(cwd), stdout=out_f, stderr=log_f, text=True)
        if proc.returncode != 0:
            log(f"[warn] awk returned nonzero exit code {proc.returncode}")
            return proc.returncode
    except FileNotFoundError:
        log("[error] awk not found in PATH.")
        return 127
    except Exception as e:
        log(f"[error] awk step failed: {e}")
        return 1

    log("[ok] Wrote projected bands file.")
    return 0




# -------------------------------------------------
# Internal: gnuplot helpers for Ni / Silicene plots
# -------------------------------------------------


def _label_to_gnuplot(label: str) -> str:
    """Convert a high-symmetry label to a gnuplot-enhanced string."""
    s = label.strip()
    if not s:
        return s
    s_low = s.lower()
    # common Gamma variants
    if s_low in {"g", "gm", "gamma"} or "gamma" in s_low or "Γ" in s:
        return "{/Symbol G}"
    # Common "gG" token used in some of your inputs
    if "gg" == s_low or "gg" in s_low:
        return "{/Symbol G}"
    return s


def _try_float(tok: str) -> Optional[float]:
    try:
        return float(tok)
    except Exception:
        return None


def _parse_kpoints_from_band_input(band_in: Path) -> Optional[dict]:
    """Parse the K_POINTS block from a QE bands input file.

    Supports:
      - Standard QE formats, including crystal_b / tpiba_b paths
      - Optional label-first syntax used in some personal workflows, e.g.:
          gG  0.0 0.0 0.0  20
          X   0.0 1.0 0.0  20

    Returns a dict:
      {
        'mode': <str>,              # e.g. 'crystal_b', 'crystal', 'tpiba_b', ...
        'kind': 'path'|'list',      # 'path' if mode endswith '_b', else 'list'
        'points': [ (kx,ky,kz,n,label), ... ]
            - for kind='path': n = points-to-next (segment length), last should be 0
            - for kind='list': n = weight (unused here)
      }

    Labels are extracted from:
      1) a leading non-numeric token (label-first syntax), else
      2) inline comments after '!' or '#', else
      3) generated placeholders 'P1', 'P2', ...
    """
    try:
        raw = band_in.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return None

    # Find K_POINTS line
    kp_i = None
    kp_mode = ""
    for i, line in enumerate(raw):
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith("k_points"):
            parts = s.split()
            kp_mode = parts[1] if len(parts) > 1 else ""
            kp_mode = kp_mode.strip("{}()").strip()
            kp_i = i
            break

    if kp_i is None:
        return None

    mode = (kp_mode or "").lower()
    kind = "path" if mode.endswith("_b") else "list"

    # Next non-empty line: integer count
    j = kp_i + 1
    while j < len(raw) and raw[j].strip() == "":
        j += 1
    if j >= len(raw):
        return None

    try:
        nlines = int(_strip_inline_comment(raw[j]).strip().split()[0])
    except Exception:
        return None

    pts = []
    k = j + 1
    pi = 0
    while k < len(raw) and len(pts) < nlines:
        line = raw[k]
        if line.strip() == "":
            k += 1
            continue

        # Separate code and comment (keep comment for label)
        code = line
        comment = ""
        if "!" in line:
            code, comment = line.split("!", 1)
        elif "#" in line:
            code, comment = line.split("#", 1)

        tokens = code.split()
        if not tokens:
            k += 1
            continue

        label = ""
        # label-first: first token is non-numeric
        if _try_float(tokens[0]) is None:
            label = tokens[0].strip()
            tokens = tokens[1:]

        # If still no label, try comment
        if not label:
            label = (comment.strip().split()[0] if comment.strip() else "")

        # Parse first 4 numeric tokens from remaining tokens
        nums: List[float] = []
        for t in tokens:
            v = _try_float(t)
            if v is None:
                continue
            nums.append(v)
            if len(nums) >= 4:
                break

        if len(nums) < 4:
            k += 1
            continue

        kx, ky, kz = nums[0], nums[1], nums[2]
        try:
            n = int(nums[3])
        except Exception:
            try:
                n = int(float(nums[3]))
            except Exception:
                k += 1
                continue

        pi += 1
        if not label:
            label = f"P{pi}"
        pts.append((kx, ky, kz, n, label))
        k += 1

    if len(pts) == 0:
        return None

    return {"mode": mode, "kind": kind, "points": pts}


def _special_point_indices_from_segments(segments: List[int], n_total: int) -> List[int]:
    """Compute indices (1-based) of high-symmetry points from crystal_b segment counts.

    QE has two common conventions in the wild:
      A) N_total == sum(segments)          (endpoints not double-counted)
      B) N_total == sum(segments) + 1      (endpoints double-counted)

    We detect A/B when possible.
    """
    segs = [int(s) for s in segments if int(s) > 0]
    s = sum(segs)

    if n_total == s:
        idx = [1]
        cum = 0
        for n in segs:
            cum += n
            idx.append(cum)
        return idx

    if n_total == s + 1:
        idx = [1]
        cum = 1
        for n in segs:
            cum += n
            idx.append(cum)
        return idx

    # Fallback: best-effort, force last to N_total
    idx = [1]
    cum = 0
    for n in segs:
        cum += n
        idx.append(min(max(1, cum), n_total))
    if idx:
        idx[-1] = n_total
    return idx


def _klen_for_kindex(projbands_path: Path, want_indices: List[int]) -> Dict[int, float]:
    """Return mapping {kindex -> klen} by scanning projbands file (first match per index)."""
    want = set(int(i) for i in want_indices)
    found: Dict[int, float] = {}
    if not want:
        return found
    try:
        with projbands_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                try:
                    ik = int(float(parts[0]))
                    if ik not in want or ik in found:
                        continue
                    klen = float(parts[1])
                    found[ik] = klen
                    if len(found) == len(want):
                        break
                except Exception:
                    continue
    except Exception:
        return found
    return found


def _build_xtics_from_band_in(
    *,
    cwd: Path,
    band_in_candidates: Tuple[str, ...],
    x_mode: str,
    n_total: int,
    projbands_path: Optional[Path] = None,
) -> Optional[str]:
    """Build gnuplot xtics from espresso.band.in.

    x_mode:
      - 'index' : xtics positions are k-point indices (1..N)
      - 'klen'  : xtics positions are k-path lengths (requires projbands_path)

    Returns a string like:
      ("{/Symbol G}" 0.0, "M" 0.577, "K" 0.911, "{/Symbol G}" 1.577)
    """
    band_in = _pick_first_existing(cwd, band_in_candidates)
    if band_in is None:
        return None

    parsed = _parse_kpoints_from_band_input(cwd / band_in)
    if not parsed:
        return None

    kind = parsed["kind"]
    pts = parsed["points"]

    if kind == "path":
        labels = [p[4] for p in pts]
        segs = [p[3] for p in pts]  # last typically 0
        idxs = _special_point_indices_from_segments(segs, n_total=n_total)

        # labels list length may be longer than idxs (if parsing odd); align safely
        labels = labels[: len(idxs)]
        if x_mode == "index":
            pairs = [(idxs[i], labels[i]) for i in range(len(labels))]
        else:
            if projbands_path is None:
                return None
            kmap = _klen_for_kindex(projbands_path, idxs)
            pairs = []
            for i, lab in enumerate(labels):
                ik = idxs[i]
                if ik in kmap:
                    pairs.append((kmap[ik], lab))
        if not pairs:
            return None

        items = []
        for x, lab in pairs:
            items.append(f'"{_label_to_gnuplot(lab)}" {x:.6f}')
        return "(" + ", ".join(items) + ")"

    # kind == 'list' (explicit list): use label-first entries, or Gamma if present
    labeled: List[Tuple[int, str]] = []
    for i, p in enumerate(pts, 1):
        lab = p[4].strip()
        if not lab:
            continue
        # Ignore placeholders P1, P2, ...
        if lab.startswith("P") and lab[1:].isdigit():
            continue
        labeled.append((i, lab))

    # As a minimal helpful tic, mark Gamma if present as (0,0,0) in the list
    if not labeled:
        for i, p in enumerate(pts, 1):
            kx, ky, kz = p[0], p[1], p[2]
            if abs(kx) < 1e-8 and abs(ky) < 1e-8 and abs(kz) < 1e-8:
                labeled.append((i, "Gamma"))
                break

    if not labeled:
        return None

    if x_mode == "index":
        items = [f'"{_label_to_gnuplot(lab)}" {idx}' for idx, lab in labeled]
        return "(" + ", ".join(items) + ")"

    # x_mode == 'klen': need projbands mapping
    if projbands_path is None:
        return None
    idxs = [idx for idx, _ in labeled]
    kmap = _klen_for_kindex(projbands_path, idxs)
    items = []
    for idx, lab in labeled:
        if idx in kmap:
            items.append(f'"{_label_to_gnuplot(lab)}" {kmap[idx]:.6f}')
    if not items:
        return None
    return "(" + ", ".join(items) + ")"


def _find_efermi_any(cwd: Path) -> Optional[float]:
    """Best-effort E_Fermi finder from common QE outputs."""
    candidates = [
        "espresso.log.scf",
        "espresso.scf.out",
        "espresso.log.nscf",
        "espresso.log.bands",
        "espresso.log.kpdos",
        "espresso.log.dos",
        "espresso.dos",
    ]
    for c in candidates:
        p = cwd / c
        if not p.exists():
            continue
        ef = _extract_fermi_ev(p)
        if ef is not None:
            return ef
    return None


def internal_gnuplot_kpdos(
    *,
    cwd: Path,
    kpdos_in: str,
    logfile: Path,
    append: bool,
) -> int:
    """Generate PNG colormaps from k-resolved DOS (projwfc.x kresolveddos output).

    Expected input:
      - projwfc input file (kpdos_in), containing filpdos
      - Either:
          sum_kpdos/TOTAL_tot.dat  (preferred, created by sumpdos-auto)
        or
          <filpdos>.pdos_tot       (projwfc direct output)

    Writes:
      - <prefix>.kpdos_up.png / <prefix>.kpdos_dw.png  (if spin-polarized)
      - plus orbital-resolved variants when available (s, p, d, f)
      - a reproducible gnuplot script: <prefix>.kpdos.gnuplot
    """
    logfile.parent.mkdir(parents=True, exist_ok=True)
    if not append:
        logfile.write_text("# gnuplot kPDOS log\n", encoding="utf-8")
    else:
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write("\n# --- gnuplot kPDOS (append) ---\n")

    def log(msg: str) -> None:
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write(msg + "\n")

    gp = shutil.which("gnuplot")
    if gp is None:
        log("[warn] gnuplot not found in PATH. Skipping kPDOS PNG plot.")
        return 0

    kpdos_path = cwd / kpdos_in
    if not kpdos_path.exists():
        log(f"[missing] {kpdos_in}")
        return 2

    filpdos = _read_qe_param(kpdos_path, "filpdos") or "espresso.k"
    prefix_guess = filpdos.split(".")[0] if filpdos else "espresso"
    ef = _find_efermi_any(cwd)
    if ef is None:
        log("[warn] Could not determine E_Fermi from logs/dos files. Using 0.0 eV.")
        ef = 0.0
    log(f"[info] filpdos = {filpdos}")
    log(f"[info] E_Fermi = {ef:.6f} eV")

    sumdir = cwd / "sum_kpdos"
    total_file = sumdir / "TOTAL_tot.dat"
    if not total_file.exists():
        total_file = cwd / f"{filpdos}.pdos_tot"

    if not total_file.exists():
        # fallback: any *.pdos_tot in cwd
        matches = sorted(cwd.glob("*.pdos_tot"))
        total_file = matches[0] if matches else total_file

    if not total_file.exists():
        log("[error] Cannot find kPDOS total file.")
        log("        Expected either sum_kpdos/TOTAL_tot.dat or <filpdos>.pdos_tot")
        return 2

    # Determine Nk and column count
    Nk = 0
    ncol = 0
    try:
        with total_file.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                ncol = max(ncol, len(parts))
                try:
                    ik = int(float(parts[0]))
                    Nk = max(Nk, ik)
                except Exception:
                    pass
    except Exception as e:
        log(f"[error] Failed to read {total_file.name}: {e}")
        return 2

    if Nk <= 0:
        log(f"[error] Could not determine number of k-points from {total_file.name}")
        return 2

    spin = ncol >= 4  # (k, E, up, down)
    log(f"[info] Nk = {Nk}    spin_polarized = {spin}")

    # Optional: energy window and colorbar range
    ymin, ymax = -10.0, 10.0
    cmin, cmax = -2.0, 0.7

    try:
        ans = input(f"Energy window (E-EF) ymin ymax [{ymin} {ymax}]: ").strip()
        if ans:
            a = ans.split()
            if len(a) >= 2:
                ymin, ymax = float(a[0]), float(a[1])
    except Exception:
        pass

    try:
        ans = input(f"Colorbar range for log(DOS) cmin cmax [{cmin} {cmax}]: ").strip()
        if ans:
            a = ans.split()
            if len(a) >= 2:
                cmin, cmax = float(a[0]), float(a[1])
    except Exception:
        pass

    # Build xtics from band.in when possible
    xtics = _build_xtics_from_band_in(
        cwd=cwd,
        band_in_candidates=("espresso.band.in",),
        x_mode="index",
        n_total=Nk,
    )
    # Ni-workflow fallback (matches your reference Ni script)
    if xtics is None and Nk == 97:
        xtics = f'("X" 1, "{_label_to_gnuplot("Gamma")}" 41, "K" 83, "X" 97)'

    # Decide which orbital-summed files to plot (TOTAL_s/d/p/f if present)
    datasets: List[Tuple[str, Path]] = [("tot", total_file)]
    for orb in ("s", "p", "d", "f"):
        cand = sumdir / f"TOTAL_{orb}.dat"
        if cand.exists():
            datasets.append((orb, cand))

    # Output PNG naming
    outbase = f"{prefix_guess}.kpdos"
    gp_script = cwd / f"{outbase}.gnuplot"

    def png_name(tag: str, spin_tag: str) -> str:
        if tag == "tot":
            return f"{outbase}_{spin_tag}.png"
        return f"{outbase}_{tag}_{spin_tag}.png"

    # Write gnuplot script
    lines: List[str] = []
    lines += [
        "reset",
        "set term pngcairo enhanced size 1200,800",
        "set pm3d map",
        "set view map",
        "set size ratio -1",
        "set grid xtics ytics",
        "set xlabel 'k-point index'",
        "set ylabel 'E - E_F (eV)'",
        "set cblabel 'log(DOS)'",
        f"ef = {ef:.10f}",
        "f(x)=log(x+1e-12)",
        f"set xrange [1:{Nk}]",
        f"set yrange [{ymin}:{ymax}]",
        f"set cbrange [{cmin}:{cmax}]",
    ]
    if xtics:
        lines.append(f"set xtics {xtics}")

    for tag, fpath in datasets:
        rel = fpath.relative_to(cwd).as_posix()
        title_base = "TOTAL" if tag == "tot" else f"TOTAL {tag}"
        if spin:
            # up
            lines += [
                f"set output '{png_name(tag, 'up')}'",
                f"set title '{title_base} (spin up)'",
                f"splot '{rel}' u 1:($2-ef):(f($3)) w pm3d notitle",
            ]
            # down
            lines += [
                f"set output '{png_name(tag, 'dw')}'",
                f"set title '{title_base} (spin down)'",
                f"splot '{rel}' u 1:($2-ef):(f($4)) w pm3d notitle",
            ]
        else:
            lines += [
                f"set output '{png_name(tag, 'tot')}'",
                f"set title '{title_base}'",
                f"splot '{rel}' u 1:($2-ef):(f($3)) w pm3d notitle",
            ]

    gp_script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[write] {gp_script.name}")

    # Run gnuplot
    cmd = [gp, gp_script.name]
    log(f"[cmd] {shlex.join(cmd)}")
    try:
        with logfile.open("a", encoding="utf-8", errors="replace") as logf:
            proc = subprocess.run(cmd, cwd=str(cwd), stdout=logf, stderr=logf, text=True)
        if proc.returncode != 0:
            log(f"[warn] gnuplot returned nonzero ({proc.returncode}). Check {logfile.name}")
            return 2
    except Exception as e:
        log(f"[error] gnuplot failed: {e}")
        return 2

    log("[ok] kPDOS PNG plots generated.")
    return 0


def internal_gnuplot_projbands(
    *,
    cwd: Path,
    projbands_file: str,
    logfile: Path,
    append: bool,
) -> int:
    """Generate a PNG projected-band plot from an AWK-produced projbands file.

    Expected columns in projbands_file:
      1: ik
      2: klen
      3: E - E_F (eV)
      4: total projection weight
      5..: projection weights for selected states (from projwfc_to_bands.awk)

    For the Silicene example (4 states = s, pz, px, py):
      sigma = col5 + col7 + col8
      pi    = col6
    """
    logfile.parent.mkdir(parents=True, exist_ok=True)
    if not append:
        logfile.write_text("# gnuplot projbands log\n", encoding="utf-8")
    else:
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write("\n# --- gnuplot projbands (append) ---\n")

    def log(msg: str) -> None:
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write(msg + "\n")

    gp = shutil.which("gnuplot")
    if gp is None:
        log("[warn] gnuplot not found in PATH. Skipping projbands PNG plot.")
        return 0

    data = cwd / projbands_file
    if not data.exists():
        log(f"[missing] {projbands_file}")
        return 2

    # Determine Nk, x-range (klen), and column count
    xmin, xmax = None, None
    ncol = 0
    Nk = 0
    try:
        with data.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = line.split()
                ncol = max(ncol, len(parts))
                try:
                    ik = int(float(parts[0]))
                    Nk = max(Nk, ik)
                except Exception:
                    pass
                if len(parts) >= 2:
                    try:
                        x = float(parts[1])
                        xmin = x if xmin is None else min(xmin, x)
                        xmax = x if xmax is None else max(xmax, x)
                    except Exception:
                        pass
    except Exception as e:
        log(f"[error] Failed to read {data.name}: {e}")
        return 2

    if xmin is None or xmax is None:
        xmin, xmax = 0.0, 1.0
    if Nk <= 0:
        Nk = 1

    ymin, ymax = -8.0, 8.0
    try:
        ans = input(f"Energy window (E-EF) ymin ymax [{ymin} {ymax}]: ").strip()
        if ans:
            a = ans.split()
            if len(a) >= 2:
                ymin, ymax = float(a[0]), float(a[1])
    except Exception:
        pass

    # xtics from band.in if possible (use klen)
    xtics = _build_xtics_from_band_in(
        cwd=cwd,
        band_in_candidates=("espresso.band.in",),
        x_mode="klen",
        n_total=Nk,
        projbands_path=data,
    )

    # Build plot expressions
    nproj = max(0, ncol - 4)
    out_png = f"{data.name}.png"
    gp_script = f"{data.name}.gnuplot"

    # Default radius scale (works for 0..1 projections)
    radius_scale = 30.0
    try:
        ans = input(f"Circle radius scale (bigger -> smaller circles) [{radius_scale}]: ").strip()
        if ans:
            radius_scale = float(ans)
    except Exception:
        pass

    if nproj >= 4:
        # Assume [s, pz, px, py] ordering (Silicene example)
        sigma_expr = "($5+$7+$8)"
        pi_expr = "($6)"
        p1_label = "{/Symbol s}"
        p2_label = "{/Symbol p}"
        plots = [
            f"'{data.name}' u 2:3:(radius({sigma_expr})) w circles t '{p1_label}'",
            f"'' u 2:3:(radius({pi_expr})) w circles t '{p2_label}'",
        ]
    elif nproj >= 1:
        # Fallback: just plot total weight as circles (column4)
        plots = [f"'{data.name}' u 2:3:(radius($4)) w circles t 'weight'"]
    else:
        log("[warn] Not enough columns to plot circles. Need at least 5 columns.")
        return 2

    lines = [
        "reset",
        "set term pngcairo enhanced size 1200,800",
        f"set output '{out_png}'",
        "set xlabel 'k-path'",
        "set ylabel 'E - E_F (eV)'",
        "set grid xtics",
        "set key top right",
        f"set xrange [{xmin}:{xmax}]",
        f"set yrange [{ymin}:{ymax}]",
        "set style fill transparent solid 0.5 noborder",
        f"radius(x)=x/{radius_scale}",
    ]
    if xtics:
        lines.append(f"set xtics {xtics}")
    lines.append("plot " + ", \
     ".join(plots))

    (cwd / gp_script).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[write] {gp_script}")

    cmd = [gp, gp_script]
    log(f"[cmd] {shlex.join(cmd)}")
    try:
        with logfile.open("a", encoding="utf-8", errors="replace") as logf:
            proc = subprocess.run(cmd, cwd=str(cwd), stdout=logf, stderr=logf, text=True)
        if proc.returncode != 0:
            log(f"[warn] gnuplot returned nonzero ({proc.returncode}). Check {logfile.name}")
            return 2
    except Exception as e:
        log(f"[error] gnuplot failed: {e}")
        return 2

    log(f"[ok] Wrote {out_png}")
    return 0


# ---------------------------
# Internal: sumpdos.x (auto)
# ---------------------------

_PDOS_FILE_RE = re.compile(r"\.pdos_atm#\d+\((?P<species>[^)]+)\)_wfc#\d+\((?P<orb>[^)]+)\)")


def _safe_label(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def _base_orb(orb: str) -> str:
    """Collapse SOC/noncollinear labels like 'p_j0.5' -> 'p'."""
    return re.sub(r"_j[0-9.]+$", "", orb)


def internal_sumpdos_auto(
    *,
    cwd: Path,
    projwfc_in_candidates: Tuple[str, ...],
    outdir_name: str,
    logfile: Path,
    append: bool,
) -> int:
    """Auto-run sumpdos.x by detecting projwfc PDOS output files.

    - Works for normal PDOS and SOC/noncollinear PDOS.
    - Produces per-element sums and system-wide totals.

    Output files written into <outdir_name>/
      - <Element>_tot.dat
      - <Element>_<orb>.dat        (e.g. p_j0.5)
      - <Element>_<baseorb>.dat    (e.g. p)
      - TOTAL_tot.dat
      - TOTAL_<orb>.dat
      - TOTAL_<baseorb>.dat

    If a group has only one file, it is copied so you still get a consistent output set.
    """

    logfile.parent.mkdir(parents=True, exist_ok=True)
    if not append:
        logfile.write_text("# sumpdos-auto log\n", encoding="utf-8")
    else:
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write("\n# --- sumpdos-auto (append) ---\n")

    def log(msg: str) -> None:
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write(msg + "\n")

    # Try to read filpdos from projwfc input (if available)
    proj_in = _pick_first_existing(cwd, projwfc_in_candidates)
    filpdos = None
    if proj_in is not None:
        filpdos = _read_qe_param(cwd / proj_in, "filpdos")

    # Collect PDOS files created by projwfc.x
    pdos_files: List[Path] = []
    if filpdos:
        pdos_files = sorted(cwd.glob(f"{filpdos}.pdos_atm#*"))

    if not pdos_files:
        pdos_files = sorted(cwd.glob("*.pdos_atm#*"))

    if not pdos_files:
        log("[warn] No PDOS files found (pattern '*.pdos_atm#*').")
        log("       Did projwfc.x finish successfully?")
        return 0

    # Parse and group
    by_species: Dict[str, List[Path]] = {}
    by_species_orb: Dict[Tuple[str, str], List[Path]] = {}
    by_species_base: Dict[Tuple[str, str], List[Path]] = {}
    by_orb: Dict[str, List[Path]] = {}
    by_base: Dict[str, List[Path]] = {}

    parsed = 0
    for f in pdos_files:
        m = _PDOS_FILE_RE.search(f.name)
        if not m:
            continue
        parsed += 1
        sp = m.group("species")
        orb = m.group("orb")
        base = _base_orb(orb)

        by_species.setdefault(sp, []).append(f)
        by_species_orb.setdefault((sp, orb), []).append(f)
        by_species_base.setdefault((sp, base), []).append(f)
        by_orb.setdefault(orb, []).append(f)
        by_base.setdefault(base, []).append(f)

    if parsed == 0:
        log("[warn] Found PDOS files, but could not parse species/orbital labels from filenames.")
        log("       Will not run sumpdos.x automatically.")
        return 0

    outdir = cwd / outdir_name
    outdir.mkdir(parents=True, exist_ok=True)

    if proj_in is None:
        log("[info] projwfc input not found (filpdos unknown). Summing based on detected PDOS filenames.")
    else:
        log(f"[info] Using projwfc input: {proj_in}")
        if filpdos:
            log(f"[info] filpdos = {filpdos}")
        else:
            log(f"[info] filpdos not found in {proj_in}; using filename scan.")

    log(f"[info] Found {len(pdos_files)} PDOS files (parsed: {parsed}).")
    log(f"[info] Writing sums into: {outdir_name}/")

    def run_sumpdos(group: List[Path], out_path: Path) -> bool:
        """Create out_path from group. For 1 file, copy it; for >=2 run sumpdos.x."""
        if len(group) == 0:
            return False

        if len(group) == 1:
            src = group[0]
            try:
                shutil.copyfile(cwd / src.name, out_path)
                log(f"[copy] {src.name} -> {out_path.relative_to(cwd)}")
                return True
            except Exception as e:
                log(f"[error] copy failed: {src.name} -> {out_path.name}: {e}")
                return False

        cmd = ["sumpdos.x"] + [g.name for g in group]
        log(f"[cmd] {shlex.join(cmd)} > {out_path.relative_to(cwd)}")
        try:
            with out_path.open("w", encoding="utf-8", errors="replace") as outf, logfile.open(
                "a", encoding="utf-8", errors="replace"
            ) as logf:
                logf.write(f"\n# --- CMD: {shlex.join(cmd)}\n")
                proc = subprocess.run(
                    cmd,
                    cwd=str(cwd),
                    stdout=outf,
                    stderr=logf,
                    text=True,
                )
            if proc.returncode != 0:
                log(f"[warn] sumpdos.x returned nonzero ({proc.returncode}) for {out_path.name}")
                return False
            return True
        except FileNotFoundError:
            log("[error] sumpdos.x not found in PATH.")
            return False
        except Exception as e:
            log(f"[error] sumpdos.x failed: {e}")
            return False

    made = 0

    # --- Per species total ---
    for sp, files in sorted(by_species.items(), key=lambda kv: kv[0]):
        if run_sumpdos(files, outdir / f"{_safe_label(sp)}_tot.dat"):
            made += 1

    # --- Per species + exact orbital (j-resolved if present) ---
    for (sp, orb), files in sorted(by_species_orb.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        out_name = f"{_safe_label(sp)}_{_safe_label(orb)}.dat"
        if run_sumpdos(files, outdir / out_name):
            made += 1

    # --- Per species + base orbital (j-collapsed) ---
    # Only write if it would add new information (e.g., multiple j components)
    for (sp, base), files in sorted(by_species_base.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        # If base == orb for all files, this duplicates the exact-orb output. We skip unless it merges multiple orbs.
        # We detect this by checking if there are multiple distinct orb labels contributing to this base.
        distinct_orbs = {m.group("orb") for m in (_PDOS_FILE_RE.search(f.name) for f in files) if m}
        if len(distinct_orbs) <= 1 and next(iter(distinct_orbs), base) == base:
            continue
        out_name = f"{_safe_label(sp)}_{_safe_label(base)}.dat"
        if run_sumpdos(files, outdir / out_name):
            made += 1

    # --- System-wide totals ---
    all_parsed_files: List[Path] = []
    seen = set()
    for files in by_species.values():
        for f in files:
            if f.name not in seen:
                seen.add(f.name)
                all_parsed_files.append(f)

    if run_sumpdos(all_parsed_files, outdir / "TOTAL_tot.dat"):
        made += 1

    for orb, files in sorted(by_orb.items(), key=lambda kv: kv[0]):
        out_name = f"TOTAL_{_safe_label(orb)}.dat"
        if run_sumpdos(files, outdir / out_name):
            made += 1

    for base, files in sorted(by_base.items(), key=lambda kv: kv[0]):
        # Same duplicate guard: only if merges multiple distinct orb labels
        distinct_orbs = {m.group("orb") for m in (_PDOS_FILE_RE.search(f.name) for f in files) if m}
        if len(distinct_orbs) <= 1 and next(iter(distinct_orbs), base) == base:
            continue
        out_name = f"TOTAL_{_safe_label(base)}.dat"
        if run_sumpdos(files, outdir / out_name):
            made += 1

    log(f"[ok] Wrote/updated {made} summed PDOS files.")
    return 0


# --------------------------------
# Internal: collect *.frmsf outputs
# --------------------------------


def internal_collect_frmsf(
    *,
    cwd: Path,
    pw_in_candidates: Tuple[str, ...],
    logfile: Path,
    append: bool,
) -> int:
    """Collect *.frmsf files from outdir into the current folder (best-effort)."""

    logfile.parent.mkdir(parents=True, exist_ok=True)
    if not append:
        logfile.write_text("# collect-frmsf log\n", encoding="utf-8")

    def log(msg: str) -> None:
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()
        with logfile.open("a", encoding="utf-8", errors="replace") as f:
            f.write(msg + "\n")

    pw_in = _pick_first_existing(cwd, pw_in_candidates)
    if pw_in is None:
        log("[missing] Cannot find pw.x input file to read prefix/outdir.")
        log(f"          Candidates: {', '.join(pw_in_candidates)}")
        return 0

    prefix = _read_qe_param(cwd / pw_in, "prefix") or "espresso"
    outdir = _read_qe_param(cwd / pw_in, "outdir") or "./tmp"

    outdir_path = (cwd / outdir).expanduser().resolve() if not Path(outdir).is_absolute() else Path(outdir)
    if not outdir_path.exists():
        log(f"[warn] outdir does not exist: {outdir_path}")
        return 0

    # Modern QE typically writes: outdir/prefix_vfermi.frmsf and outdir/prefix_proj.frmsf
    # Older docs mention vfermi.frmsf and proj.frmsf. We grab anything matching these patterns.
    patterns = [
        f"{prefix}*_vfermi.frmsf",
        f"{prefix}*_proj.frmsf",
        "*vfermi.frmsf",
        "*proj.frmsf",
    ]

    copied = 0
    for pat in patterns:
        for f in outdir_path.glob(pat):
            dest = cwd / f.name
            try:
                shutil.copyfile(f, dest)
                log(f"[copy] {f} -> {dest}")
                copied += 1
            except Exception as e:
                log(f"[warn] copy failed for {f}: {e}")

    if copied == 0:
        log("[info] No *.frmsf files found to copy (this may be OK).")
        log("       Check your outdir for *_vfermi.frmsf or *_proj.frmsf.")
    else:
        log(f"[ok] Copied {copied} *.frmsf files into the run directory.")

    return 0


# -----------------
# Workflow registry
# -----------------


def build_workflows(args: argparse.Namespace) -> Dict[str, Tuple[str, List[Step]]]:
    """Return mapping: key -> (title, steps)."""

    fat_projwfc = args.fat_projwfc
    fat_bandsx = args.fat_bandsx
    fat_plotband = args.fat_plotband

    return {
        "1": (
            "SCF",
            [
                Step("PW SCF", "pw.x", ("espresso.scf.in",), "espresso.log.scf"),
            ],
        ),
        "2": (
            "VC-RELAX",
            [
                Step("PW VC-RELAX (vc-relax)", "pw.x", ("espresso.opt.in",), "espresso.log.opt"),
            ],
        ),
        "3": (
            "SCF + charge cube + potential cube",
            [
                Step("PW SCF", "pw.x", ("espresso.scf.in",), "espresso.log.scf"),
                Step("pp.x (charge cube)", "pp.x", ("espresso.pp.chg.in",), "espresso.log.pp.chg"),
                Step("pp.x (potential cube)", "pp.x", ("espresso.pp.pot.in",), "espresso.log.pp.pot"),
            ],
        ),
        "4": (
            "DOS / PDOS (SCF + NSCF + dos.x + projwfc.x + sumpdos)",
            [
                Step("PW SCF", "pw.x", ("espresso.scf.in",), "espresso.log.scf"),
                Step(
                    "PW NSCF (for DOS/PDOS)",
                    "pw.x",
                    ("espresso.dos.in", "espresso.nscf.in"),
                    "espresso.log.nscf",
                ),
                Step("dos.x (total DOS)", "dos.x", ("espresso.dos.in", "espresso.dosx.in"), "espresso.log.dos", mpi=False),
                Step(
                    "projwfc.x (PDOS)",
                    "projwfc.x",
                    ("espresso.pdos.in", "espresso.projwfc.in", "espresso.dos.in"),
                    "espresso.log.pdos",
                    mpi=False,
                ),
                Step(
                    "sumpdos.x (auto sum PDOS by element/orbital + TOTAL)",
                    "__sumpdos_pdos__",
                    ("espresso.pdos.in", "espresso.projwfc.in", "espresso.dos.in"),
                    "espresso.log.sumpdos.pdos",
                    mpi=False,
                    use_in_flag=False,
                    internal=True,
                ),
            ],
        ),
        "5": (
            "BANDS + k-resolved DOS (kPDOS) + sumpdos",
            [
                Step("PW SCF", "pw.x", ("espresso.scf.in",), "espresso.log.scf"),
                Step("PW BANDS (k-path)", "pw.x", ("espresso.band.in",), "espresso.log.bands"),
                Step("bands.x", "bands.x", ("espresso.bandsx.in", "espresso.band.in"), "espresso.log.bandsx", mpi=False),
                Step(
                    "plotband.x (band plot data)",
                    "plotband.x",
                    ("espresso.plotband.in", "espresso.band.plotband.in"),
                    "espresso.log.plotband",
                    mpi=False,
                    use_in_flag=False,
                ),
                Step(
                    "projwfc.x (k-resolved DOS / kPDOS)",
                    "projwfc.x",
                    ("espresso.kpdos.in", "espresso.projwfc.kpdos.in"),
                    "espresso.log.kpdos",
                    mpi=False,
                ),
                Step(
                    "sumpdos.x (auto sum kPDOS by element/orbital + TOTAL)",
                    "__sumpdos_kpdos__",
                    ("espresso.kpdos.in", "espresso.projwfc.kpdos.in"),
                    "espresso.log.sumpdos.kpdos",
                    mpi=False,
                    use_in_flag=False,
                    internal=True,
                ),
            ],
        ),
        "6": (
            "PHONON (single-q): SCF + ph.x + dynmat.x",
            [
                Step("PW SCF (phonon)", "pw.x", ("espresso.phonon.in", "espresso.scf.in"), "espresso.log.scf.ph"),
                Step("ph.x (single q)", "ph.x", ("espresso.ph.in",), "espresso.log.ph"),
                Step("dynmat.x", "dynmat.x", ("espresso.dynamat.in",), "espresso.log.dynmat", mpi=False),
            ],
        ),
        "7": (
            "PHONON DISPERSION: ph.x + q2r.x + matdyn.x",
            [
                Step(
                    "PW SCF (phonon dispersion) [optional]",
                    "pw.x",
                    ("espresso.phdisp.in", "espresso.scf.in"),
                    "espresso.log.scf.phdisp",
                ),
                Step("ph.x (dispersion)", "ph.x", ("espresso.ph.disp.in",), "espresso.log.ph.disp"),
                Step("q2r.x", "q2r.x", ("espresso.q2r.in",), "espresso.log.q2r", mpi=False),
                Step("matdyn.x (phonon DOS)", "matdyn.x", ("espresso.phdos.in",), "espresso.log.matdyn.dos", mpi=False),
                Step("matdyn.x (phonon bands)", "matdyn.x", ("espresso.phband.in",), "espresso.log.matdyn.band", mpi=False),
            ],
        ),
        "8": (
            "FAT BANDS / Projected bands (choose: Pt plotband / Ni kPDOS / Silicene AWK)",
            [
                Step("PW SCF", "pw.x", ("espresso.scf.in",), "espresso.log.scf"),
                Step("PW BANDS (k-path)", "pw.x", ("espresso.band.in",), "espresso.log.bands"),
                Step(
                    "projwfc.x (fatband projections)",
                    "projwfc.x",
                    (fat_projwfc,),
                    "espresso.log.fatband.projwfc",
                    mpi=False,
                ),
                Step(
                    "sumpdos.x (auto sum fatband PDOS by element/orbital + TOTAL)",
                    "__sumpdos_fatband__",
                    (fat_projwfc,),
                    "espresso.log.sumpdos.fatband",
                    mpi=False,
                    use_in_flag=False,
                    internal=True,
                ),
                Step("bands.x (fatband extract)", "bands.x", (fat_bandsx,), "espresso.log.fatband.bandsx", mpi=False),
                Step(
                    "Prepare fatband (link <filband>.proj + set E_Fermi)",
                    "__prepare_fatband__",
                    (fat_projwfc, fat_bandsx, fat_plotband),
                    "espresso.log.fatband.prepare",
                    mpi=False,
                    use_in_flag=False,
                    internal=True,
                ),
                Step(
                    "plotband.x (fatband)",
                    "plotband.x",
                    (fat_plotband,),
                    "espresso.log.fatband.plotband",
                    mpi=False,
                    use_in_flag=False,
                ),
                Step(
                    "Make <plotband_output>.all (merge plotband.x chunks)",
                    "__plotband_make_all__",
                    (fat_plotband,),
                    "espresso.log.fatband.all",
                    mpi=False,
                    use_in_flag=False,
                    internal=True,
                ),
                Step(
                    "gnuplot (fatband PNG from .all)",
                    "__gnuplot_fatband__",
                    (fat_plotband,),
                    "espresso.log.fatband.gnuplot",
                    mpi=False,
                    use_in_flag=False,
                    internal=True,
                ),
            ],
        ),
        "9": (
            "FERMI SURFACE (fs.x + FermiSurfer inputs)",
            [
                Step("PW SCF", "pw.x", ("espresso.scf.in",), "espresso.log.scf"),
                Step(
                    "PW BANDS (dense uniform k-grid for FS)",
                    "pw.x",
                    ("espresso.fs.band.in", "espresso.fs.bands.in"),
                    "espresso.log.fs.bands",
                ),
                Step("fs.x (write *.bxsf for XCrySDen)", "fs.x", ("espresso.fs.in", "espresso.fsx.in"), "espresso.log.fsx"),
                Step(
                    "fermi_velocity.x (Fermi velocity -> *.frmsf for FermiSurfer)",
                    "fermi_velocity.x",
                    ("espresso.fs.band.in", "espresso.fs.bands.in"),
                    "espresso.log.fermi_velocity",
                    mpi=False,
                ),
                Step(
                    "projwfc.x (generate atomic_proj.* for fermi_proj)",
                    "projwfc.x",
                    ("espresso.fs.proj.in",),
                    "espresso.log.fs.projwfc",
                    mpi=False,
                ),
                Step(
                    "fermi_proj.x (orbital character -> *.frmsf for FermiSurfer)",
                    "fermi_proj.x",
                    ("espresso.fs.proj.in",),
                    "espresso.log.fermi_proj",
                    mpi=False,
                ),
                Step(
                    "Collect *.frmsf from outdir into this folder (optional)",
                    "__collect_frmsf__",
                    ("espresso.fs.band.in", "espresso.scf.in"),
                    "espresso.log.collect_frmsf",
                    mpi=False,
                    use_in_flag=False,
                    internal=True,
                ),
            ],
        ),
    }


def prompt_workflow(workflows: Dict[str, Tuple[str, List[Step]]]) -> str:
    print("\n" + "=" * 80)
    print("Select which workflow to run:")
    for key in sorted(workflows.keys(), key=lambda x: int(x)):
        title, _ = workflows[key]
        print(f"  {key}. {title}")
    print("  q. Quit")
    print("=" * 80)

    while True:
        ans = input("> ").strip().lower()
        if ans in {"q", "quit"}:
            return "q"
        if ans in workflows:
            return ans
        print(f"Invalid selection. Choose 1-{len(workflows)} or q.")


# -----------------------------
# Fatband method selector (Pt/Ni/Silicene)
# -----------------------------

def prompt_fatband_style() -> str:
    print("\n" + "=" * 80)
    print("Workflow 8: choose the fatband / projected-band method")
    print("  1. pt       -> plotband.x projected bands (SOC/noncollinear supported)")
    print("  2. ni       -> k-resolved DOS (kPDOS) colormap along k-path")
    print("  3. silicene -> extract projected bands from projwfc.x stdout (AWK)")
    print("  q. quit")
    print("=" * 80)

    while True:
        ans = input("> ").strip().lower()
        if ans in {"1", "pt", "p"}:
            return "pt"
        if ans in {"2", "ni", "n"}:
            return "ni"
        if ans in {"3", "silicene", "s"}:
            return "silicene"
        if ans in {"q", "quit"}:
            raise SystemExit(0)
        print("Invalid choice. Use 1/2/3 or q.")


def build_fatband_steps(style: str, args: argparse.Namespace) -> List[Step]:
    """Return workflow-8 steps for the selected method.

    * pt       : bands.x + plotband.x projected bands (Pt example style)
    * ni       : projwfc.x kresolveddos colormap (Ni example style)
    * silicene : projwfc.x stdout -> AWK -> projbands (Silicene example style)
    """

    fat_projwfc = args.fat_projwfc
    fat_bandsx = args.fat_bandsx
    fat_plotband = args.fat_plotband

    if style == "pt":
        return [
            Step("PW SCF", "pw.x", ("espresso.scf.in",), "espresso.log.scf"),
            Step("PW BANDS (k-path)", "pw.x", ("espresso.band.in",), "espresso.log.bands"),
            Step(
                "projwfc.x (fatband projections)",
                "projwfc.x",
                (fat_projwfc,),
                "espresso.log.fatband.projwfc",
                mpi=False,
            ),
            Step(
                "sumpdos.x (auto sum fatband PDOS by element/orbital + TOTAL)",
                "__sumpdos_fatband__",
                (fat_projwfc,),
                "espresso.log.sumpdos.fatband",
                mpi=False,
                use_in_flag=False,
                internal=True,
            ),
            Step("bands.x (fatband extract)", "bands.x", (fat_bandsx,), "espresso.log.fatband.bandsx", mpi=False),
            Step(
                "Prepare fatband (link <filband>.proj + set E_Fermi)",
                "__prepare_fatband__",
                (fat_projwfc, fat_bandsx, fat_plotband),
                "espresso.log.fatband.prepare",
                mpi=False,
                use_in_flag=False,
                internal=True,
            ),
            Step(
                "plotband.x (fatband)",
                "plotband.x",
                (fat_plotband,),
                "espresso.log.fatband.plotband",
                mpi=False,
                use_in_flag=False,
            ),
            Step(
                "Make <plotband_output>.all (merge plotband.x chunks)",
                "__plotband_make_all__",
                (fat_plotband,),
                "espresso.log.fatband.all",
                mpi=False,
                use_in_flag=False,
                internal=True,
            ),
            Step(
                "gnuplot (fatband PNG from .all)",
                "__gnuplot_fatband__",
                (fat_plotband,),
                "espresso.log.fatband.gnuplot",
                mpi=False,
                use_in_flag=False,
                internal=True,
            ),
        ]

    if style == "ni":
        return [
            Step("PW SCF", "pw.x", ("espresso.scf.in",), "espresso.log.scf"),
            Step("PW BANDS (k-path)", "pw.x", ("espresso.band.in",), "espresso.log.bands"),
            Step(
                "projwfc.x (k-resolved DOS / kPDOS)",
                "projwfc.x",
                ("espresso.kpdos.in", "espresso.projwfc.kpdos.in"),
                "espresso.log.kpdos",
                mpi=False,
            ),
            Step(
                "sumpdos.x (auto sum kPDOS by element/orbital + TOTAL)",
                "__sumpdos_kpdos__",
                ("espresso.kpdos.in", "espresso.projwfc.kpdos.in"),
                "espresso.log.sumpdos.kpdos",
                mpi=False,
                use_in_flag=False,
                internal=True,
            ),
            Step(
                "Plot k-resolved DOS (gnuplot PNG)",
                "__gnuplot_kpdos__",
                ("espresso.kpdos.in",),
                "espresso.log.kpdos.plot",
                mpi=False,
                use_in_flag=False,
                internal=True,
            ),

        ]

    if style == "silicene":
        return [
            Step("PW SCF", "pw.x", ("espresso.scf.in",), "espresso.log.scf"),
            Step("PW BANDS (k-path)", "pw.x", ("espresso.band.in",), "espresso.log.bands"),
            Step(
                "projwfc.x (k-resolved DOS / kPDOS) [writes stdout we will parse]",
                "projwfc.x",
                ("espresso.kpdos.in", "espresso.projwfc.kpdos.in"),
                "espresso.log.kpdos",
                mpi=False,
            ),
            Step(
                "Extract projected bands from projwfc stdout (AWK)",
                "__projwfc_to_bands__",
                ("espresso.log.kpdos", "projwfc_to_bands.awk"),
                "espresso.log.projbands",
                mpi=False,
                use_in_flag=False,
                internal=True,
            ),
            Step(
                "Plot projected bands (gnuplot PNG)",
                "__gnuplot_projbands__",
                ("espresso.projbands",),
                "espresso.log.projbands.plot",
                mpi=False,
                use_in_flag=False,
                internal=True,
            ),

        ]

    raise ValueError(f"Unknown fatband style: {style}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Menu-driven QE workflow runner (mpirun + tee) + PDOS/kPDOS + fatband + fermi-surface")
    ap.add_argument("workdir", nargs="?", default=".", help="Folder where the input files are located (default: .)")
    ap.add_argument("--np", type=int, default=int(os.environ.get("DFT_NPROCS", os.environ.get("NPROCS", "8"))), help="MPI ranks (default: DFT_NPROCS/NPROCS/8)")
    ap.add_argument("--mpirun", default=os.environ.get("DFT_MPIRUN", "mpirun"), help='MPI launcher executable (default: DFT_MPIRUN/mpirun)')
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands and exit")
    ap.add_argument("--workflow", choices=[str(i) for i in range(1, 10)], help="Run workflow N directly (skip menu)")

    ap.add_argument("--fat-style", choices=["pt","ni","silicene"], default=None,
                    help="Workflow 8 only: choose fatband method. If omitted, you will be prompted.")

    # Fatband filenames (can override)
    ap.add_argument("--fat-projwfc", default="espresso.fatband.projwfc.in", help="Fatband projwfc.x input")
    ap.add_argument("--fat-bandsx", default="espresso.fatband.bandsx.in", help="Fatband bands.x input")
    ap.add_argument("--fat-plotband", default="espresso.fatband.plotband.in", help="Fatband plotband.x input")
    ap.add_argument(
        "--fat-prefer-proj",
        choices=["up", "down", "plain"],
        default="up",
        help="Which projwfc file to prefer when creating <filband>.proj (default: up)",
    )

    args = ap.parse_args(argv)

    cwd = Path(args.workdir).expanduser().resolve()
    if not cwd.exists() or not cwd.is_dir():
        print(f"Error: workdir does not exist or is not a directory: {cwd}", file=sys.stderr)
        return 2

    workflows = build_workflows(args)

    wf_key = args.workflow or prompt_workflow(workflows)
    if wf_key == "q":
        print("Quitting.")
        return 0

    wf_title, steps = workflows[wf_key]

    # Workflow 8 (Fat bands) supports multiple plotting methods (Pt/Ni/Silicene)
    if wf_key == "8":
        fat_style = args.fat_style or prompt_fatband_style()
        steps = build_fatband_steps(fat_style, args)
        wf_title = f"FAT BANDS ({fat_style})"

    print(f"\nSelected workflow {wf_key}: {wf_title}")

    total = len(steps)

    # Dry-run: show commands and exit
    if args.dry_run:
        print(f"Workdir: {cwd}")
        for i, st in enumerate(steps, 1):
            chosen = _pick_first_existing(cwd, st.infiles)
            if st.internal:
                print(f"{i:02d}. {st.name}  (internal)  (log: {st.logfile})")
                continue
            if chosen is None:
                print(f"{i:02d}. {st.name}  [missing input] candidates: {', '.join(st.infiles)}")
                continue
            cmd, stdin_path = build_cmd(
                mpirun=args.mpirun,
                np=args.np,
                exe=st.exe,
                infile=chosen,
                mpi=st.mpi,
                use_in_flag=st.use_in_flag,
            )
            cmd_s = shlex.join(cmd)
            if stdin_path is not None:
                cmd_s += f" < {stdin_path}"
            print(f"{i:02d}. {st.name}")
            print(f"    {cmd_s}  (log: {st.logfile})")
        return 0

    # Run steps interactively
    for i, st in enumerate(steps, 1):
        chosen_infile = None if st.internal else _pick_first_existing(cwd, st.infiles)

        while True:
            action = prompt_action(i, total, st, cwd, chosen_infile)
            if action == "invalid":
                print("Invalid choice. Use Enter, s, or q.")
                continue
            break

        if action == "quit":
            print("Quitting.")
            return 0
        if action == "skip":
            print(f"[skip] {st.name}")
            continue

        log_path = cwd / st.logfile
        try:
            append = prompt_log_mode(log_path)
        except SystemExit:
            return 0

        # ----------------
        # Internal steps
        # ----------------

        if st.internal and st.exe == "__prepare_fatband__":
            print("\nRunning internal prepare-fatband step...")
            projwfc_in = _pick_first_existing(cwd, (st.infiles[0],))
            bandsx_in = _pick_first_existing(cwd, (st.infiles[1],))
            plotband_in = _pick_first_existing(cwd, (st.infiles[2],))
            if projwfc_in is None or bandsx_in is None or plotband_in is None:
                print("[missing] Fatband input files are missing. Cannot prepare.")
                return 2

            rc = internal_prepare_fatband(
                cwd=cwd,
                projwfc_in=projwfc_in,
                bandsx_in=bandsx_in,
                plotband_in=plotband_in,
                scf_log_candidates=["espresso.log.scf", "espresso.scf.out", "scf.out", "espresso.dos", "espresso.log.dos", "espresso.log.nscf", "espresso.log.bands", "espresso.log.fatband.projwfc", "espresso.log.pdos", "espresso.log.kpdos"],
                prefer_proj=args.fat_prefer_proj,
                logfile=log_path,
                append=append,
            )
            if rc != 0:
                print(f"\n[FAILED] Internal step exit code: {rc}")
                print("Choose: [c]=continue  [q]=quit")
                ans = input("> ").strip().lower()
                if ans not in {"c", "continue"}:
                    return rc
            else:
                print("\n[OK] prepare-fatband finished with exit code 0.")
            continue

        if st.internal and st.exe == "__plotband_make_all__":
            print("\nRunning internal plotband-make-all step...")
            plotband_in = _pick_first_existing(cwd, (st.infiles[0],)) if st.infiles else None
            if plotband_in is None:
                print("[missing] Cannot find plotband input file to detect output chunks.")
                return 2

            rc = internal_plotband_make_all(
                cwd=cwd,
                plotband_in=plotband_in,
                outfile=None,
                logfile=log_path,
                append=append,
            )
            if rc != 0:
                print(f"\n[FAILED] Internal plotband-make-all exit code: {rc}")
                print("Choose: [c]=continue  [q]=quit")
                ans = input("> ").strip().lower()
                if ans not in {"c", "continue"}:
                    return rc
            else:
                print("\n[OK] plotband-make-all finished with exit code 0.")
            continue

        if st.internal and st.exe == "__gnuplot_fatband__":
            print("\nRunning internal gnuplot fatband step...")
            plotband_in = _pick_first_existing(cwd, (st.infiles[0],)) if st.infiles else None
            if plotband_in is None:
                print("[missing] Cannot find plotband input file to build gnuplot script.")
                return 2

            rc = internal_plotband_gnuplot(
                cwd=cwd,
                plotband_in=plotband_in,
                allfile=None,
                pngfile=None,
                logfile=log_path,
                append=append,
            )
            if rc != 0:
                print(f"\n[FAILED] Internal gnuplot fatband exit code: {rc}")
                print("Choose: [c]=continue  [q]=quit")
                ans = input("> ").strip().lower()
                if ans not in {"c", "continue"}:
                    return rc
            else:
                print("\n[OK] gnuplot fatband step finished with exit code 0.")
            continue

        if st.internal and st.exe == "__projwfc_to_bands__":
            print("\nRunning internal projwfc->bands extraction (AWK) step...")
            rc = internal_projwfc_to_bands(
                cwd=cwd,
                projwfc_log=st.infiles[0] if len(st.infiles) > 0 else "",
                awk_script=st.infiles[1] if len(st.infiles) > 1 else "projwfc_to_bands.awk",
                outfile=st.infiles[2] if len(st.infiles) > 2 else "espresso.projbands",
                logfile=log_path,
                append=append,
            )
            if rc != 0:
                print(f"\n[FAILED] Internal projwfc->bands exit code: {rc}")
                print("Choose: [c]=continue  [q]=quit")
                ans = input("> ").strip().lower()
                if ans not in {"c", "continue"}:
                    return rc
            else:
                print("\n[OK] projwfc->bands step finished with exit code 0.")
            continue

        if st.internal and st.exe == "__gnuplot_kpdos__":
            print("\nRunning internal gnuplot kPDOS plotting step...")
            kpdos_in = _pick_first_existing(cwd, (st.infiles[0],))
            if kpdos_in is None:
                print("[missing] kPDOS input file is missing. Cannot plot.")
                return 2

            rc = internal_gnuplot_kpdos(
                cwd=cwd,
                kpdos_in=kpdos_in,
                logfile=log_path,
                append=append,
            )
            if rc != 0:
                print(f"\n[FAILED] Internal gnuplot kPDOS step exit code: {rc}")
                print("Choose: [c]=continue  [q]=quit")
                ans = input("> ").strip().lower()
                if ans not in {"c", "continue"}:
                    return rc
            else:
                print("\n[OK] gnuplot kPDOS step finished with exit code 0.")
            continue

        if st.internal and st.exe == "__gnuplot_projbands__":
            print("\nRunning internal gnuplot projbands plotting step...")
            projbands = _pick_first_existing(cwd, (st.infiles[0],))
            if projbands is None:
                print("[missing] projbands file is missing. Cannot plot.")
                return 2

            rc = internal_gnuplot_projbands(
                cwd=cwd,
                projbands_file=projbands,
                logfile=log_path,
                append=append,
            )
            if rc != 0:
                print(f"\n[FAILED] Internal gnuplot projbands step exit code: {rc}")
                print("Choose: [c]=continue  [q]=quit")
                ans = input("> ").strip().lower()
                if ans not in {"c", "continue"}:
                    return rc
            else:
                print("\n[OK] gnuplot projbands step finished with exit code 0.")
            continue

        if st.internal and st.exe in {"__sumpdos_pdos__", "__sumpdos_kpdos__", "__sumpdos_fatband__"}:
            label = "PDOS" if st.exe == "__sumpdos_pdos__" else ("kPDOS" if st.exe == "__sumpdos_kpdos__" else "fatband")
            outdir_name = "sum_pdos" if st.exe == "__sumpdos_pdos__" else ("sum_kpdos" if st.exe == "__sumpdos_kpdos__" else "sum_fatband_pdos")
            print(f"\nRunning internal sumpdos-auto step ({label})...")

            rc = internal_sumpdos_auto(
                cwd=cwd,
                projwfc_in_candidates=st.infiles,
                outdir_name=outdir_name,
                logfile=log_path,
                append=append,
            )
            if rc != 0:
                print(f"\n[FAILED] Internal sumpdos step exit code: {rc}")
                print("Choose: [c]=continue  [q]=quit")
                ans = input("> ").strip().lower()
                if ans not in {"c", "continue"}:
                    return rc
            else:
                print(f"\n[OK] sumpdos-auto ({label}) finished with exit code 0.")
            continue

        if st.internal and st.exe == "__collect_frmsf__":
            print("\nRunning internal collect-frmsf step...")
            rc = internal_collect_frmsf(
                cwd=cwd,
                pw_in_candidates=st.infiles,
                logfile=log_path,
                append=append,
            )
            if rc != 0:
                print(f"\n[FAILED] Internal collect-frmsf step exit code: {rc}")
                print("Choose: [c]=continue  [q]=quit")
                ans = input("> ").strip().lower()
                if ans not in {"c", "continue"}:
                    return rc
            else:
                print("\n[OK] collect-frmsf finished with exit code 0.")
            continue

        # ----------------
        # External steps
        # ----------------

        if chosen_infile is None:
            print("[missing] Input file not found. Candidates:")
            for c in st.infiles:
                print(f"  - {c}")

            # Offer template generation for common missing helpers
            can_gen: Optional[str] = None

            # Bands/kPDOS helper templates
            if st.exe == "bands.x" and any(c == "espresso.bandsx.in" for c in st.infiles):
                can_gen = "bandsx"
            elif st.exe == "plotband.x" and any(c in {"espresso.plotband.in", "espresso.band.plotband.in"} for c in st.infiles):
                can_gen = "plotband"
            elif st.exe == "projwfc.x" and any("kpdos" in c for c in st.infiles):
                can_gen = "kpdos"

            # Fermi-surface helper templates
            elif st.exe == "pw.x" and any(c == "espresso.fs.band.in" for c in st.infiles):
                can_gen = "fs_band"
            elif st.exe == "fs.x" and any(c == "espresso.fs.in" for c in st.infiles):
                can_gen = "fsx"
            elif st.exe in {"projwfc.x", "fermi_proj.x"} and any(c == "espresso.fs.proj.in" for c in st.infiles):
                can_gen = "fs_proj"

            while True:
                if can_gen:
                    print("Choose: [g]=generate template  [s]=skip  [q]=quit")
                else:
                    print("Choose: [s]=skip  [q]=quit")
                ans = input("> ").strip().lower()

                if ans in {"s", "skip"}:
                    break
                if ans in {"q", "quit"}:
                    return 2

                if can_gen and ans in {"g", "gen", "generate"}:
                    created = None
                    try:
                        if can_gen == "bandsx":
                            created = generate_bandsx_in(cwd)
                        elif can_gen == "plotband":
                            created = generate_plotband_in(cwd)
                        elif can_gen == "kpdos":
                            created = generate_kpdos_in(cwd)
                        elif can_gen == "fs_band":
                            created = generate_fs_band_in(cwd)
                        elif can_gen == "fsx":
                            created = generate_fsx_in(cwd)
                        elif can_gen == "fs_proj":
                            created = generate_fs_proj_in(cwd)
                    except Exception as e:
                        print(f"[error] Failed to generate template: {e}")
                        created = None

                    if created:
                        print(f"[write] Generated {created}")
                        chosen_infile = created
                        break

                    # If generator returned None because file exists, just use it
                    fallback_map = {
                        "bandsx": "espresso.bandsx.in",
                        "plotband": "espresso.plotband.in",
                        "kpdos": "espresso.kpdos.in",
                        "fs_band": "espresso.fs.band.in",
                        "fsx": "espresso.fs.in",
                        "fs_proj": "espresso.fs.proj.in",
                    }
                    fb = fallback_map.get(can_gen, "")
                    if fb and (cwd / fb).exists():
                        print(f"[info] {fb} already exists.")
                        chosen_infile = fb
                        break

                    print("[warn] Could not generate template. Choose again.")
                    continue

                print("Invalid choice.")

            if chosen_infile is None:
                continue

        cmd, stdin_path = build_cmd(
            mpirun=args.mpirun,
            np=args.np,
            exe=st.exe,
            infile=chosen_infile,
            mpi=st.mpi,
            use_in_flag=st.use_in_flag,
        )

        print("\nRunning:")
        print("  " + shlex.join(cmd) + (f" < {stdin_path}" if stdin_path is not None else ""))
        print(f"Logging to: {log_path} ({'append' if append else 'overwrite'})\n")

        try:
            rc = run_and_tee(cmd, log_path=log_path, cwd=cwd, append=append, stdin_path=stdin_path)
        except FileNotFoundError as e:
            missing = getattr(e, "filename", None) or str(e)
            print(f"\n[ERROR] Command not found: {missing}")
            print("Check your PATH / QE installation, or use --mpirun to set the MPI launcher.")
            return 127
        except OSError as e:
            print(f"\n[ERROR] Failed to start command: {e}")
            return 1

        if rc != 0:
            print(f"\n[FAILED] Exit code: {rc}")
            print("Choose: [c]=continue  [q]=quit")
            ans = input("> ").strip().lower()
            if ans not in {"c", "continue"}:
                return rc
        else:
            print(f"\n[OK] {st.name} finished with exit code 0.")

    print("\nWorkflow finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


