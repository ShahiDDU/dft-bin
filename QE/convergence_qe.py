#!/usr/bin/env python3
"""RunQE_convergence_v3.py

Convergence helper for Quantum ESPRESSO (pw.x):
  - ecutwfc / ecutrho convergence
  - k-point grid convergence (K_POINTS automatic)

It uses an existing SCF input file (default: espresso.scf.in) as a template,
creates modified input files in a chosen folder, runs pw.x (mpirun + tee style),
parses the final total energy from outputs, writes CSV tables, makes PNG plots,
and suggests a "sufficient" cutoff/k-mesh based on an energy threshold.

Works with spin, noncollinear, SOC etc. (does not modify those flags).

Typical usage (interactive):
      python RunQE_convergence_v3.py

Typical usage (non-interactive):
      python RunQE_convergence_v3.py \
      --base espresso.scf.in \
      --tests-dir conv_tests \
          --np 8 --omp 1 \
      --mode both \
      --ecut 40:90:10 \
      --k 6,8,10,12,14,16 \
      --thr-mev-atom 1.0

Outputs (inside tests-dir):
  - ecut/results_ecut.csv, ecut/ecut_convergence.png
  - kpoints/results_kpoints.csv, kpoints/k_convergence.png

Notes:
  * Energies are read from pw.x output: lines like "!    total energy = ... Ry".
  * Energies are compared in meV/atom.
  * "Suggested" parameter = smallest value within threshold vs the best (largest) value.

"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

RY_TO_EV = 13.605693009  # CODATA-ish; fine for convergence work


# ----------------------------
# Small QE input parsing utils
# ----------------------------

_QE_STRING_RE = re.compile(r"^\s*(?:'([^']*)'|\"([^\"]*)\"|([^\s,]+))\s*$")


def _strip_inline_comment(line: str) -> str:
    for c in ("!", "#"):
        if c in line:
            line = line.split(c, 1)[0]
    return line


def read_qe_param(text: str, key: str) -> Optional[str]:
    """Extract a namelist parameter like key = 'value' from QE input text."""
    pat = re.compile(rf"\b{re.escape(key)}\b\s*=\s*([^,\n\r]+)", re.IGNORECASE)
    for raw in text.splitlines():
        line = _strip_inline_comment(raw)
        m = pat.search(line)
        if not m:
            continue
        val = m.group(1).strip().rstrip(",")
        m2 = _QE_STRING_RE.match(val)
        if not m2:
            return val
        return m2.group(1) or m2.group(2) or m2.group(3)
    return None


def replace_qe_param(text: str, key: str, new_value: str) -> str:
    """Replace the first occurrence of key=... with key=new_value.

    new_value should already include quotes if needed (e.g. "'./tmp'" or "60.0").
    """

    def repl(m: re.Match) -> str:
        return f"{m.group(1)}{new_value}"

    # Replace only the first match (typically in &SYSTEM or &CONTROL)
    out, n = re.subn(
        rf"(?i)(\b{re.escape(key)}\b\s*=\s*)(?:'[^']*'|\"[^\"]*\"|[^,\s]+)",
        repl,
        text,
        count=1,
    )

    if n == 0:
        # If parameter doesn't exist, try inserting into the first matching namelist.
        # For most keys in this script, that namelist is &SYSTEM or &CONTROL.
        # We'll insert after the namelist header line.
        nl = "SYSTEM" if key.lower().startswith("ecut") or key.lower() in {"nat", "ntyp"} else "CONTROL"
        lines = text.splitlines(True)
        inserted = False
        for i, line in enumerate(lines):
            if re.match(rf"^\s*&{nl}\b", line, re.IGNORECASE):
                # Insert next line
                indent = "  "
                lines.insert(i + 1, f"{indent}{key} = {new_value},\n")
                inserted = True
                break
        if inserted:
            return "".join(lines)
        # fallback: append at top
        return f"{key} = {new_value},\n" + text

    return out


def remove_qe_param(text: str, key: str) -> str:
    """Remove a QE namelist parameter assignment line (best-effort).

    Example removed line:
        ecutrho = 320.0,

    We only remove lines that look like "key = ..." (case-insensitive).
    """
    pat = re.compile(rf"^\s*{re.escape(key)}\s*=.*$", re.IGNORECASE | re.MULTILINE)
    out = re.sub(pat, "", text)
    # Avoid leaving huge blank blocks
    out = re.sub(r"\n\n\n+", "\n\n", out)
    return out


def replace_outdir(text: str, outdir_path: str) -> str:
    # QE expects quotes for strings
    return replace_qe_param(text, "outdir", f"'{outdir_path}'")


def replace_wfcdir(text: str, wfcdir_path: str) -> str:
    """Set wfcdir so wavefunction files also go into the scratch area.

    This is important when you want to delete temporary data after each run.
    If wfcdir is not present in the base input, it will be inserted into &CONTROL.
    """
    return replace_qe_param(text, "wfcdir", f"'{wfcdir_path}'")


def replace_prefix(text: str, prefix: str) -> str:
    return replace_qe_param(text, "prefix", f"'{prefix}'")


def replace_ecut(text: str, ecutwfc: float, ecutrho: Optional[float]) -> str:
    out = replace_qe_param(text, "ecutwfc", f"{ecutwfc:.6f}")
    if ecutrho is not None:
        out = replace_qe_param(out, "ecutrho", f"{ecutrho:.6f}")
    else:
        out = remove_qe_param(out, "ecutrho")
    return out


def parse_kpoints_automatic(text: str) -> Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
    """Return ((nx,ny,nz),(sx,sy,sz)) if K_POINTS automatic is present."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^\s*K_POINTS\b", line, re.IGNORECASE):
            # Next non-empty line should have 6 ints for automatic
            # It might be "K_POINTS {automatic}" or "K_POINTS automatic"
            for j in range(i + 1, min(i + 6, len(lines))):
                s = _strip_inline_comment(lines[j]).strip()
                if not s:
                    continue
                parts = s.split()
                if len(parts) >= 6 and all(re.fullmatch(r"-?\d+", p) for p in parts[:6]):
                    nx, ny, nz, sx, sy, sz = map(int, parts[:6])
                    return (nx, ny, nz), (sx, sy, sz)
            return None
    return None


def replace_kpoints_with_automatic(text: str, grid: Tuple[int, int, int], shift: Tuple[int, int, int]) -> str:
    """Replace only the K_POINTS *block* with 'K_POINTS automatic' + one grid line.

    This keeps all other cards that may appear after K_POINTS (e.g. ATOMIC_SPECIES,
    ATOMIC_POSITIONS, CELL_PARAMETERS, or even extra namelists that pw.x will ignore).

    It supports typical QE forms:

      - K_POINTS automatic / {automatic}
          <nx ny nz sx sy sz>

      - K_POINTS gamma / {gamma}
          (no following lines)

      - K_POINTS crystal / tpiba / (anything else)
          <nk>
          <k1 k2 k3 w1>
          ...
    """
    lines = text.splitlines(True)

    # Locate K_POINTS card
    idx: Optional[int] = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*K_POINTS\b", line, re.IGNORECASE):
            idx = i
            break

    k_line = _strip_inline_comment(lines[idx]).strip().lower() if idx is not None else ""

    if idx is None:
        # Append at end
        return (
            text.rstrip()
            + "\n\n"
            + "K_POINTS automatic\n"
            + f" {grid[0]} {grid[1]} {grid[2]} {shift[0]} {shift[1]} {shift[2]}\n"
        )

    # Determine how many lines belong to the old K_POINTS block
    def _next_nonempty(start_i: int) -> int:
        j = start_i
        while j < len(lines):
            s = _strip_inline_comment(lines[j]).strip()
            if s:
                return j
            j += 1
        return j

    # gamma => no lines follow
    if "gamma" in k_line:
        end = idx + 1
    else:
        j = _next_nonempty(idx + 1)
        if j >= len(lines):
            end = j
        else:
            s = _strip_inline_comment(lines[j]).strip()
            parts = s.split()

            # automatic typically has 6 integers in the next line
            if ("automatic" in k_line) and len(parts) >= 6 and all(re.fullmatch(r"-?\d+", p) for p in parts[:6]):
                end = j + 1
            else:
                # explicit list form: first line is nk, followed by nk lines
                if len(parts) >= 1 and re.fullmatch(r"-?\d+", parts[0]):
                    nk = int(parts[0])
                    end = min(len(lines), j + 1 + max(nk, 0))
                else:
                    # Unknown; conservatively remove just the next non-empty line
                    end = j + 1

    new_lines: List[str] = []
    new_lines.extend(lines[:idx])
    new_lines.append("K_POINTS automatic\n")
    new_lines.append(f" {grid[0]} {grid[1]} {grid[2]} {shift[0]} {shift[1]} {shift[2]}\n")
    new_lines.extend(lines[end:])
    return "".join(new_lines)

def parse_nat(text: str) -> int:
    nat = read_qe_param(text, "nat")
    try:
        return int(float(nat)) if nat is not None else 1
    except Exception:
        return 1


def parse_ecut(text: str) -> Tuple[Optional[float], Optional[float]]:
    ew = read_qe_param(text, "ecutwfc")
    er = read_qe_param(text, "ecutrho")

    def f(x: Optional[str]) -> Optional[float]:
        if x is None:
            return None
        try:
            return float(x)
        except Exception:
            return None

    return f(ew), f(er)


# ----------------------------
# Pseudopotential type helpers
# ----------------------------


def parse_atomic_species_pseudos(text: str) -> List[str]:
    """Return pseudopotential filenames from the ATOMIC_SPECIES card.

    Lines look like:
        Si  28.0855  Si.pbe-n-kjpaw_psl.1.0.0.UPF

    We return the 3rd token (or last token if more than 3 tokens).
    """
    lines = text.splitlines()
    idx = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*ATOMIC_SPECIES\b", line, re.IGNORECASE):
            idx = i
            break
    if idx is None:
        return []

    pseudos: List[str] = []
    for j in range(idx + 1, len(lines)):
        s = _strip_inline_comment(lines[j]).strip()
        if not s:
            continue

        # Stop when the next card begins
        if re.match(
            r"^\s*(ATOMIC_POSITIONS|K_POINTS|CELL_PARAMETERS|CONSTRAINTS|OCCUPATIONS|ATOMIC_FORCES)\b",
            s,
            re.IGNORECASE,
        ):
            break

        parts = s.split()
        if len(parts) >= 3:
            pseudos.append(parts[-1])

    return pseudos


def detect_upf_kind(upf_path: Path) -> Optional[str]:
    """Detect UPF kind: 'paw', 'uspp', or None (unknown).

    We look for common markers in the UPF header (v1/v2):
      - is_paw="T" / is_ultrasoft="T"
      - keywords 'PAW', 'ultrasoft'
    """
    try:
        # Read only the header portion
        head = upf_path.read_text(encoding="utf-8", errors="replace")[:20000]
    except Exception:
        return None

    # UPF v2 style
    m_paw = re.search(r"is_paw\s*=\s*\"?([TF])\"?", head, re.IGNORECASE)
    if m_paw and m_paw.group(1).upper() == "T":
        return "paw"

    m_us = re.search(r"is_ultrasoft\s*=\s*\"?([TF])\"?", head, re.IGNORECASE)
    if m_us and m_us.group(1).upper() == "T":
        return "uspp"

    # Fallback keyword scan
    if re.search(r"\bPAW\b", head, re.IGNORECASE):
        return "paw"
    if re.search(r"ultrasoft", head, re.IGNORECASE):
        return "uspp"

    return None


def infer_ecutrho_ratio(
    *,
    base_text: str,
    workdir: Path,
    prefer: str = "auto",
    fallback_ratio: float = 4.0,
) -> Tuple[float, str]:
    """Infer ecutrho/ecutwfc ratio.

    Rules requested by user:
      - Ultrasoft -> 8x
      - PAW      -> 4x

    We try (in order):
      1) explicit prefer (paw/uspp/nc/custom)
      2) detect from UPF files listed in ATOMIC_SPECIES and pseudo_dir
      3) fallback to ratio from base input (ecutrho/ecutwfc) if present
      4) fallback_ratio
    """
    prefer = (prefer or "auto").strip().lower()

    # Explicit choice
    if prefer in {"paw", "pa"}:
        return 4.0, "pseudo-type=PAW (forced)"
    if prefer in {"uspp", "ultrasoft", "ultra"}:
        return 8.0, "pseudo-type=Ultrasoft (forced)"
    if prefer in {"nc", "norm", "normconserving"}:
        return 4.0, "pseudo-type=Norm-conserving (forced; using 4x)"

    # Try to detect from UPF headers
    pseudo_dir_raw = read_qe_param(base_text, "pseudo_dir")
    pseudo_dir = (workdir / pseudo_dir_raw).expanduser().resolve() if pseudo_dir_raw else workdir
    pseudos = parse_atomic_species_pseudos(base_text)

    kinds: List[str] = []
    for pp in pseudos:
        pp_path = Path(pp)
        if not pp_path.is_absolute():
            pp_path = pseudo_dir / pp
        kind = detect_upf_kind(pp_path)
        if kind:
            kinds.append(kind)

    if kinds:
        # Mixed kinds: choose safer (larger) ratio
        if "uspp" in kinds and "paw" in kinds:
            return 8.0, "mixed PAW+Ultrasoft detected -> using 8x (safe)"
        if "uspp" in kinds:
            return 8.0, "ultrasoft UPF detected -> using 8x"
        if "paw" in kinds:
            return 4.0, "PAW UPF detected -> using 4x"

    # Fallback to base ratio if present
    base_ecutwfc, base_ecutrho = parse_ecut(base_text)
    if base_ecutwfc and base_ecutrho and base_ecutwfc > 0:
        ratio = base_ecutrho / base_ecutwfc
        return float(ratio), f"fallback: base ratio ecutrho/ecutwfc = {ratio:.3g}"

    return float(fallback_ratio), f"fallback: default ratio = {fallback_ratio:g}"


# ----------------------------
# Running pw.x (tee style)
# ----------------------------


def run_and_tee(cmd: List[str], *, cwd: Path, out_path: Path, env: Optional[Dict[str, str]] = None) -> int:
    """Run command, stream output to terminal and write to out_path (like tee)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8", errors="replace") as f:
        f.write(f"# CMD: {shlex.join(cmd)}\n")
        f.flush()

        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            env=env,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                f.write(line)
                f.flush()
        except KeyboardInterrupt:
            sys.stdout.write("\n[Interrupted] sending SIGINT...\n")
            sys.stdout.flush()
            proc.send_signal(signal.SIGINT)
        return proc.wait()


def cleanup_tmp_dir(path: Path) -> None:
    """Remove a temporary directory (best-effort).

    We intentionally delete only the scratch directory created by this script
    (usually <case_dir>/tmp), keeping input/output files for later inspection.
    """
    try:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
    except Exception:
        # best-effort; never crash convergence scan because cleanup failed
        pass


# ----------------------------
# Output parsing
# ----------------------------


def parse_total_energy_ry(pw_out: Path) -> Optional[float]:
    """Parse the last total energy in Ry from pw.x output."""
    try:
        text = pw_out.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    # Typical line: !    total energy              =   -114.12345678 Ry
    matches = re.findall(r"!\s*total\s+energy\s*=\s*([-+0-9.Ee]+)\s*Ry", text)
    if matches:
        try:
            return float(matches[-1])
        except Exception:
            pass

    # fallback: some builds print "total energy =" without '!'
    matches = re.findall(r"\btotal\s+energy\s*=\s*([-+0-9.Ee]+)\s*Ry", text)
    if matches:
        try:
            return float(matches[-1])
        except Exception:
            pass

    return None


def output_job_done(pw_out: Path) -> bool:
    try:
        text = pw_out.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return False
    return "JOB DONE" in text


# ----------------------------
# Convergence logic
# ----------------------------


@dataclass
class ResultRow:
    label: str
    param: str
    value: float
    energy_ry: float
    energy_ev: float
    energy_ev_atom: float
    delta_mev_atom_vs_best: float
    delta_mev_atom_vs_prev: float
    ok: bool
    out_file: str


def recommend_smallest_within_threshold(rows: List[ResultRow], thr_mev_atom: float) -> Optional[ResultRow]:
    """Return smallest parameter (sorted by value) with |delta_vs_best| <= thr."""
    rows_ok = [r for r in rows if r.ok]
    if not rows_ok:
        return None
    rows_sorted = sorted(rows_ok, key=lambda r: r.value)
    for r in rows_sorted:
        if abs(r.delta_mev_atom_vs_best) <= thr_mev_atom:
            return r
    return rows_sorted[-1]


def write_csv(rows: List[ResultRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "label",
                "param",
                "value",
                "energy_Ry",
                "energy_eV",
                "energy_eV_per_atom",
                "delta_meV_atom_vs_best",
                "delta_meV_atom_vs_prev",
                "ok",
                "out_file",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.label,
                    r.param,
                    f"{r.value:.8g}",
                    f"{r.energy_ry:.12f}",
                    f"{r.energy_ev:.12f}",
                    f"{r.energy_ev_atom:.12f}",
                    f"{r.delta_mev_atom_vs_best:.6f}",
                    f"{r.delta_mev_atom_vs_prev:.6f}",
                    "YES" if r.ok else "NO",
                    r.out_file,
                ]
            )


def print_table(rows: List[ResultRow], title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)
    hdr = f"{'value':>10}  {'E (Ry)':>16}  {'E (eV/atom)':>14}  {'Δbest (meV/atom)':>16}  {'Δprev (meV/atom)':>16}  ok"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: x.value):
        ok = "Y" if r.ok else "N"
        print(
            f"{r.value:10.4f}  {r.energy_ry:16.10f}  {r.energy_ev_atom:14.8f}  {r.delta_mev_atom_vs_best:16.6f}  {r.delta_mev_atom_vs_prev:16.6f}  {ok}"
        )
    print("=" * 90 + "\n")


def plot_convergence_png(
    rows: List[ResultRow],
    png_path: Path,
    x_label: str,
    title: str,
    *,
    note: Optional[str] = None,
) -> None:
    """Save a simple matplotlib plot: energy per atom vs parameter value."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[warn] matplotlib not available ({e}); skipping plot {png_path.name}")
        return

    rows_ok = sorted([r for r in rows if r.ok], key=lambda r: r.value)
    if not rows_ok:
        print(f"[warn] No successful rows to plot for {png_path.name}")
        return

    x = [r.value for r in rows_ok]
    y = [r.energy_ev_atom for r in rows_ok]

    fig = plt.figure(figsize=(7, 4))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(x, y, marker="o")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Total energy (eV/atom)")
    if note:
        ax.set_title(f"{title}\n{note}")
    else:
        ax.set_title(title)
    ax.grid(True, linestyle=":", linewidth=0.6)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


# ----------------------------
# Test runners
# ----------------------------


def ensure_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        raise SystemExit(f"Cannot read input file: {path} ({e})")


def parse_list_or_range(spec: str) -> List[float]:
    """Parse "40:90:10" or "40,50,60" or "40 50 60" into floats."""
    spec = spec.strip()
    if not spec:
        return []
    if ":" in spec:
        parts = [p.strip() for p in spec.split(":")]
        if len(parts) not in {2, 3}:
            raise ValueError("Range must be start:stop[:step]")
        start = float(parts[0])
        stop = float(parts[1])
        step = float(parts[2]) if len(parts) == 3 else 1.0
        if step <= 0:
            raise ValueError("Step must be >0")
        out: List[float] = []
        x = start
        # include stop if within floating tolerance
        while x <= stop + 1e-12:
            out.append(round(x, 10))
            x += step
        return out

    # list mode
    items = re.split(r"[\s,]+", spec)
    return [float(i) for i in items if i]


def parse_k_list(spec: str) -> List[Tuple[int, int, int]]:
    """Parse k list:

    - "6,8,10,12"  -> cubic grids (6,6,6)...
    - "6x6x4, 8x8x6" -> explicit triple grids
    - "6 6 4; 8 8 6" -> explicit triples using separators

    Returns list of (nx,ny,nz).
    """
    s = spec.strip().lower().replace(";", ",")
    if not s:
        return []

    # If contains 'x', parse triples
    if "x" in s:
        grids: List[Tuple[int, int, int]] = []
        for token in [t.strip() for t in s.split(",") if t.strip()]:
            parts = token.split("x")
            if len(parts) != 3:
                continue
            grids.append(tuple(int(p) for p in parts))
        return grids

    # Otherwise treat as cubic list if only single numbers
    tokens = [t for t in re.split(r"[\s,]+", s) if t]
    if not tokens:
        return []

    # If tokens count is multiple of 3, interpret as explicit triples
    if len(tokens) % 3 == 0 and len(tokens) >= 3:
        # But ambiguous with cubic list (e.g. 6 8 10). We'll decide:
        # if user provided 3 numbers only, likely cubic list; if >3 and multiple-of-3, triples.
        if len(tokens) > 3:
            triples: List[Tuple[int, int, int]] = []
            for i in range(0, len(tokens), 3):
                triples.append((int(tokens[i]), int(tokens[i + 1]), int(tokens[i + 2])))
            return triples

    # Cubic list
    return [(int(t), int(t), int(t)) for t in tokens]


def build_pw_cmd(pw: str, mpirun: str, np: int, infile: str) -> List[str]:
    cmd = shlex.split(mpirun) + ["-np", str(np)]
    extra = os.environ.get("DFT_MPIRUN_EXTRA_ARGS", "").strip()
    if extra:
        cmd += shlex.split(extra)
    return cmd + [pw, "-in", infile]


def run_ecut_convergence(
    *,
    base_text: str,
    base_name: str,
    workdir: Path,
    tests_dir: Path,
    pw: str,
    mpirun: str,
    np: int,
    omp: int,
    ecut_list: List[float],
    ecutrho_mode: str,
    ecutrho_ratio: float,
    thr_mev_atom: float,
    prefix_tag: str,
    dry_run: bool,
    keep_tmp: bool,
) -> Tuple[List[ResultRow], Optional[ResultRow]]:
    nat = parse_nat(base_text)
    base_ecutwfc, base_ecutrho = parse_ecut(base_text)

    ecut_dir = tests_dir / "ecut"
    ecut_dir.mkdir(parents=True, exist_ok=True)

    # Determine ecutrho for each point
    def pick_ecutrho(ecutwfc: float) -> Optional[float]:
        """Decide ecutrho value for a given ecutwfc."""
        if ecutrho_mode == "keep":
            return base_ecutrho
        if ecutrho_mode == "scale":
            return ecutrho_ratio * ecutwfc
        if ecutrho_mode == "none":
            return None
        # fallback
        return base_ecutrho

    results: List[Tuple[float, Optional[float], Path]] = []  # (ecutwfc, E_Ry, out)

    for ew in ecut_list:
        er = pick_ecutrho(ew)
        case = f"ecutwfc_{ew:g}"
        case_dir = ecut_dir / case
        case_dir.mkdir(parents=True, exist_ok=True)

        # Use a dedicated scratch dir inside the case dir
        scratch_dir = case_dir / "tmp"
        scratch = str(scratch_dir.resolve())

        # Create input
        text = base_text
        text = replace_ecut(text, ew, er)
        text = replace_outdir(text, scratch)
        # Ensure wavefunctions are also written into scratch so we can clean safely
        text = replace_wfcdir(text, scratch)

        # Optionally tag prefix so different tests never collide in scratch
        if prefix_tag:
            base_prefix = read_qe_param(base_text, "prefix") or "espresso"
            text = replace_prefix(text, f"{base_prefix}_{prefix_tag}_{case}")

        in_name = f"{Path(base_name).stem}.{case}.in"
        out_name = f"{Path(base_name).stem}.{case}.out"

        in_path = case_dir / in_name
        out_path = case_dir / out_name

        in_path.write_text(text, encoding="utf-8")

        # Run
        if dry_run:
            print("[dry-run]", shlex.join(build_pw_cmd(pw, mpirun, np, in_path.name)), f"(cwd={case_dir})")
        else:
            # Skip if output exists and energy can be parsed
            if out_path.exists():
                e_old = parse_total_energy_ry(out_path)
                if e_old is not None and output_job_done(out_path):
                    print(f"[skip] {case}: output exists and looks complete -> using cached energy")
                    results.append((ew, e_old, out_path))
                    if not keep_tmp:
                        cleanup_tmp_dir(scratch_dir)
                    continue

            cmd = build_pw_cmd(pw, mpirun, np, in_path.name)
            env = os.environ.copy()
            if omp and omp > 0:
                env["OMP_NUM_THREADS"] = str(int(omp))
            rc = run_and_tee(cmd, cwd=case_dir, out_path=out_path, env=env)
            if rc != 0:
                print(f"[warn] pw.x returned {rc} for {case}")
            e = parse_total_energy_ry(out_path)
            if e is None:
                print(f"[warn] Could not parse total energy from {out_path}")
            results.append((ew, e, out_path))

            # Clean scratch only if the run looks complete.
            if not keep_tmp and output_job_done(out_path):
                cleanup_tmp_dir(scratch_dir)

    # Post-process
    ok_points = [(ew, e, outp) for (ew, e, outp) in results if e is not None]
    if not ok_points:
        return [], None

    # Best = max ecut in list
    best_ew = max(ecut_list)
    best_e = None
    for ew, e, _ in ok_points:
        if abs(ew - best_ew) < 1e-9:
            best_e = e
            break
    if best_e is None:
        # fallback: choose energy from largest ew available
        ew, e, _ = max(ok_points, key=lambda x: x[0])
        best_ew, best_e = ew, e

    # Sort for delta-prev
    ok_sorted = sorted(ok_points, key=lambda x: x[0])

    rows: List[ResultRow] = []
    prev_e = None
    for ew, e, outp in ok_sorted:
        ev = e * RY_TO_EV
        ev_atom = ev / nat
        delta_best_mev_atom = ((e - best_e) * RY_TO_EV / nat) * 1000.0
        if prev_e is None:
            delta_prev_mev_atom = float("nan")
        else:
            delta_prev_mev_atom = ((e - prev_e) * RY_TO_EV / nat) * 1000.0
        prev_e = e

        rows.append(
            ResultRow(
                label=f"ecut={ew:g}",
                param="ecutwfc",
                value=ew,
                energy_ry=e,
                energy_ev=ev,
                energy_ev_atom=ev_atom,
                delta_mev_atom_vs_best=delta_best_mev_atom,
                delta_mev_atom_vs_prev=delta_prev_mev_atom,
                ok=True,
                out_file=str(outp.relative_to(tests_dir)),
            )
        )

    # Recommendation
    rec = recommend_smallest_within_threshold(rows, thr_mev_atom)

    # Save CSV + plot
    write_csv(rows, ecut_dir / "results_ecut.csv")

    best_row = max(rows, key=lambda r: r.value)
    note = f"Best (ref) ecutwfc: {best_row.value:g} Ry"
    if ecutrho_mode == "scale":
        note += f" | ecutrho={ecutrho_ratio:g}*ecutwfc"
    elif ecutrho_mode == "keep" and base_ecutrho is not None:
        note += f" | ecutrho kept={base_ecutrho:g} Ry"
    elif ecutrho_mode == "none":
        note += " | ecutrho removed"
    if rec is not None:
        note += f" | Suggested: {rec.value:g} Ry"
    plot_convergence_png(
        rows,
        ecut_dir / "ecut_convergence.png",
        x_label="ecutwfc (Ry)",
        title="ecutwfc convergence",
        note=note,
    )

    return rows, rec


def run_k_convergence(
    *,
    base_text: str,
    base_name: str,
    workdir: Path,
    tests_dir: Path,
    pw: str,
    mpirun: str,
    np: int,
    omp: int,
    k_list: List[Tuple[int, int, int]],
    shift: Tuple[int, int, int],
    thr_mev_atom: float,
    prefix_tag: str,
    dry_run: bool,
    keep_tmp: bool,
) -> Tuple[List[ResultRow], Optional[ResultRow]]:
    nat = parse_nat(base_text)

    k_dir = tests_dir / "kpoints"
    k_dir.mkdir(parents=True, exist_ok=True)

    results: List[Tuple[float, Optional[float], Path]] = []  # (k_metric, E_Ry, out)

    # Use a scalar metric for sorting: number of kpoints ~ nx*ny*nz
    def k_metric(g: Tuple[int, int, int]) -> int:
        return g[0] * g[1] * g[2]

    for grid in k_list:
        case = f"k_{grid[0]}x{grid[1]}x{grid[2]}"
        case_dir = k_dir / case
        case_dir.mkdir(parents=True, exist_ok=True)

        scratch_dir = case_dir / "tmp"
        scratch = str(scratch_dir.resolve())

        text = base_text
        text = replace_kpoints_with_automatic(text, grid=grid, shift=shift)
        text = replace_outdir(text, scratch)
        text = replace_wfcdir(text, scratch)

        if prefix_tag:
            base_prefix = read_qe_param(base_text, "prefix") or "espresso"
            text = replace_prefix(text, f"{base_prefix}_{prefix_tag}_{case}")

        in_name = f"{Path(base_name).stem}.{case}.in"
        out_name = f"{Path(base_name).stem}.{case}.out"

        in_path = case_dir / in_name
        out_path = case_dir / out_name

        in_path.write_text(text, encoding="utf-8")

        if dry_run:
            print("[dry-run]", shlex.join(build_pw_cmd(pw, mpirun, np, in_path.name)), f"(cwd={case_dir})")
        else:
            if out_path.exists():
                e_old = parse_total_energy_ry(out_path)
                if e_old is not None and output_job_done(out_path):
                    print(f"[skip] {case}: output exists and looks complete -> using cached energy")
                    results.append((float(k_metric(grid)), e_old, out_path))
                    if not keep_tmp:
                        cleanup_tmp_dir(scratch_dir)
                    continue

            cmd = build_pw_cmd(pw, mpirun, np, in_path.name)
            env = os.environ.copy()
            if omp and omp > 0:
                env["OMP_NUM_THREADS"] = str(int(omp))
            rc = run_and_tee(cmd, cwd=case_dir, out_path=out_path, env=env)
            if rc != 0:
                print(f"[warn] pw.x returned {rc} for {case}")
            e = parse_total_energy_ry(out_path)
            if e is None:
                print(f"[warn] Could not parse total energy from {out_path}")
            results.append((float(k_metric(grid)), e, out_path))

            if not keep_tmp and output_job_done(out_path):
                cleanup_tmp_dir(scratch_dir)

    ok_points = [(km, e, outp) for (km, e, outp) in results if e is not None]
    if not ok_points:
        return [], None

    # Best = densest grid (max k_metric)
    best_km, best_e, _ = max(ok_points, key=lambda x: x[0])

    ok_sorted = sorted(ok_points, key=lambda x: x[0])

    # Map k_metric back to grid for labeling
    km_to_grid: Dict[int, Tuple[int, int, int]] = {k_metric(g): g for g in k_list}

    rows: List[ResultRow] = []
    prev_e = None
    for km_f, e, outp in ok_sorted:
        km = int(km_f)
        grid = km_to_grid.get(km, (0, 0, 0))
        ev = e * RY_TO_EV
        ev_atom = ev / nat
        delta_best_mev_atom = ((e - best_e) * RY_TO_EV / nat) * 1000.0
        if prev_e is None:
            delta_prev_mev_atom = float("nan")
        else:
            delta_prev_mev_atom = ((e - prev_e) * RY_TO_EV / nat) * 1000.0
        prev_e = e

        rows.append(
            ResultRow(
                label=f"{grid[0]}x{grid[1]}x{grid[2]}",
                param="nk",
                value=float(km),
                energy_ry=e,
                energy_ev=ev,
                energy_ev_atom=ev_atom,
                delta_mev_atom_vs_best=delta_best_mev_atom,
                delta_mev_atom_vs_prev=delta_prev_mev_atom,
                ok=True,
                out_file=str(outp.relative_to(tests_dir)),
            )
        )

    # Recommend smallest within threshold (sorted by km)
    rec = recommend_smallest_within_threshold(rows, thr_mev_atom)

    write_csv(rows, k_dir / "results_kpoints.csv")

    best_row = max(rows, key=lambda r: r.value)
    note = f"Best (ref) k-grid: {best_row.label} (nk={int(best_row.value)})"
    if rec is not None:
        note += f"  |  Suggested: {rec.label}"

    plot_convergence_png(
        rows,
        k_dir / "k_convergence.png",
        x_label="nk = nx*ny*nz",
        title="k-point convergence",
        note=note,
    )

    return rows, rec


# ----------------------------
# Interactive prompts
# ----------------------------


def ask(prompt: str, default: Optional[str] = None) -> str:
    if default is not None:
        prompt = f"{prompt} [{default}]: "
    else:
        prompt = f"{prompt}: "
    ans = input(prompt).strip()
    return ans if ans else (default or "")


def _env_int(keys: Sequence[str]) -> Optional[int]:
    """Return first positive int found in env among keys."""
    for k in keys:
        v = os.environ.get(k)
        if v is None:
            continue
        try:
            iv = int(str(v).strip())
        except Exception:
            continue
        if iv > 0:
            return iv
    return None


def ask_int(prompt: str, default: int, *, min_value: int = 1) -> int:
    """Prompt for an integer value."""
    while True:
        s = ask(prompt, str(default)).strip()
        try:
            v = int(s)
        except Exception:
            print("Please enter an integer.")
            continue
        if v < min_value:
            print(f"Please enter an integer >= {min_value}.")
            continue
        return v


def default_mpi_ranks() -> int:
    return _env_int(["DFT_NPROCS", "NPROCS", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PBS_NP", "NSLOTS"]) or 8


def default_omp_threads() -> int:
    return _env_int(["OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK", "PBS_NUM_PPN", "NSLOTS"]) or 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Convergence tester for QE pw.x (ecut + k-grid)")
    ap.add_argument("--workdir", default=".", help="Folder containing espresso.scf.in (default: .)")
    ap.add_argument("--base", default="espresso.scf.in", help="Base SCF input filename (default: espresso.scf.in)")
    ap.add_argument("--tests-dir", default="conv_tests", help="Where to create tests (default: conv_tests)")

    ap.add_argument("--mode", choices=["ecut", "k", "both"], help="What to test")

    ap.add_argument("--ecut", help="ecut list or range '40:90:10' or '40,50,60'")
    ap.add_argument("--k", help="k list '6,8,10,12' or '6x6x4,8x8x6'")
    ap.add_argument("--shift", default=None, help="k-shift '0 0 0' (default: from input if possible, else 0 0 0)")

    ap.add_argument("--thr-mev-atom", type=float, default=1.0, help="Threshold for convergence in meV/atom (default: 1.0)")

    ap.add_argument("--pw", default="pw.x", help="pw.x executable (default: pw.x from PATH)")
    ap.add_argument("--mpirun", default=os.environ.get("DFT_MPIRUN", "mpirun"), help="MPI launcher executable (default: DFT_MPIRUN/mpirun)")
    ap.add_argument(
        "--np",
        type=int,
        default=None,
        help="MPI ranks (e.g. 8). If omitted, the script will prompt in interactive mode (or use env/8).",
    )
    ap.add_argument(
        "--omp",
        type=int,
        default=None,
        help="OMP_NUM_THREADS (e.g. 1,2,4). If omitted, the script will prompt in interactive mode (or use env/1).",
    )

    ap.add_argument(
        "--ecutrho-mode",
        choices=["auto", "keep", "scale", "none"],
        default="auto",
        help=(
            "How to set ecutrho when doing ecutwfc convergence. "
            "auto=scale based on pseudo type or base ratio; keep=do not change; scale=ratio*ecutwfc; none=remove ecutrho. "
            "(default: auto)"
        ),
    )
    ap.add_argument(
        "--ecutrho-ratio",
        type=float,
        default=4.0,
        help="If --ecutrho-mode scale, ecutrho = ratio*ecutwfc (default: 4.0). For ultrasoft typically 8, for PAW typically 4.",
    )
    ap.add_argument(
        "--pseudo-type",
        choices=["auto", "paw", "uspp", "nc"],
        default="auto",
        help="Pseudo type hint for --ecutrho-mode auto (auto tries to detect from UPF).",
    )

    ap.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Do NOT delete temporary scratch (outdir/wfcdir) after each run (default: delete).",
    )

    ap.add_argument("--prefix-tag", default="conv", help="Append this tag to prefix to avoid scratch collisions (default: conv)")
    ap.add_argument("--dry-run", action="store_true", help="Only generate inputs and print commands")

    args = ap.parse_args(argv)

    workdir = Path(args.workdir).expanduser().resolve()
    base_path = workdir / args.base
    if not base_path.exists():
        print(f"ERROR: base input not found: {base_path}", file=sys.stderr)
        return 2

    tests_dir = (workdir / args.tests_dir).expanduser().resolve()
    tests_dir.mkdir(parents=True, exist_ok=True)

    base_text = ensure_text(base_path)

    base_nat = parse_nat(base_text)
    base_ecutwfc, base_ecutrho = parse_ecut(base_text)
    base_k = parse_kpoints_automatic(base_text)

    # If mode not set, go interactive
    if args.mode is None:
        print("\n=== QE convergence helper ===")
        print(f"Base input: {base_path}")
        print(f"Detected nat = {base_nat}")
        if base_ecutwfc is not None:
            print(f"Detected ecutwfc = {base_ecutwfc} Ry")
        if base_ecutrho is not None:
            print(f"Detected ecutrho = {base_ecutrho} Ry")
        if base_k is not None:
            g, s = base_k
            print(f"Detected K_POINTS automatic = {g[0]} {g[1]} {g[2]}  {s[0]} {s[1]} {s[2]}")
        else:
            print("Detected K_POINTS: not automatic (will be replaced if you run k-convergence)")

        mode = ask("Choose mode: ecut / k / both", "both").lower()
        if mode not in {"ecut", "k", "both"}:
            print("Invalid mode")
            return 2
        args.mode = mode

    # -----------------
    # MPI/OpenMP setup
    # -----------------
    if args.np is None:
        default_np = default_mpi_ranks()
        if sys.stdin.isatty():
            args.np = ask_int("MPI ranks (np)", default_np, min_value=1)
        else:
            args.np = default_np

    if args.omp is None:
        default_omp = default_omp_threads()
        if sys.stdin.isatty():
            args.omp = ask_int("OMP_NUM_THREADS", default_omp, min_value=1)
        else:
            args.omp = default_omp

    # Build ecut list
    ecut_list: List[float] = []
    if args.mode in {"ecut", "both"}:
        if args.ecut is None:
            # interactive default
            if base_ecutwfc is None:
                default_ecut = "40:90:10"
            else:
                start = max(5.0, math.floor(0.7 * base_ecutwfc / 5.0) * 5.0)
                stop = math.ceil(1.3 * base_ecutwfc / 5.0) * 5.0
                default_ecut = f"{start:g}:{stop:g}:5"
            spec = ask("ecutwfc list or range (Ry) e.g. 40:90:10", default_ecut)
        else:
            spec = args.ecut
        try:
            ecut_list = sorted(set(parse_list_or_range(spec)))
        except Exception as e:
            print(f"ERROR parsing --ecut: {e}")
            return 2
        if len(ecut_list) < 2:
            print("ERROR: need at least 2 ecutwfc values")
            return 2

    # Build k list
    k_list: List[Tuple[int, int, int]] = []
    shift = (0, 0, 0)

    if args.mode in {"k", "both"}:
        if args.k is None:
            default_k = "6,8,10,12,14,16"
            spec = ask("k-grid list (cubic) '6,8,10,12' or triples '6x6x4,8x8x6'", default_k)
        else:
            spec = args.k
        try:
            k_list = parse_k_list(spec)
        except Exception as e:
            print(f"ERROR parsing --k: {e}")
            return 2
        if len(k_list) < 2:
            print("ERROR: need at least 2 k-grids")
            return 2

        if args.shift is not None:
            parts = args.shift.split()
            if len(parts) != 3:
                print("ERROR: --shift must be '0 0 0'")
                return 2
            shift = (int(parts[0]), int(parts[1]), int(parts[2]))
        else:
            if base_k is not None:
                _, s = base_k
                shift = s
            else:
                shift = (0, 0, 0)

    # --------------------------------------------------
    # ecutrho handling for ecutwfc convergence (auto mode)
    # --------------------------------------------------
    ecutrho_mode_eff = args.ecutrho_mode
    ecutrho_ratio_eff = args.ecutrho_ratio
    ecutrho_note = ""
    if args.mode in {"ecut", "both"}:
        if args.ecutrho_mode == "auto":
            ratio, reason = infer_ecutrho_ratio(
                base_text=base_text,
                workdir=workdir,
                prefer=args.pseudo_type,
                fallback_ratio=args.ecutrho_ratio,
            )
            ecutrho_mode_eff = "scale"
            ecutrho_ratio_eff = ratio
            ecutrho_note = reason
        else:
            ecutrho_note = "user setting"

    print("\n=== Settings ===")
    print(f"Workdir      : {workdir}")
    print(f"Base input   : {args.base}")
    print(f"Tests dir    : {tests_dir}")
    print(f"pw.x         : {args.pw}")
    print(f"MPI          : {args.mpirun} -np {args.np}")
    print(f"OMP_NUM_THREADS: {args.omp}")
    print(f"nat          : {base_nat}")
    print(f"threshold    : {args.thr_mev_atom} meV/atom")
    if args.mode in {"ecut", "both"}:
        print(f"ecut list    : {', '.join(str(x) for x in ecut_list)}")
        print(f"ecutrho mode : {ecutrho_mode_eff} (ratio={ecutrho_ratio_eff})")
        if ecutrho_note:
            print(f"ecutrho rule : {ecutrho_note}")
        print(f"scratch clean: {'keep' if args.keep_tmp else 'delete'}")
    if args.mode in {"k", "both"}:
        print(f"k grids      : {', '.join(f'{g[0]}x{g[1]}x{g[2]}' for g in k_list)}")
        print(f"k shift      : {shift[0]} {shift[1]} {shift[2]}")
    print("================\n")

    # Run tests
    if args.mode in {"ecut", "both"}:
        rows, rec = run_ecut_convergence(
            base_text=base_text,
            base_name=args.base,
            workdir=workdir,
            tests_dir=tests_dir,
            pw=args.pw,
            mpirun=args.mpirun,
            np=args.np,
            omp=args.omp,
            ecut_list=ecut_list,
            ecutrho_mode=ecutrho_mode_eff,
            ecutrho_ratio=ecutrho_ratio_eff,
            thr_mev_atom=args.thr_mev_atom,
            prefix_tag=args.prefix_tag,
            dry_run=args.dry_run,
            keep_tmp=args.keep_tmp,
        )
        if rows:
            print_table(rows, title="ecutwfc convergence results")
            if rec is not None:
                print(
                    f"Suggested ecutwfc: {rec.value:g} Ry  (|ΔE| <= {args.thr_mev_atom} meV/atom vs best)"
                )
                print(f"See: {tests_dir/'ecut'/'results_ecut.csv'}")
                print(f"Plot: {tests_dir/'ecut'/'ecut_convergence.png'}")

    if args.mode in {"k", "both"}:
        rows, rec = run_k_convergence(
            base_text=base_text,
            base_name=args.base,
            workdir=workdir,
            tests_dir=tests_dir,
            pw=args.pw,
            mpirun=args.mpirun,
            np=args.np,
            omp=args.omp,
            k_list=k_list,
            shift=shift,
            thr_mev_atom=args.thr_mev_atom,
            prefix_tag=args.prefix_tag,
            dry_run=args.dry_run,
            keep_tmp=args.keep_tmp,
        )
        if rows:
            print_table(rows, title="k-point convergence results")
            if rec is not None:
                # rec.value is nk = nx*ny*nz
                print(
                    f"Suggested k-grid: {rec.label}  (|ΔE| <= {args.thr_mev_atom} meV/atom vs best)"
                )
                print(f"See: {tests_dir/'kpoints'/'results_kpoints.csv'}")
                print(f"Plot: {tests_dir/'kpoints'/'k_convergence.png'}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
