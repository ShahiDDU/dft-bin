#!/usr/bin/env python3
"""qe_plot_dos_pdos.py

Publication-quality DOS/PDOS plotting for Quantum ESPRESSO.

Features
- Works for calculations *with* and *without* SOC.
  - Non-SOC collinear spin: can plot spin-up / spin-down (optionally mirror down).
  - SOC/noncollinear: typically only total DOS; PDOS labels may contain j-splitting
    like p_j0.5 / p_j1.5; the script can also create j-collapsed sums (p, d, ...).

- Reads:
  1) Total DOS file from dos.x (fildos), e.g. "espresso.dos" or "ni.dos".
  2) PDOS files from projwfc.x (filpdos), e.g.
       prefix.pdos_atm#13(Se)_wfc#3(p_j0.5)
     or summed files produced by sumpdos.x.

- Detects Fermi energy from pw.x output (scf/nscf) and shifts energies to E-Ef.

- Interactive prompts for:
  - titles
  - x/y ranges
  - background color
  - which series to plot (DOS / PDOS by element/orbital / by atom)

Usage examples
  # Interactive in current folder
  python qe_plot_dos_pdos.py

  # Provide inputs non-interactively
  python qe_plot_dos_pdos.py --workdir . --dos espresso.dos --pwout espresso.log.scf \
      --out fig_dos.pdf --xmin -5 --xmax 5

Notes
- This script aims to be robust across QE versions. If a file format differs,
  you can force which columns are used via --ycols.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Matplotlib only (publication plots)
import matplotlib
import matplotlib.pyplot as plt


# -----------------------------
# Utilities / prompts
# -----------------------------

def _prompt(text: str, default: Optional[str] = None) -> str:
    if default is None:
        return input(text).strip()
    ans = input(f"{text} [{default}]: ").strip()
    return ans if ans else default


def _prompt_float(text: str, default: Optional[float] = None) -> float:
    while True:
        d = None if default is None else str(default)
        s = _prompt(text, d)
        try:
            return float(s)
        except ValueError:
            print("Please enter a number.")


def _prompt_optional_float(text: str, default: Optional[float] = None) -> Optional[float]:
    while True:
        d = "" if default is None else str(default)
        s = _prompt(text + " (leave blank for auto)", d)
        if s.strip() == "":
            return None
        try:
            return float(s)
        except ValueError:
            print("Please enter a number or blank.")


def _prompt_yes_no(text: str, default: bool = False) -> bool:
    d = "y" if default else "n"
    ans = _prompt(text + " (y/n)", d).lower().strip()
    return ans.startswith("y")


def _choose_from_list(title: str, options: Sequence[str], allow_manual_path: bool = True) -> str:
    if not options and not allow_manual_path:
        raise ValueError("No options to choose from")

    print("\n" + title)
    if options:
        for i, opt in enumerate(options, 1):
            print(f"  {i}) {opt}")
        if allow_manual_path:
            print("  m) manual path")
    else:
        print("  (no auto-detected options)")
        print("  m) manual path")

    while True:
        choice = input("Select: ").strip().lower()
        if choice == "m" and allow_manual_path:
            return input("Enter path: ").strip()
        if choice.isdigit() and options:
            idx = int(choice)
            if 1 <= idx <= len(options):
                return options[idx - 1]
        print("Invalid selection.")


# -----------------------------
# Fermi energy detection
# -----------------------------

FERMI_PATTERNS = [
    # Common QE lines
    re.compile(r"the\s+Fermi\s+energy\s+is\s+([-+0-9.EeDd]+)\s*ev", re.IGNORECASE),
    re.compile(r"Fermi\s+energy\s+is\s+([-+0-9.EeDd]+)\s*eV", re.IGNORECASE),
    re.compile(r"Fermi\s+energy\s*[:=]\s*([-+0-9.EeDd]+)\s*eV", re.IGNORECASE),
    # Sometimes printed as Ry
    re.compile(r"the\s+Fermi\s+energy\s+is\s+([-+0-9.EeDd]+)\s*Ry", re.IGNORECASE),
]

HO_PATTERNS = [
    re.compile(r"highest\s+occupied\s+level\s*\(ev\)\s*[:=]\s*([-+0-9.EeDd]+)", re.IGNORECASE),
]


def _to_float(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def detect_fermi_energy(pw_output_path: Path) -> Optional[float]:
    """Return Fermi energy in eV if found, else None."""
    try:
        txt = pw_output_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    # First pass: explicit eV
    for line in txt.splitlines():
        for pat in FERMI_PATTERNS:
            m = pat.search(line)
            if not m:
                continue
            val = _to_float(m.group(1))
            if "ry" in line.lower():
                # Convert Ry -> eV
                val *= 13.605693122994
            return val

    # Fallback: highest occupied level
    for line in txt.splitlines():
        for pat in HO_PATTERNS:
            m = pat.search(line)
            if m:
                return _to_float(m.group(1))

    return None


def guess_pw_output_files(workdir: Path) -> List[Path]:
    patterns = [
        "*scf*.out",
        "*scf*.log",
        "*.log.scf",
        "*.scf.out",
        "scf.out",
        "espresso.log.scf",
        "espresso.scf.out",
        "pw.out",
        "pwscf.out",
        "*.out",
    ]
    seen: set[Path] = set()
    out: List[Path] = []
    for pat in patterns:
        for p in workdir.glob(pat):
            if p.is_file() and p not in seen:
                seen.add(p)
                out.append(p)
    return out


# -----------------------------
# DOS/PDOS file parsing
# -----------------------------


def _read_numeric_table(path: Path) -> np.ndarray:
    """Read a whitespace-separated numeric table, skipping comment lines."""
    rows: List[List[float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("!"):
            continue
        parts = s.split()
        try:
            rows.append([_to_float(x) for x in parts])
        except ValueError:
            # non-numeric line
            continue

    if not rows:
        raise ValueError(f"No numeric data found in {path}")

    arr = np.array(rows, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Unexpected table shape {arr.shape} in {path}")
    return arr


def _is_monotonic_non_decreasing(x: np.ndarray, tol: float = 1e-12) -> bool:
    dx = np.diff(x)
    return bool(np.all(dx >= -tol))


def extract_total_curve(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Best-effort extraction of a single DOS-like curve from a QE table.

    - Uses first column as energy.
    - Uses remaining columns as DOS contributions.
    - If the last column looks like an integrated DOS (monotonic and mostly positive),
      it is excluded from the sum.

    Returns (E, Y).
    """
    e = arr[:, 0]
    ycols = arr[:, 1:]

    # Heuristic: if last column is an integrated DOS, exclude it.
    if ycols.shape[1] >= 2:
        last = ycols[:, -1]
        if np.nanmin(last) >= -1e-10 and _is_monotonic_non_decreasing(last):
            ycols = ycols[:, :-1]

    # QE PDOS files often include a *total* (LDOS) column plus m-resolved components.
    # If the first DOS column matches the sum of the remaining columns (within tolerance),
    # we use the first column to avoid double counting.
    if ycols.shape[1] >= 2:
        first = ycols[:, 0]
        rest_sum = np.sum(ycols[:, 1:], axis=1)
        if np.allclose(first, rest_sum, rtol=1e-3, atol=1e-8):
            y = first
        else:
            y = np.sum(ycols, axis=1)
    else:
        y = ycols[:, 0]
    return e, y


def extract_spin_curves_from_dos(arr: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Try to extract spin-up and spin-down DOS curves from a dos.x file.

    Common formats:
    - 5 columns: E, DOS_up, DOS_dw, IDOS_up, IDOS_dw
    - 4 columns: E, DOS_up, DOS_dw, IDOS_total (or similar)

    Returns (E, up, down) if it looks spin-resolved, else None.
    """
    if arr.shape[1] < 4:
        return None

    e = arr[:, 0]
    up = arr[:, 1]
    down = arr[:, 2]

    # Very rough sanity: if both columns are non-trivial and not identical.
    if np.allclose(up, down, rtol=1e-6, atol=1e-10):
        # could still be non-magnetic. Treat as not spin-resolved.
        return None

    return e, up, down


# -----------------------------
# PDOS discovery and grouping
# -----------------------------

PDOS_RE = re.compile(
    r"^(?P<prefix>.+?)\.pdos_atm#(?P<atm>\d+)\((?P<elem>[^)]+)\)_wfc#(?P<wfc>\d+)\((?P<orb>[^)]+)\)$"
)


def orbital_base(orb: str) -> str:
    """Collapse SOC-resolved orbital labels: p_j0.5 -> p, d_j2.5 -> d."""
    # Remove trailing _jX or _jX.Y
    return re.sub(r"_j[-+0-9.]+$", "", orb)


@dataclass(frozen=True)
class PDOSMeta:
    path: Path
    prefix: str
    atom_index: int
    element: str
    wfc_index: int
    orbital: str

    @property
    def orbital_base(self) -> str:
        return orbital_base(self.orbital)


def find_pdos_files(workdir: Path) -> List[PDOSMeta]:
    metas: List[PDOSMeta] = []
    for p in sorted(workdir.glob("*.pdos_atm#*")):
        if not p.is_file():
            continue
        m = PDOS_RE.match(p.name)
        if not m:
            # Some QE versions include extra extensions; ignore those here.
            continue
        metas.append(
            PDOSMeta(
                path=p,
                prefix=m.group("prefix"),
                atom_index=int(m.group("atm")),
                element=m.group("elem"),
                wfc_index=int(m.group("wfc")),
                orbital=m.group("orb"),
            )
        )
    return metas


# -----------------------------
# Series abstraction
# -----------------------------

@dataclass
class Series:
    label: str
    x: np.ndarray
    y: np.ndarray


def _interp_to(x_ref: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Assume x is sorted.
    return np.interp(x_ref, x, y, left=0.0, right=0.0)


def sum_series(series_list: List[Series], label: str) -> Series:
    if not series_list:
        raise ValueError("No series to sum")
    x_ref = series_list[0].x
    y_sum = np.zeros_like(x_ref)
    for s in series_list:
        if s.x.shape != x_ref.shape or not np.allclose(s.x, x_ref, rtol=0, atol=1e-10):
            y_sum += _interp_to(x_ref, s.x, s.y)
        else:
            y_sum += s.y
    return Series(label=label, x=x_ref, y=y_sum)


# -----------------------------
# Plotting
# -----------------------------

def apply_publication_style() -> None:
    # Conservative style that works for journals.
    matplotlib.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2,
            "ytick.minor.size": 2,
            "savefig.bbox": "tight",
        }
    )


def plot_series(
    series: List[Series],
    title: str,
    xlabel: str,
    ylabel: str,
    xmin: float,
    xmax: float,
    ymin: Optional[float],
    ymax: Optional[float],
    xtick: Optional[float],
    ytick: Optional[float],
    bg: str,
    linewidth: float,
    outpath: Path,
    dpi: int,
    show_legend: bool,
) -> None:
    apply_publication_style()

    fig, ax = plt.subplots(figsize=(5.0, 3.6), dpi=100)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    # Plot
    for i, s in enumerate(series):
        # Let matplotlib choose distinct colors if multiple series
        ax.plot(s.x, s.y, label=s.label, linewidth=linewidth)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_xlim(xmin, xmax)
    if ymin is not None or ymax is not None:
        y0, y1 = ax.get_ylim()
        ax.set_ylim(ymin if ymin is not None else y0, ymax if ymax is not None else y1)

    ax.axvline(0.0, linewidth=0.8, linestyle="--")

    # Tick spacing (optional)
    if xtick is not None and xtick > 0:
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(xtick))
    if ytick is not None and ytick > 0:
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(ytick))

    if show_legend and len(series) > 1:
        ax.legend(frameon=False)

    fig.tight_layout()

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


# -----------------------------
# Main workflow
# -----------------------------

def guess_dos_files(workdir: Path) -> List[Path]:
    pats = ["*.dos", "*.DOS", "*dos.dat", "dos.dat", "*.fildos", "*.dosx"]
    out: List[Path] = []
    seen: set[Path] = set()
    for pat in pats:
        for p in workdir.glob(pat):
            if p.is_file() and p not in seen:
                seen.add(p)
                out.append(p)
    # Also common name "espresso.dos"
    p = workdir / "espresso.dos"
    if p.is_file() and p not in seen:
        out.insert(0, p)
    return out


def build_pdos_groups(metas: List[PDOSMeta]) -> Dict[str, List[PDOSMeta]]:
    """Return mapping: group_label -> list of PDOSMeta."""
    groups: Dict[str, List[PDOSMeta]] = {}

    def add(key: str, meta: PDOSMeta) -> None:
        groups.setdefault(key, []).append(meta)

    for m in metas:
        # Atom + exact orbital (SOC keeps j)
        add(f"Atom#{m.atom_index} {m.element} {m.orbital}", m)
        # Atom + base orbital
        add(f"Atom#{m.atom_index} {m.element} {m.orbital_base}", m)
        # Atom total (sum over all orbitals/wfc for that atom)
        add(f"Atom#{m.atom_index} {m.element} tot", m)
        # Element + exact orbital
        add(f"{m.element} {m.orbital}", m)
        # Element + base orbital
        add(f"{m.element} {m.orbital_base}", m)
        # TOTAL + exact orbital
        add(f"TOTAL {m.orbital}", m)
        # TOTAL + base orbital
        add(f"TOTAL {m.orbital_base}", m)
        # Element total
        add(f"{m.element} tot", m)
        # TOTAL tot
        add("TOTAL tot", m)

    # Make group order stable by sorting file lists
    for k in list(groups.keys()):
        groups[k] = sorted(groups[k], key=lambda x: x.path.name)
    return groups


def load_pdos_group(group: List[PDOSMeta], ef: float) -> Series:
    curves: List[Series] = []
    for meta in group:
        arr = _read_numeric_table(meta.path)
        e, y = extract_total_curve(arr)
        curves.append(Series(label=meta.path.name, x=e - ef, y=y))

    # If multiple files, sum them
    if len(curves) == 1:
        s = curves[0]
        # Use nicer label than filename
        label = _label_from_meta(group[0])
        return Series(label=label, x=s.x, y=s.y)
    else:
        label = _label_from_meta(group[0])
        return sum_series(curves, label=label)


def _label_from_meta(meta: PDOSMeta) -> str:
    # Format: Element#Atom (orb)
    return f"{meta.element}#{meta.atom_index} {meta.orbital}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Plot DOS/PDOS from Quantum ESPRESSO (publication-ready).")
    ap.add_argument("--workdir", default=".", help="Directory containing QE outputs (default: .)")
    ap.add_argument("--dos", default=None, help="Total DOS file (dos.x output, e.g. espresso.dos)")
    ap.add_argument("--pwout", default=None, help="pw.x output file to detect Fermi energy")
    ap.add_argument("--fermi", type=float, default=None, help="Override Fermi energy (eV)")

    ap.add_argument("--out", default=None, help="Output figure path (pdf/png/svg). If not set, asks interactively.")
    ap.add_argument("--dpi", type=int, default=600, help="DPI for raster outputs (default: 600)")

    ap.add_argument("--xmin", type=float, default=None, help="x-min (E-Ef) in eV")
    ap.add_argument("--xmax", type=float, default=None, help="x-max (E-Ef) in eV")
    ap.add_argument("--ymin", type=float, default=None, help="y-min")
    ap.add_argument("--ymax", type=float, default=None, help="y-max")

    ap.add_argument("--xtick", type=float, default=None, help="Major tick interval on x-axis (eV)")
    ap.add_argument("--ytick", type=float, default=None, help="Major tick interval on y-axis")

    ap.add_argument("--title", default=None, help="Main title")
    ap.add_argument("--xlabel", default=None, help="x-axis label")
    ap.add_argument("--ylabel", default=None, help="y-axis label")

    ap.add_argument("--bg", default=None, help="Background color (e.g. white, lightgray)")
    ap.add_argument("--lw", type=float, default=None, help="Line width")

    ap.add_argument("--no-legend", action="store_true", help="Disable legend")

    args = ap.parse_args(argv)

    workdir = Path(args.workdir).expanduser().resolve()
    if not workdir.is_dir():
        print(f"Error: workdir is not a directory: {workdir}", file=sys.stderr)
        return 2

    # --- Choose DOS file
    dos_path: Optional[Path] = Path(args.dos).expanduser() if args.dos else None
    if dos_path is None:
        cand = guess_dos_files(workdir)
        dos_choice = _choose_from_list(
            "Select total DOS file (dos.x output, fildos):",
            [str(p.relative_to(workdir)) for p in cand],
            allow_manual_path=True,
        )
        dos_path = (workdir / dos_choice).resolve() if not Path(dos_choice).is_absolute() else Path(dos_choice).resolve()

    if not dos_path.exists():
        print(f"Error: DOS file not found: {dos_path}", file=sys.stderr)
        return 2

    # --- Fermi energy
    ef: Optional[float] = args.fermi
    if ef is None:
        pwout_path: Optional[Path] = Path(args.pwout).expanduser() if args.pwout else None
        if pwout_path is None:
            pw_cand = guess_pw_output_files(workdir)
            pw_choice = _choose_from_list(
                "Select pw.x output to detect Fermi energy (SCF/NSCF output):",
                [str(p.relative_to(workdir)) for p in pw_cand],
                allow_manual_path=True,
            )
            pwout_path = (workdir / pw_choice).resolve() if not Path(pw_choice).is_absolute() else Path(pw_choice).resolve()

        if pwout_path.exists():
            ef = detect_fermi_energy(pwout_path)

        if ef is None:
            print("Could not auto-detect Fermi energy.")
            ef = _prompt_float("Enter Fermi energy in eV", 0.0)

    print(f"Using Fermi energy Ef = {ef:.6f} eV")

    # --- Read DOS
    dos_arr = _read_numeric_table(dos_path)
    spin = extract_spin_curves_from_dos(dos_arr)

    # Build available series
    available: Dict[str, Series] = {}

    if spin is None:
        e, y = extract_total_curve(dos_arr)
        available["DOS total"] = Series("DOS total", e - ef, y)
    else:
        e, up, down = spin
        mirror = _prompt_yes_no("Spin-polarized DOS detected. Plot spin-down as negative (mirror plot)?", True)
        available["DOS up"] = Series("DOS up", e - ef, up)
        available["DOS down"] = Series("DOS down", e - ef, -down if mirror else down)
        available["DOS total"] = Series("DOS total", e - ef, up + (down if not mirror else down))

    # --- Discover PDOS
    pdos_metas = find_pdos_files(workdir)
    pdos_groups = build_pdos_groups(pdos_metas) if pdos_metas else {}

    # Interactive selection of what to plot
    print("\nAvailable series:")
    keys: List[str] = []

    # Always list DOS first
    for k in ["DOS total", "DOS up", "DOS down"]:
        if k in available:
            keys.append(k)

    # PDOS summary groups (compact)
    compact_keys: List[str] = []
    if pdos_groups:
        # Prefer TOTAL + base orbitals and element totals
        # Build a stable sorted list
        pref = []
        for k in pdos_groups.keys():
            if k.startswith("TOTAL ") and (k.endswith(" tot") or re.match(r"TOTAL\s+[spdf]$", k)):
                pref.append(k)
        for k in sorted(set(pref)):
            compact_keys.append("PDOS " + k)

        # Add element base orbitals
        elems = sorted({m.element for m in pdos_metas})
        for el in elems:
            for orb in ["s", "p", "d", "f", "tot"]:
                kk = f"{el} {orb}"
                if kk in pdos_groups:
                    compact_keys.append("PDOS " + kk)

    # Print menu: compact first
    all_keys = keys + compact_keys

    for i, k in enumerate(all_keys, 1):
        print(f"  {i:2d}) {k}")

    if pdos_groups:
        print("  a) add *atom-resolved* PDOS entries (long list)")
    print("  m) manual add PDOS group by name")
    print("  q) proceed to plotting")

    selected: List[str] = []

    def add_key(k: str) -> None:
        if k not in selected:
            selected.append(k)

    # Default: plot total DOS
    add_key("DOS total")

    while True:
        ans = input("Select series to plot (number / a / m / q). You can repeat: ").strip().lower()
        if ans == "q":
            break
        if ans == "a" and pdos_groups:
            # Add atom-resolved base orbitals (still manageable)
            atom_keys = [
                k
                for k in pdos_groups.keys()
                if k.startswith("Atom#") and re.match(r"Atom#\d+\s+\w+\s+([spdf]|tot)$", k)
            ]
            atom_keys = sorted(atom_keys, key=lambda s: (int(re.search(r"Atom#(\d+)", s).group(1)), s))
            print(f"Adding {len(atom_keys)} atom-resolved PDOS groups (s/p/d/f where available).")
            for ak in atom_keys:
                add_key("PDOS " + ak)
            continue
        if ans == "m":
            if not pdos_groups:
                print("No PDOS files detected in this directory.")
                continue
            print("Enter PDOS group name exactly as one of these examples:")
            print("  TOTAL p")
            print("  Se p_j0.5")
            print("  Atom#13 Se p")
            print("  Bi tot")
            name = input("PDOS group name: ").strip()
            if name in pdos_groups:
                add_key("PDOS " + name)
            else:
                print("Unknown PDOS group name.")
            continue
        if ans.isdigit():
            i = int(ans)
            if 1 <= i <= len(all_keys):
                add_key(all_keys[i - 1])
            else:
                print("Out of range.")
            continue
        print("Unknown option.")

    # Build actual Series objects
    plot_list: List[Series] = []
    for k in selected:
        if k.startswith("PDOS "):
            grp_name = k[len("PDOS ") :]
            metas = pdos_groups.get(grp_name)
            if not metas:
                print(f"[warn] PDOS group missing: {grp_name}")
                continue
            try:
                plot_list.append(_pdos_group_to_series(grp_name, metas, ef))
            except Exception as e:
                print(f"[warn] Failed to load PDOS group {grp_name}: {e}")
                continue
        else:
            s = available.get(k)
            if s is None:
                print(f"[warn] Missing series: {k}")
                continue
            plot_list.append(s)

    if not plot_list:
        print("Nothing to plot.")
        return 0

    # Plot settings (interactive if missing)
    title = args.title if args.title is not None else _prompt("Main Title", "Density of states")
    xlabel = args.xlabel if args.xlabel is not None else _prompt("Horizontal Title", "Energy / eV")
    ylabel = args.ylabel if args.ylabel is not None else _prompt("Vertical Title", "DOS / (states/eV)")

    xmin = args.xmin if args.xmin is not None else _prompt_float("Horizontal Axis Minimum", -5.0)
    xmax = args.xmax if args.xmax is not None else _prompt_float("Horizontal Axis Maximum", 5.0)
    ymin = args.ymin if args.ymin is not None else _prompt_optional_float("Vertical Axis Minimum", None)
    ymax = args.ymax if args.ymax is not None else _prompt_optional_float("Vertical Axis Maximum", None)

    xtick = args.xtick if args.xtick is not None else _prompt_optional_float("Horizontal Axis Tick Mark (major)", None)
    ytick = args.ytick if args.ytick is not None else _prompt_optional_float("Vertical Axis Tick Mark (major)", None)

    bg = args.bg if args.bg is not None else _prompt("Background Color", "white")
    lw = args.lw if args.lw is not None else _prompt_float("Line width", 1.0)

    out = args.out
    if out is None:
        out = _prompt("Output figure filename", "dos_pdos.pdf")
    outpath = (workdir / out).resolve() if not Path(out).is_absolute() else Path(out).resolve()

    show_legend = not args.no_legend

    plot_series(
        series=plot_list,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        xtick=xtick,
        ytick=ytick,
        bg=bg,
        linewidth=lw,
        outpath=outpath,
        dpi=args.dpi,
        show_legend=show_legend,
    )

    print(f"Saved: {outpath}")
    return 0


def _pdos_group_to_series(group_name: str, metas: List[PDOSMeta], ef: float) -> Series:
    # Load each file as a curve, then sum.
    curves: List[Series] = []
    for meta in metas:
        arr = _read_numeric_table(meta.path)
        e, y = extract_total_curve(arr)
        curves.append(Series(label=meta.path.name, x=e - ef, y=y))

    if len(curves) == 1:
        # nicer label
        return Series(label=f"PDOS {group_name}", x=curves[0].x, y=curves[0].y)

    return sum_series(curves, label=f"PDOS {group_name}")


if __name__ == "__main__":
    raise SystemExit(main())

