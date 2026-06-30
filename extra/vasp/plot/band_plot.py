#!/usr/bin/env python3
"""
VASPkit band-structure plotter (SOC / non-SOC) that produces:

  1) A GNUplot data file + .gp script (easy to edit axes/colors later)
  2) A PNG (via Matplotlib; optionally run gnuplot to render the PNG)
  3) An interactive HTML plot (Plotly)

It supports THREE plotting styles:

  --style bandindex   : color each band by its band index (with optional colorbar)
  --style plain       : plot all bands in a single color (NO band-index coloring)
  --style fatband     : "fat band" (marker size ∝ projection weight of a chosen orbital)

Key improvements vs v2 (based on your feedback)
----------------------------------------------
1) AUTO / PROMPT mode selection:
   - --mode AUTO (default) auto-detects SOC vs non-SOC from filenames (and INCAR/OUTCAR if needed).
   - --mode PROMPT shows an interactive prompt (SOC vs non-SOC) if the choice is ambiguous.
   - If you request --mode SOC but only PBAND_*.dat exist (no *_SOC in filename),
     the script will automatically fall back to PBAND_*.dat with a warning (fixes your error).

2) No horizontal grid lines:
   - HTML: y-grid disabled; only the Fermi line (E=0) remains.
   - Gnuplot: 'unset grid'.
   - Matplotlib: grid disabled.

Input files (VASPkit typical outputs)
------------------------------------
- KLABELS        : high-symmetry labels + k-path coordinate
- KLINES.dat     : energy window (optional, used for default y-range)
- PBAND_*.dat    : projected band file (block format with "# Band-Index:")
                  contains k, energy, and projection columns (s/px/py/pz/d.../tot)
- BAND*.dat      : band file (matrix or block). Does NOT contain projections.

Energy convention
-----------------
Most VASPkit band outputs are already E - Ef. This script assumes that by default.
If you need to shift, use --shift (E -> E + shift).

Examples
--------
    Auto-detect SOC vs non-SOC, band-index coloring:
      python vaspkit_band_plotter_v4.py --path . --style bandindex --out band

    Force non-SOC (your folder has PBAND_Bi.dat etc):
      python vaspkit_band_plotter_v4.py --path . --mode NOSOC --style bandindex --out band_nosoc

    Force SOC charge (your folder has PBAND_*_SOC.dat):
      python vaspkit_band_plotter_v4.py --path . --mode SOC --style bandindex --out band_soc

    Plain bands (no band-index coloring) + still shows band number on hover (HTML):
      python vaspkit_band_plotter_v4.py --path . --style plain --out band_plain

    Fatband from p-orbital (px+py+pz) using PBAND file:
      python vaspkit_band_plotter_v4.py --path . --style fatband --fat-col p --out band_fat_p

Author: ChatGPT (customized for VASPkit formats)
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# --- Matplotlib (for PNG + palettes) ---
import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from matplotlib.colors import Normalize, to_hex

# --- Plotly (for HTML) ---
try:
    import plotly.graph_objects as go
except Exception:
    go = None


# ----------------------------
# Data containers
# ----------------------------
@dataclass
class BandData:
    kpath: np.ndarray  # (nkpts,)
    energies: np.ndarray  # (nbands, nkpts)
    nbands: int
    projections: Optional[Dict[str, np.ndarray]] = None  # col -> (nbands, nkpts)


# ----------------------------
# Parsers
# ----------------------------
def parse_klabels(path: Path) -> List[Tuple[str, float]]:
    """Parse KLABELS and return list of (label, position)."""
    labels: List[Tuple[str, float]] = []
    if not path.exists():
        return labels

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("K-Label") or "Coordinate" in s or s.startswith("*"):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            try:
                pos = float(parts[-1])
            except ValueError:
                continue
            lab = " ".join(parts[:-1])
            if lab.upper() == "GAMMA":
                lab = "Γ"
            labels.append((lab, pos))
    return labels


def parse_klines_energy_window(path: Path) -> Optional[Tuple[float, float]]:
    """Try to get (emin, emax) from KLINES.dat."""
    if not path.exists():
        return None
    es: List[float] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            try:
                es.append(float(parts[1]))
            except ValueError:
                pass
    if not es:
        return None
    return (min(es), max(es))


def _parse_block_band_file_with_projections(path: Path) -> BandData:
    """Parse PBAND-style block file with "# Band-Index:" blocks."""
    cols: Optional[List[str]] = None
    nkpts: Optional[int] = None
    bands: Dict[int, List[Tuple[float, float, List[float]]]] = {}
    band_idx: Optional[int] = None

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue

            if s.startswith("#"):
                if s.lower().startswith("#k-path"):
                    cols = s.lstrip("#").split()
                if "NKPTS" in s and "NBANDS" in s:
                    nums = re.findall(r"\d+", s)
                    if len(nums) >= 2:
                        nkpts = int(nums[-2])
                if "Band-Index" in s:
                    nums = re.findall(r"\d+", s)
                    band_idx = int(nums[-1]) if nums else (len(bands) + 1)
                    bands[band_idx] = []
                continue

            parts = s.split()
            if len(parts) < 2:
                continue
            try:
                k = float(parts[0])
                e = float(parts[1])
            except ValueError:
                continue

            proj: List[float] = []
            if len(parts) > 2:
                try:
                    proj = [float(x) for x in parts[2:]]
                except ValueError:
                    proj = []

            if band_idx is None:
                band_idx = 1
                bands[band_idx] = []
            bands[band_idx].append((k, e, proj))

    if not bands:
        raise ValueError(f"No band data parsed from {path}")

    band_indices = sorted(bands.keys())
    if nkpts is None:
        nkpts = len(bands[band_indices[0]])
    nbands = len(band_indices)

    kpath = np.array([t[0] for t in bands[band_indices[0]]], dtype=float)
    energies = np.empty((nbands, nkpts), dtype=float)

    projections: Optional[Dict[str, np.ndarray]] = None
    proj_cols: List[str] = []
    if cols and len(cols) >= 3:
        proj_cols = cols[2:]  # after k and energy
        projections = {c: np.empty((nbands, nkpts), dtype=float) for c in proj_cols}

    for i, bi in enumerate(band_indices):
        rows = bands[bi]
        energies[i, :] = np.array([t[1] for t in rows], dtype=float)

        if projections is not None:
            for j, c in enumerate(proj_cols):
                col_vals = []
                for (_, _, proj) in rows:
                    col_vals.append(proj[j] if len(proj) > j else 0.0)
                projections[c][i, :] = np.array(col_vals, dtype=float)

    # Convenience sums
    if projections is not None:
        if all(k in projections for k in ("px", "py", "pz")) and "p" not in projections:
            projections["p"] = projections["px"] + projections["py"] + projections["pz"]
        d_parts = ["dxy", "dyz", "dz2", "dxz", "dx2-y2"]
        if all(k in projections for k in d_parts) and "d" not in projections:
            projections["d"] = sum(projections[k] for k in d_parts)

    return BandData(kpath=kpath, energies=energies, nbands=nbands, projections=projections)


def _parse_matrix_band_file(path: Path) -> BandData:
    """Parse matrix style band file: k then columns are bands."""
    data = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            try:
                row = [float(x) for x in parts]
            except ValueError:
                continue
            data.append(row)
    if not data:
        raise ValueError(f"No numeric data parsed from {path}")
    arr = np.array(data, dtype=float)
    kpath = arr[:, 0]
    energies = arr[:, 1:].T
    nbands = energies.shape[0]
    return BandData(kpath=kpath, energies=energies, nbands=nbands, projections=None)


def parse_band_file(path: Path) -> BandData:
    """Sniff file: PBAND block vs matrix."""
    txt = path.read_text(encoding="utf-8", errors="ignore")[:6000]
    if "Band-Index" in txt or path.name.startswith("PBAND_"):
        return _parse_block_band_file_with_projections(path)
    return _parse_matrix_band_file(path)


# ----------------------------
# Mode detection
# ----------------------------
def _incar_suggests_soc(folder: Path) -> bool:
    """Try to detect SOC from INCAR/OUTCAR if filenames are ambiguous."""
    for fname in ("INCAR", "INCAR.VASP", "INCAR.vasp", "OUTCAR"):
        p = folder / fname
        if not p.exists():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        # Very common SOC indicators
        if re.search(r"\bLSORBIT\s*=\s*[Tt]", txt):
            return True
        if re.search(r"\bLNONCOLLINEAR\s*=\s*[Tt]", txt):
            return True
    return False


def detect_available_modes(folder: Path) -> Dict[str, List[Path]]:
    """Return dict of available PBAND files by mode."""
    modes: Dict[str, List[Path]] = {
        "SOC": sorted(folder.glob("PBAND_*_SOC.dat")),
        "SOC_SX": sorted(folder.glob("PBAND_*_SOC_SX.dat")),
        "SOC_SY": sorted(folder.glob("PBAND_*_SOC_SY.dat")),
        "SOC_SZ": sorted(folder.glob("PBAND_*_SOC_SZ.dat")),
        "NOSOC": sorted([p for p in folder.glob("PBAND_*.dat") if "_SOC" not in p.name]),
        "BAND": sorted(folder.glob("BAND*.dat")),
    }
    # prune empties
    return {k: v for k, v in modes.items() if v}


def prompt_user_choice(options: List[str], title: str = "Select mode") -> str:
    """Prompt user to choose one option. Assumes stdin is a TTY."""
    print("\n" + title)
    for i, opt in enumerate(options, 1):
        print(f"  {i}) {opt}")
    while True:
        ans = input("Enter choice number: ").strip()
        if ans.isdigit():
            idx = int(ans)
            if 1 <= idx <= len(options):
                return options[idx - 1]
        print("Invalid choice. Try again.")


def find_band_file(folder: Path, mode: str, style: str, prompt_if_ambiguous: bool = True) -> Tuple[Path, str]:
    """Choose the band file and return (path, resolved_mode)."""
    avail = detect_available_modes(folder)

    # Helper: choose a PBAND list for a requested mode
    def _choose_from_mode(req: str) -> Optional[Path]:
        lst = avail.get(req)
        return lst[0] if lst else None

    # Fatband requires PBAND
    needs_pband = (style == "fatband")

    # --- Explicit modes ---
    if mode in {"NOSOC", "SOC", "SOC_SX", "SOC_SY", "SOC_SZ"}:
        # Preferred
        p = _choose_from_mode(mode)
        if p is not None:
            return p, mode

        # Fallbacks (fix your error): requested SOC but only PBAND_*.dat exist
        if mode == "SOC":
            p2 = _choose_from_mode("NOSOC")
            if p2 is not None:
                print(
                    f"[WARN] --mode SOC requested but no 'PBAND_*_SOC.dat' found in {folder}.\n"
                    f"       Using non-SOC naming file instead: {p2.name}\n"
                    "       (Your calculation can still be SOC; VASPkit sometimes writes PBAND_*.dat without _SOC.)"
                )
                return p2, "NOSOC"

        # For non-fatband, allow BAND*.dat fallback
        if not needs_pband and avail.get("BAND"):
            print(f"[WARN] No PBAND file for mode={mode}. Using {avail['BAND'][0].name} instead.")
            return avail["BAND"][0], "BAND"

        raise FileNotFoundError(
            f"No suitable band file found in {folder} for mode={mode}.\n"
            f"Available: {', '.join(sorted(avail.keys())) or 'none'}"
        )

    # --- AUTO / PROMPT ---
    if mode not in {"AUTO", "PROMPT"}:
        raise ValueError(f"Unknown mode: {mode}")

    # Determine best default based on availability
    candidates: List[Tuple[str, Path]] = []

    # If fatband: PBAND only
    if needs_pband:
        if avail.get("SOC"):
            candidates.append(("SOC", avail["SOC"][0]))
        if avail.get("NOSOC"):
            candidates.append(("NOSOC", avail["NOSOC"][0]))
        # If only spin-component PBAND exist, still allow (user may be analysing SX/SY/SZ)
        for comp in ("SOC_SX", "SOC_SY", "SOC_SZ"):
            if avail.get(comp):
                candidates.append((comp, avail[comp][0]))
    else:
        # For plain/bandindex: prefer PBAND (gives consistent behaviour + band blocks), else BAND
        if avail.get("SOC"):
            candidates.append(("SOC", avail["SOC"][0]))
        if avail.get("NOSOC"):
            candidates.append(("NOSOC", avail["NOSOC"][0]))
        if avail.get("BAND"):
            candidates.append(("BAND", avail["BAND"][0]))

    if not candidates:
        raise FileNotFoundError(
            f"No suitable BAND/PBAND files found in {folder}. Expected BAND*.dat or PBAND_*.dat"
        )

    # If only one candidate: use it
    unique_modes = sorted({m for (m, _) in candidates})
    if len(unique_modes) == 1:
        chosen_mode = unique_modes[0]
        chosen_path = next(p for (m, p) in candidates if m == chosen_mode)
        return chosen_path, chosen_mode

    # If both SOC and NOSOC are present, try to decide by INCAR/OUTCAR
    if {"SOC", "NOSOC"}.issubset(set(unique_modes)) and _incar_suggests_soc(folder):
        # choose SOC
        chosen_path = next(p for (m, p) in candidates if m == "SOC")
        return chosen_path, "SOC"

    # PROMPT always prompts; AUTO prompts only if TTY and allowed
    if prompt_if_ambiguous and (mode == "PROMPT" or (mode == "AUTO" and hasattr(__import__("sys"), "stdin") and __import__("sys").stdin.isatty())):
        opts = [f"{m}: {p.name}" for (m, p) in candidates]
        picked = prompt_user_choice(opts, title="Multiple band datasets found. Choose one:")
        picked_mode = picked.split(":", 1)[0].strip()
        picked_path = next(p for (m, p) in candidates if m == picked_mode)
        return picked_path, picked_mode

    # Non-interactive AUTO: choose SOC if available, else NOSOC, else first
    for pref in ("SOC", "NOSOC", "BAND"):
        for (m, p) in candidates:
            if m == pref:
                return p, m
    return candidates[0][1], candidates[0][0]


# ----------------------------
# GNUplot helpers
# ----------------------------
def build_gnuplot_palette_from_cmap(cmap_name: str, n_anchor: int = 7) -> str:
    """Build a gnuplot palette from a matplotlib colormap."""
    cmap = get_cmap(cmap_name)
    anchors = []
    for i in range(n_anchor):
        frac = i / (n_anchor - 1) if n_anchor > 1 else 0.0
        rgb = cmap(frac)[:3]
        anchors.append((frac, rgb[0], rgb[1], rgb[2]))
    parts = ", ".join([f"{a[0]:.3f} {a[1]:.3f} {a[2]:.3f} {a[3]:.3f}" for a in anchors])
    return f"set palette defined ({parts})"


def write_long_data(out_dat: Path, kpath: np.ndarray, energies: np.ndarray, style: str, weights: Optional[np.ndarray] = None) -> None:
    """Write gnuplot long-format file (blank line between bands)."""
    nbands, nk = energies.shape
    with out_dat.open("w", encoding="utf-8") as f:
        if style == "plain":
            f.write("# k   E\n")
        elif style == "bandindex":
            f.write("# k   E   band_index\n")
        elif style == "fatband":
            f.write("# k   E   band_index   weight\n")
        else:
            raise ValueError(f"Unknown style: {style}")

        for b in range(nbands):
            bi = b + 1
            for i in range(nk):
                if style == "plain":
                    f.write(f"{kpath[i]:.8f} {energies[b, i]:.8f}\n")
                elif style == "bandindex":
                    f.write(f"{kpath[i]:.8f} {energies[b, i]:.8f} {bi:d}\n")
                else:
                    w = float(weights[b, i]) if weights is not None else 0.0
                    f.write(f"{kpath[i]:.8f} {energies[b, i]:.8f} {bi:d} {w:.8f}\n")
            f.write("\n")


def write_gnuplot_script(
    out_gp: Path,
    data_dat: Path,
    out_png_name: str,
    klabels: List[Tuple[str, float]],
    style: str,
    nbands: int,
    emin: float,
    emax: float,
    xmin: float,
    xmax: float,
    cmap_name: str,
    show_colorbox: bool,
    no_vlines: bool,
    fat_color: str = "solid",
    fat_scale: float = 12.0,
    fat_power: float = 0.5,
    fat_abs: bool = True,
    line_color: str = "black",
    fat_point_color: str = "#1f77b4",
    weight_range: Optional[Tuple[float, float]] = None,
) -> None:
    xtics = ", ".join([f"'{lab}' {pos:.6f}" for lab, pos in klabels]) if klabels else ""

    vlines = ""
    if (not no_vlines) and klabels:
        for i, (_, pos) in enumerate(klabels):
            vlines += (
                f"set arrow {10+i} from {pos:.6f}, {emin:.6f} to {pos:.6f}, {emax:.6f} "
                f"nohead dt 2 lw 1 lc rgb 'black'\n"
            )

    palette_line = build_gnuplot_palette_from_cmap(cmap_name, n_anchor=6)

    base_header = f"""# --------------------------------------------
# GNUplot script generated by vaspkit_band_plotter_v4.py
# Style: {style}
# Edit axes/colors here freely.
# --------------------------------------------
set terminal pngcairo size 1200,800 enhanced font "Arial,18"
set output '{out_png_name}'
set encoding utf8

unset grid
set tics out
set border linewidth 1.5
unset key

set xlabel 'k-path'
set ylabel 'Energy (eV)  (E - E_F)'
set xrange [{xmin:.6f}:{xmax:.6f}]
set yrange [{emin:.6f}:{emax:.6f}]

# High-symmetry labels
{'set xtics (' + xtics + ')' if xtics else 'set xtics auto'}

# Fermi level (E=0) -- the ONLY horizontal reference line
set arrow 1 from {xmin:.6f},0 to {xmax:.6f},0 nohead dt 2 lw 1 lc rgb 'black'

# Vertical lines at high-symmetry points
{vlines}
"""

    if style == "plain":
        gp = base_header + f"""
# Data file format: k  E  (blank line between bands)
plot '{data_dat.name}' using 1:2 with lines lw 1 lc rgb '{line_color}' notitle
"""
        out_gp.write_text(gp, encoding="utf-8")
        return

    if style == "bandindex":
        colorbox_lines = ""
        if show_colorbox:
            colorbox_lines = (
                "set colorbox\n"
                f"set cbrange [1:{nbands}]\n"
                "set cblabel 'Band index'\n"
            )
        else:
            colorbox_lines = "unset colorbox\n"

        gp = base_header + f"""
# Palette for band colors (edit this if you want different colors)
{palette_line}

{colorbox_lines}

# Data file format: k  E  band_index (blank line between bands)
plot '{data_dat.name}' using 1:2:3 with lines lw 1 lc palette notitle
"""
        out_gp.write_text(gp, encoding="utf-8")
        return

    # fatband
    if fat_color == "bandindex":
        cb_lines = ""
        if show_colorbox:
            cb_lines = (
                "set colorbox\n"
                f"set cbrange [1:{nbands}]\n"
                "set cblabel 'Band index'\n"
            )
        else:
            cb_lines = "unset colorbox\n"
        abs_expr = "abs($4)" if fat_abs else "($4)"
        size_expr = f"({fat_scale}*(({abs_expr})**{fat_power}))"
        gp = base_header + f"""
{palette_line}

{cb_lines}

# Data: k  E  band_index  weight
plot \
  '{data_dat.name}' using 1:2 with lines lw 0.8 lc rgb 'gray60' notitle, \
  '' using 1:2:3:({size_expr}) with points pt 7 ps variable lc palette notitle
"""
        out_gp.write_text(gp, encoding="utf-8")
        return

    if fat_color == "weight":
        wmin, wmax = (0.0, 1.0)
        if weight_range is not None:
            wmin, wmax = weight_range
        cb_lines = ""
        if show_colorbox:
            cb_lines = (
                "set colorbox\n"
                f"set cbrange [{wmin:.6g}:{wmax:.6g}]\n"
                "set cblabel 'Weight'\n"
            )
        else:
            cb_lines = "unset colorbox\n"
        abs_expr = "abs($4)" if fat_abs else "($4)"
        size_expr = f"({fat_scale}*(({abs_expr})**{fat_power}))"
        gp = base_header + f"""
{palette_line}

{cb_lines}

# Data: k  E  band_index  weight
plot \
  '{data_dat.name}' using 1:2 with lines lw 0.8 lc rgb 'gray60' notitle, \
  '' using 1:2:4:({size_expr}) with points pt 7 ps variable lc palette notitle
"""
        out_gp.write_text(gp, encoding="utf-8")
        return

    # solid
    abs_expr = "abs($4)" if fat_abs else "($4)"
    size_expr = f"({fat_scale}*(({abs_expr})**{fat_power}))"
    gp = base_header + f"""
unset colorbox

# Data: k  E  band_index  weight
plot \
  '{data_dat.name}' using 1:2 with lines lw 0.8 lc rgb 'gray60' notitle, \
  '' using 1:2:({size_expr}) with points pt 7 ps variable lc rgb '{fat_point_color}' notitle
"""
    out_gp.write_text(gp, encoding="utf-8")


# ----------------------------
# PNG (Matplotlib)
# ----------------------------
def save_png_matplotlib(
    out_png: Path,
    kpath: np.ndarray,
    energies: np.ndarray,
    klabels: List[Tuple[str, float]],
    emin: float,
    emax: float,
    style: str,
    cmap_name: str,
    show_colorbar: bool,
    lw: float,
    dpi: int,
    line_color: str,
    no_vlines: bool,
    fat_weights: Optional[np.ndarray] = None,
    fat_color: str = "solid",
    fat_scale: float = 40.0,
    fat_power: float = 0.5,
    fat_abs: bool = True,
) -> None:
    nbands = energies.shape[0]
    cmap = get_cmap(cmap_name)
    norm = Normalize(vmin=1, vmax=nbands)

    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    ax.grid(False)  # no gridlines

    if style == "plain":
        for b in range(nbands):
            ax.plot(kpath, energies[b, :], lw=lw, color=line_color)
    elif style == "bandindex":
        for b in range(nbands):
            bi = b + 1
            ax.plot(kpath, energies[b, :], lw=lw, color=cmap(norm(bi)))
    else:
        for b in range(nbands):
            ax.plot(kpath, energies[b, :], lw=0.8, color="0.6")
        if fat_weights is None:
            raise ValueError("fat_weights is required for style=fatband")

        nk = len(kpath)
        xs = np.tile(kpath, nbands)
        ys = energies.reshape(-1)
        w = fat_weights.reshape(-1)

        w_for_size = np.abs(w) if fat_abs else w
        w_for_size = np.clip(w_for_size, 0.0, None)
        sizes = fat_scale * (w_for_size ** fat_power)

        if fat_color == "bandindex":
            band_idx = np.repeat(np.arange(1, nbands + 1), nk)
            sc = ax.scatter(xs, ys, s=sizes, c=band_idx, cmap=cmap, vmin=1, vmax=nbands, linewidths=0)
            if show_colorbar:
                cbar = fig.colorbar(sc, ax=ax, pad=0.02)
                cbar.set_label("Band index")
        elif fat_color == "weight":
            w_color = np.abs(w) if fat_abs else w
            sc = ax.scatter(xs, ys, s=sizes, c=w_color, cmap=cmap, linewidths=0)
            if show_colorbar:
                cbar = fig.colorbar(sc, ax=ax, pad=0.02)
                cbar.set_label("Weight")
        else:
            ax.scatter(xs, ys, s=sizes, c="tab:blue", linewidths=0)

    # Only horizontal reference line
    ax.axhline(0.0, ls="--", lw=1.0, color="black")

    # Vertical lines and x ticks
    if (not no_vlines) and klabels:
        xs = [pos for _, pos in klabels]
        labs = [lab for lab, _ in klabels]
        for x in xs:
            ax.axvline(x, ls="--", lw=0.8, color="black", alpha=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels(labs)

    ax.set_xlim(float(np.min(kpath)), float(np.max(kpath)))
    ax.set_ylim(emin, emax)
    ax.set_xlabel("k-path")
    ax.set_ylabel("Energy (eV)  (E - E_F)")
    ax.tick_params(direction="in", top=True, right=True)

    if style == "bandindex" and show_colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Band index")

    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ----------------------------
# HTML (Plotly)
# ----------------------------
def save_html_plotly(
    out_html: Path,
    kpath: np.ndarray,
    energies: np.ndarray,
    klabels: List[Tuple[str, float]],
    emin: float,
    emax: float,
    style: str,
    cmap_name: str,
    show_colorbar: bool,
    marker_size: float,
    line_color: str,
    no_vlines: bool,
    fat_weights: Optional[np.ndarray] = None,
    fat_color: str = "solid",
    fat_scale: float = 18.0,
    fat_power: float = 0.5,
    fat_abs: bool = True,
) -> None:
    if go is None:
        raise RuntimeError("Plotly is not installed. Install with: pip install plotly")

    nbands = energies.shape[0]
    cmap = get_cmap(cmap_name)

    # Plotly colorscale from matplotlib cmap
    scale = [[i / 255.0, to_hex(cmap(i / 255.0))] for i in range(256)]

    fig = go.Figure()
    norm = Normalize(vmin=1, vmax=nbands)
    nk = len(kpath)

    if style == "plain":
        for b in range(nbands):
            bi = b + 1
            fig.add_trace(
                go.Scatter(
                    x=kpath,
                    y=energies[b, :],
                    mode="lines",
                    line=dict(color=line_color, width=1),
                    customdata=np.full(nk, bi),
                    hovertemplate="k=%{x:.4f}<br>E=%{y:.4f} eV<br>Band=%{customdata}<extra></extra>",
                    showlegend=False,
                )
            )

    elif style == "bandindex":
        # Lines ONLY (no dots). Each band has a distinct color (from a colormap).
        # Hover shows the band index.
        for b in range(nbands):
            bi = b + 1
            fig.add_trace(
                go.Scatter(
                    x=kpath,
                    y=energies[b, :],
                    mode="lines",
                    line=dict(color=to_hex(cmap(norm(bi))), width=1),
                    customdata=np.full(nk, bi),
                    hovertemplate="k=%{x:.4f}<br>E=%{y:.4f} eV<br>Band=%{customdata}<extra></extra>",
                    showlegend=False,
                )
            )

        # Optional colorbar (without adding visible markers): add an invisible dummy trace.
        if show_colorbar:
            fig.add_trace(
                go.Scatter(
                    x=[kpath[0], kpath[-1]],
                    y=[emin, emin],
                    mode="markers",
                    marker=dict(
                        size=10,
                        color=[1, nbands],
                        colorscale=scale,
                        cmin=1,
                        cmax=nbands,
                        showscale=True,
                        opacity=0.0,  # invisible points
                        colorbar=dict(title="Band index"),
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    else:  # fatband
        if fat_weights is None:
            raise ValueError("fat_weights is required for style=fatband")

        # base grey lines
        for b in range(nbands):
            fig.add_trace(
                go.Scatter(
                    x=kpath,
                    y=energies[b, :],
                    mode="lines",
                    line=dict(color="rgba(0,0,0,0.30)", width=1),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        xs = np.tile(kpath, nbands)
        ys = energies.reshape(-1)
        band_idx = np.repeat(np.arange(1, nbands + 1), nk)

        w = fat_weights.reshape(-1)
        w_size = np.abs(w) if fat_abs else w
        w_size = np.clip(w_size, 0.0, None)
        sizes = fat_scale * (w_size ** fat_power)
        sizes = np.clip(sizes, 0.0, 40.0)

        if fat_color == "bandindex":
            marker = dict(
                size=sizes,
                color=band_idx,
                colorscale=scale,
                cmin=1,
                cmax=nbands,
                showscale=show_colorbar,
                colorbar=dict(title="Band index") if show_colorbar else None,
                opacity=0.95,
            )
        elif fat_color == "weight":
            w_col = np.abs(w) if fat_abs else w
            marker = dict(
                size=sizes,
                color=w_col,
                colorscale=scale,
                showscale=show_colorbar,
                colorbar=dict(title="Weight") if show_colorbar else None,
                opacity=0.95,
            )
        else:
            marker = dict(size=sizes, color="rgba(31,119,180,0.95)")

        fig.add_trace(
            go.Scattergl(
                x=xs,
                y=ys,
                mode="markers",
                marker=marker,
                customdata=np.vstack([band_idx, w]).T,
                hovertemplate="k=%{x:.4f}<br>E=%{y:.4f} eV<br>Band=%{customdata[0]}<br>W=%{customdata[1]:.4f}<extra></extra>",
                showlegend=False,
            )
        )

    # Shapes: ONLY Fermi horizontal + (optional) vertical high-symmetry lines
    shapes = [
        dict(
            type="line",
            xref="paper",
            x0=0,
            x1=1,
            yref="y",
            y0=0,
            y1=0,
            line=dict(dash="dash", width=1, color="black"),
        )
    ]
    if (not no_vlines) and klabels:
        for _, pos in klabels:
            shapes.append(
                dict(
                    type="line",
                    xref="x",
                    x0=pos,
                    x1=pos,
                    yref="y",
                    y0=emin,
                    y1=emax,
                    line=dict(dash="dot", width=1, color="black"),
                )
            )

    tickvals = [pos for _, pos in klabels] if klabels else None
    ticktext = [lab for lab, _ in klabels] if klabels else None

    fig.update_layout(
        template="simple_white",
        xaxis=dict(
            title="k-path",
            range=[float(np.min(kpath)), float(np.max(kpath))],
            tickmode="array" if klabels else "auto",
            tickvals=tickvals,
            ticktext=ticktext,
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor="black",
            mirror=True,
        ),
        yaxis=dict(
            title="Energy (eV)  (E - E_F)",
            range=[emin, emax],
            showgrid=False,  # no horizontal gridlines
            zeroline=False,
            showline=True,
            linecolor="black",
            mirror=True,
        ),
        shapes=shapes,
        margin=dict(l=80, r=80, t=40, b=80),
    )

    out_html.write_text(fig.to_html(include_plotlyjs="cdn"), encoding="utf-8")


# ----------------------------
# CLI / main
# ----------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="VASPkit band plotter: GNUplot script + PNG + interactive HTML (plain/bandindex/fatband)."
    )
    ap.add_argument("--path", type=str, default=".", help="Folder containing KLABELS/KLINES and PBAND/BAND files.")
    ap.add_argument(
        "--mode",
        choices=["AUTO", "PROMPT", "NOSOC", "SOC", "SOC_SX", "SOC_SY", "SOC_SZ"],
        default="AUTO",
        help="AUTO: auto-detect SOC vs non-SOC; PROMPT: ask; or force NOSOC/SOC/SOC_SX/SOC_SY/SOC_SZ.",
    )
    ap.add_argument(
        "--band-file",
        type=str,
        default=None,
        help="Explicit band file (PBAND/BAND). If not given, auto-detect based on --mode.",
    )
    ap.add_argument("--klabels", type=str, default="KLABELS", help="KLABELS filename (default: KLABELS).")
    ap.add_argument("--klines", type=str, default="KLINES.dat", help="KLINES filename (default: KLINES.dat).")
    ap.add_argument("--out", type=str, default="band", help="Output prefix (default: band).")

    # style
    ap.add_argument(
        "--style",
        choices=["bandindex", "plain", "fatband"],
        default="bandindex",
        help="bandindex: color by band index; plain: single-color bands; fatband: marker size ~ projection weight.",
    )
    ap.add_argument("--cmap", type=str, default="turbo", help="Colormap for bandindex/fatband (matplotlib name).")

    # fatband
    ap.add_argument("--fat-col", type=str, default="tot", help="Projection column for fatband size (s,p,d,px,...,tot).")
    ap.add_argument(
        "--fat-color",
        choices=["solid", "bandindex", "weight"],
        default="solid",
        help="Fatband point color mapping: solid / bandindex / weight.",
    )
    ap.add_argument("--fat-scale", type=float, default=14.0, help="Scale factor for fatband marker size (HTML+gnuplot).")
    ap.add_argument("--fat-power", type=float, default=0.5, help="Exponent for fatband marker size (0.5=sqrt).")
    ap.add_argument("--fat-abs", action="store_true", help="Use abs(weight) for marker sizes/colors (recommended for SOC_SX/SY/SZ).")
    ap.add_argument("--fat-point-color", type=str, default="#1f77b4", help="Point color when --fat-color solid (gnuplot).")

    # ranges
    ap.add_argument("--emin", type=float, default=None, help="Min energy to plot.")
    ap.add_argument("--emax", type=float, default=None, help="Max energy to plot.")
    ap.add_argument("--shift", type=float, default=0.0, help="Energy shift (E -> E + shift). Default 0 (for E-Ef files).")

    # cosmetics
    ap.add_argument("--no-colorbar", action="store_true", help="Disable colorbar (HTML/PNG/gnuplot).")
    ap.add_argument("--lw", type=float, default=1.0, help="Line width for PNG.")
    ap.add_argument("--dpi", type=int, default=600, help="DPI for PNG export.")
    ap.add_argument("--marker-size", type=float, default=3.0, help="Marker size in HTML for bandindex colored points.")
    ap.add_argument("--line-color", type=str, default="black", help="Line color for --style plain.")
    ap.add_argument("--no-vlines", action="store_true", help="Do not draw vertical high-symmetry lines.")

    # outputs
    ap.add_argument("--no-gnuplot", action="store_true", help="Do not write gnuplot script/data.")
    ap.add_argument("--run-gnuplot", action="store_true", help="Try to run gnuplot to create PNG (if installed).")
    ap.add_argument("--no-png", action="store_true", help="Do not write PNG.")
    ap.add_argument("--no-html", action="store_true", help="Do not write HTML.")

    args = ap.parse_args()

    folder = Path(args.path).expanduser().resolve()
    if not folder.exists():
        raise SystemExit(f"[ERROR] Folder not found: {folder}")

    # Determine band file
    resolved_mode = args.mode
    if args.band_file:
        band_file = Path(args.band_file).expanduser().resolve()
        if not band_file.exists():
            raise SystemExit(f"[ERROR] Band file not found: {band_file}")
    else:
        band_file, resolved_mode = find_band_file(folder, args.mode, args.style, prompt_if_ambiguous=True)

    # Read labels and default energy window
    klabels = parse_klabels(folder / args.klabels)
    win = parse_klines_energy_window(folder / args.klines)

    # Parse band data
    bd = parse_band_file(band_file)

    # Apply energy shift
    if args.shift:
        bd.energies = bd.energies + float(args.shift)

    # Determine y-range
    emin = args.emin
    emax = args.emax
    if emin is None or emax is None:
        if win is not None:
            emin = win[0] if emin is None else emin
            emax = win[1] if emax is None else emax
        else:
            emin = float(np.min(bd.energies)) if emin is None else emin
            emax = float(np.max(bd.energies)) if emax is None else emax

    # Fatband weights if needed
    fat_weights = None
    weight_range = None
    if args.style == "fatband":
        if bd.projections is None:
            raise SystemExit(
                "[ERROR] --style fatband requires a PBAND_* file with projection columns.\n"
                "        Use --band-file PBAND_...dat (not BAND*.dat)."
            )
        if args.fat_col not in bd.projections:
            avail = ", ".join(sorted(bd.projections.keys()))
            raise SystemExit(f"[ERROR] fat column '{args.fat_col}' not found.\nAvailable: {avail}")
        fat_weights = bd.projections[args.fat_col]
        w_for_range = np.abs(fat_weights) if args.fat_abs else fat_weights
        weight_range = (float(np.min(w_for_range)), float(np.max(w_for_range)))

    out_prefix = Path(args.out)
    data_dat = out_prefix.parent / (out_prefix.name + "_long.dat")
    out_gp = out_prefix.with_suffix(".gp")
    out_png = out_prefix.with_suffix(".png")
    out_html = out_prefix.with_suffix(".html")

    # GNUplot outputs
    if not args.no_gnuplot:
        write_long_data(data_dat, bd.kpath, bd.energies, style=args.style, weights=fat_weights)
        write_gnuplot_script(
            out_gp=out_gp,
            data_dat=data_dat,
            out_png_name=out_png.name,
            klabels=klabels,
            style=args.style,
            nbands=bd.nbands,
            emin=float(emin),
            emax=float(emax),
            xmin=float(np.min(bd.kpath)),
            xmax=float(np.max(bd.kpath)),
            cmap_name=args.cmap,
            show_colorbox=not args.no_colorbar,
            no_vlines=bool(args.no_vlines),
            fat_color=args.fat_color,
            fat_scale=float(args.fat_scale),
            fat_power=float(args.fat_power),
            fat_abs=bool(args.fat_abs),
            line_color=args.line_color,
            fat_point_color=args.fat_point_color,
            weight_range=weight_range,
        )
        print(f"[OK] Selected dataset mode : {resolved_mode}")
        print(f"[OK] Using band file      : {band_file}")
        print(f"[OK] Wrote gnuplot data   : {data_dat}")
        print(f"[OK] Wrote gnuplot script : {out_gp}")

    # PNG
    if not args.no_png:
        used_gnuplot = False
        if args.run_gnuplot and not args.no_gnuplot:
            gp = shutil.which("gnuplot")
            if gp is not None:
                try:
                    subprocess.run([gp, str(out_gp)], check=True, cwd=str(out_gp.parent))
                    used_gnuplot = True
                    print(f"[OK] Rendered PNG with gnuplot: {out_png}")
                except Exception as exc:
                    print(f"[WARN] gnuplot render failed ({exc}); falling back to matplotlib.")

        if not used_gnuplot:
            save_png_matplotlib(
                out_png=out_png,
                kpath=bd.kpath,
                energies=bd.energies,
                klabels=klabels,
                emin=float(emin),
                emax=float(emax),
                style=args.style,
                cmap_name=args.cmap,
                show_colorbar=not args.no_colorbar,
                lw=float(args.lw),
                dpi=int(args.dpi),
                line_color=args.line_color,
                no_vlines=bool(args.no_vlines),
                fat_weights=fat_weights,
                fat_color=args.fat_color,
                fat_scale=float(args.fat_scale) * 6.0,
                fat_power=float(args.fat_power),
                fat_abs=bool(args.fat_abs),
            )
            print(f"[OK] Wrote PNG (matplotlib): {out_png}")

    # HTML
    if not args.no_html:
        save_html_plotly(
            out_html=out_html,
            kpath=bd.kpath,
            energies=bd.energies,
            klabels=klabels,
            emin=float(emin),
            emax=float(emax),
            style=args.style,
            cmap_name=args.cmap,
            show_colorbar=not args.no_colorbar,
            marker_size=float(args.marker_size),
            line_color=args.line_color,
            no_vlines=bool(args.no_vlines),
            fat_weights=fat_weights,
            fat_color=args.fat_color,
            fat_scale=float(args.fat_scale),
            fat_power=float(args.fat_power),
            fat_abs=bool(args.fat_abs),
        )
        print(f"[OK] Wrote HTML: {out_html}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

