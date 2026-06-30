#!/usr/bin/env python3
"""
plot_pband_projection_cmap_interactive_v4.py

Interactive "Pt-style" projected band plotter from VASPKit PBAND_*.dat files.

What it does
------------
- Plots band-structure lines colored by a chosen projection weight (element or orbital),
  with an optional VASPKit KLABELS file for high-symmetry ticks.
- Produces a Matplotlib figure + PNG, and optionally exports gnuplot-friendly data + script.

Why v2?
-------
Many users generate PBAND files with VASPKit option:

  NORMALIZE_ORBITAL_WEIGHTS = .TRUE.

In that case, the projection weights are *already normalized per state* (typically 0..1),
so you should NOT renormalize again by a global max (unless you explicitly want to
stretch contrast).

This v2 script:
- detects whether weights look already normalized (and/or whether 'tot' ~ 1),
- asks how you want to handle weights:
    * use normalized weights as-is (0..1)   [recommended for VASPKit normalized output]
    * stretch contrast to full 0..1 (divide by max)
    * use raw weights with a raw colorbar range (0..p99 or custom)
    * (if 'tot' exists) use orbital fraction w/tot (0..1)

Inputs (typical VASPKit outputs)
--------------------------------
- PBAND_<El>.dat     (orbital-resolved: s, px, py, pz, d..., tot)
  or PBAND_ELEMENTS.dat (element weights)
- (optional) KLABELS (high-symmetry positions & labels for x-ticks)

Run:
  python3 plot_pband_projection_cmap_interactive_v4.py

Requirements:
  numpy, matplotlib
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize


# ----------------------------- helpers -----------------------------

def _prompt(msg: str, default: Optional[str] = None) -> str:
    if default is None:
        return input(msg).strip()
    s = input(f"{msg} [{default}] : ").strip()
    return s if s else default


def _yesno(msg: str, default_yes: bool = True) -> bool:
    d = "Y/n" if default_yes else "y/N"
    s = input(f"{msg} ({d}) : ").strip().lower()
    if not s:
        return default_yes
    return s.startswith("y")


def _prompt_float(msg: str, default: float) -> float:
    while True:
        s = _prompt(msg, str(default))
        try:
            return float(s)
        except ValueError:
            print("! Please enter a number.")


def _prompt_range(msg: str, default: Tuple[float, float]) -> Tuple[float, float]:
    while True:
        s = _prompt(f"{msg} (min max)", f"{default[0]} {default[1]}")
        parts = s.replace(",", " ").split()
        if len(parts) != 2:
            print("! Please enter two numbers.")
            continue
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            print("! Please enter valid numbers.")
            continue
        if a >= b:
            print("! min must be < max.")
            continue
        return (a, b)


def _choose_from_list(options: Sequence[str], title: str, default_idx: int = 0) -> str:
    if not options:
        raise ValueError("No options to choose from.")
    print(f"\n{title}")
    for i, opt in enumerate(options, 1):
        mark = "*" if i - 1 == default_idx else " "
        print(f"  {i:2d}){mark} {opt}")
    while True:
        s = _prompt("Choose number", str(default_idx + 1))
        try:
            k = int(s)
        except ValueError:
            print("! Enter an integer.")
            continue
        if 1 <= k <= len(options):
            return options[k - 1]
        print("! Out of range.")


# ----------------------------- parsing -----------------------------

def parse_pband(path: Path) -> Tuple[List[str], int, int, List[np.ndarray]]:
    """
    Returns:
      cols: orbital/element columns (strings)
      nkpts, nbands
      bands: list of arrays, each shape (nkpts, 2+len(cols)): [x, E, col1, col2, ...]
    """
    text = path.read_text(errors="ignore").splitlines()

    header = None
    for line in text:
        if line.strip().startswith("#") and "K-Path" in line and "Energy" in line:
            header = line
            break
    if header is None:
        raise ValueError(f"Could not find header in {path}")

    tokens = header.strip().lstrip("#").split()
    try:
        epos = tokens.index("Energy")
    except ValueError:
        epos = 1
    cols = tokens[epos + 1 :]

    nkpts = nbands = None
    for line in text:
        if "NKPTS" in line and "NBANDS" in line:
            m = re.search(r"NKPTS\s*&\s*NBANDS:\s*(\d+)\s+(\d+)", line)
            if m:
                nkpts = int(m.group(1))
                nbands = int(m.group(2))
            break
    if nkpts is None or nbands is None:
        raise ValueError(f"Could not parse NKPTS/NBANDS in {path}")

    band_starts = [i for i, line in enumerate(text) if "Band-Index" in line]
    bands: List[np.ndarray] = []
    ncol = len(cols)

    for start in band_starts:
        rows: List[List[float]] = []
        j = start + 1
        while j < len(text) and len(rows) < nkpts:
            s = text[j].strip()
            if s and not s.startswith("#"):
                parts = s.split()
                if len(parts) >= 2 + ncol:
                    try:
                        rows.append([float(x) for x in parts[: 2 + ncol]])
                    except ValueError:
                        pass
            j += 1
        if len(rows) == nkpts:
            bands.append(np.array(rows, dtype=float))

    if not bands:
        raise ValueError(f"No bands could be parsed from {path}")
    return cols, nkpts, len(bands), bands


def read_klabels(path: Path) -> Tuple[List[float], List[str]]:
    """
    Parse VASPKit KLABELS:
      label  x
    """
    xs: List[float] = []
    labs: List[str] = []
    if not path.exists():
        return xs, labs

    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("K-Label") or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        lab = parts[0]
        try:
            x = float(parts[1])
        except ValueError:
            continue
        if lab.upper() == "GAMMA":
            lab = "Γ"
        xs.append(x)
        labs.append(lab)
    return xs, labs


def normalize_orb_name(name: str) -> str:
    return name.strip().lower().replace(" ", "")


def expand_orbital_selection(cols: List[str], spec: str) -> Tuple[List[str], str]:
    """
    Returns (orb_cols, label_string)

    spec can be:
      - tot
      - s, px, py, pz
      - p  (px+py+pz)
      - d  (5 d's)
      - pxy (px+py)
      - custom list: px+py or px,py or "dxy dyz dz2 ..."
    """
    colmap = {c.lower(): c for c in cols}

    def has(c: str) -> bool:
        return c.lower() in colmap

    s = normalize_orb_name(spec)
    if s in ("tot", "total"):
        if has("tot"):
            return [colmap["tot"]], "tot"
        raise ValueError("'tot' column not found in this PBAND file.")
    if s == "s":
        if has("s"):
            return [colmap["s"]], "s"
        raise ValueError("'s' column not found.")
    if s in ("p", "p_all"):
        picks = [colmap[c] for c in ("px", "py", "pz") if has(c)]
        if not picks:
            # some PBAND formats may have a single 'p' column
            if has("p"):
                return [colmap["p"]], "p"
            raise ValueError("No p orbitals (px/py/pz) found.")
        return picks, "p=px+py+pz"
    if s == "pxy":
        picks = [colmap[c] for c in ("px", "py") if has(c)]
        if not picks:
            raise ValueError("px/py not found.")
        return picks, "pxy=px+py"
    if s == "d":
        picks = [colmap[c] for c in ("dxy", "dyz", "dz2", "dxz", "dx2-y2") if has(c)]
        if not picks:
            if has("d"):
                return [colmap["d"]], "d"
            raise ValueError("No d orbitals found.")
        return picks, "d (five d's)"

    # custom list
    parts = re.split(r"[+, ]+", spec.strip())
    picks: List[str] = []
    for p in parts:
        if not p:
            continue
        key = p.lower()
        if key in colmap:
            picks.append(colmap[key])
        else:
            raise ValueError(f"Unknown orbital '{p}' (available: {', '.join(cols)})")
    if not picks:
        raise ValueError("No orbitals selected.")
    label = "+".join(picks)
    return picks, label



# ----------------------------- weight handling -----------------------------

@dataclass
class WeightDiagnostics:
    # Stats across ALL projection columns in the PBAND file
    weights_min: float
    weights_max: float
    weights_p99: float

    # 'tot' column diagnostics (if present)
    has_tot: bool
    tot_stats: Optional[Tuple[float, float, float, float]]  # min, max, mean, std
    tot_near_one: bool

    # Heuristic: if all projection columns are already bounded ~[0,1], we treat them as "normalized"
    weights_bounded_01: bool
    likely_normalized: bool


def detect_vaspkit_normalization(cols: List[str], bands: List[np.ndarray]) -> WeightDiagnostics:
    """Heuristic detection for VASPKit-like normalized PBAND weights.

    IMPORTANT:
    - In many VASPKit PBAND_<El>.dat files, the 'tot' column is the *total contribution of that element*
      and is NOT expected to be 1.0 (it can vary 0..1). So we do *not* rely on mean(tot)≈1
      as the primary criterion.
    - The safest heuristic for plotting is: are projection values already within ~[0,1]?
      If yes, we can plot them directly with a 0..1 colorbar without extra scaling.
    """
    # stack all projection columns (exclude x and E)
    w_all = np.concatenate([b[:, 2:] for b in bands], axis=0)
    wmin = float(np.nanmin(w_all))
    wmax = float(np.nanmax(w_all))
    wp99 = float(np.nanpercentile(w_all, 99))

    # Allow tiny numerical overshoot/undershoot
    bounded = (wmax <= 1.05) and (wmin >= -0.05)

    cols_l = [c.lower() for c in cols]
    tot_stats = None
    tot_near_one = False
    has_tot = "tot" in cols_l
    if has_tot:
        tot_idx = cols_l.index("tot")
        tot = w_all[:, tot_idx]
        tmin = float(np.nanmin(tot))
        tmax = float(np.nanmax(tot))
        tmean = float(np.nanmean(tot))
        tstd = float(np.nanstd(tot))
        tot_stats = (tmin, tmax, tmean, tstd)
        tot_near_one = (0.95 <= tmean <= 1.05) and (tstd <= 0.05)

    likely = bounded

    return WeightDiagnostics(
        weights_min=wmin,
        weights_max=wmax,
        weights_p99=wp99,
        has_tot=has_tot,
        tot_stats=tot_stats,
        tot_near_one=tot_near_one,
        weights_bounded_01=bounded,
        likely_normalized=likely,
    )

def compute_weight_stats(bands: List[np.ndarray], cols: List[str], orb_cols: List[str]) -> Tuple[float, float, float]:
    """Return (min, max, p99) of the *raw* weight sum for the chosen orbital columns."""
    idx = {c: i for i, c in enumerate(cols)}
    w_list = []
    for b in bands:
        w = np.zeros(b.shape[0], dtype=float)
        for oc in orb_cols:
            w += b[:, 2 + idx[oc]]
        w_list.append(w)
    w_all = np.concatenate(w_list)
    w_min = float(np.nanmin(w_all))
    w_max = float(np.nanmax(w_all))
    w_p99 = float(np.nanpercentile(w_all, 99))
    return w_min, w_max, w_p99


def transform_weight(
    raw_w: np.ndarray,
    band_block: np.ndarray,
    cols: List[str],
    mode: str,
    global_wmax: float,
) -> np.ndarray:
    """
    Transform weight array according to selected mode.

    mode:
      - 'raw01'     : clamp to [0,1] (for already-normalized weights)
      - 'stretch01' : divide by global max -> [0,1]
      - 'raw'       : keep raw (clip negatives to 0), no forced max=1
      - 'by_tot'    : w/tot (requires 'tot' column), then clamp [0,1]
    """
    w = np.array(raw_w, dtype=float)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

    if mode == "raw01":
        return np.clip(w, 0.0, 1.0)

    if mode == "stretch01":
        denom = global_wmax if global_wmax > 0 else 1.0
        w2 = w / denom
        return np.clip(w2, 0.0, 1.0)

    if mode == "raw":
        return np.clip(w, 0.0, None)

    if mode == "by_tot":
        cols_l = [c.lower() for c in cols]
        if "tot" not in cols_l:
            raise ValueError("'by_tot' requested but no 'tot' column exists in this PBAND file.")
        tot_idx = cols_l.index("tot")
        tot = np.array(band_block[:, 2 + tot_idx], dtype=float)
        denom = np.where(tot > 1e-12, tot, np.nan)
        w2 = w / denom
        w2 = np.nan_to_num(w2, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(w2, 0.0, 1.0)

    raise ValueError(f"Unknown weight mode: {mode}")

# ----------------------------- plotting -----------------------------

PT_LIKE_CMAP = LinearSegmentedColormap.from_list(
    "pt_like",
    [(0.0, "blue"), (0.33, "black"), (0.66, "red"), (1.0, "yellow")],
)

MATPLOTLIB_CMAPS = [
    "pt_like (blue->black->red->yellow)",
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "turbo",
    "jet",
]


def get_cmap(name: str):
    if name.startswith("pt_like"):
        return PT_LIKE_CMAP
    return plt.get_cmap(name)


def plot_colormap_bands(
    bands: List[np.ndarray],
    cols: List[str],
    orb_cols: List[str],
    title: str,
    kpos: List[float],
    klab: List[str],
    e_shift: float,
    energy_range: Tuple[float, float],
    cmap_name: str,
    weight_mode: str,
    norm_vmax: float,
    global_wmax: float,
    linewidth: float = 2.0,
    out_png: Optional[Path] = None,
):
    col_index = {c: i for i, c in enumerate(cols)}
    cmap = get_cmap(cmap_name)
    norm = Normalize(vmin=0.0, vmax=float(norm_vmax))

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    mappables = []

    for b in bands:
        x = b[:, 0]
        E = b[:, 1] - e_shift

        # raw weight on each k-point (sum of selected orbitals/columns)
        raw_w = np.zeros_like(E)
        for oc in orb_cols:
            raw_w += b[:, 2 + col_index[oc]]

        # transform weight according to mode
        w = transform_weight(raw_w, b, cols, mode=weight_mode, global_wmax=global_wmax)

        # keep only bands intersecting window (faster / cleaner)
        if np.all((E < energy_range[0]) | (E > energy_range[1])):
            continue

        pts = np.column_stack([x, E]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        wseg = 0.5 * (w[:-1] + w[1:])

        lc = LineCollection(segs, cmap=cmap, norm=norm)
        lc.set_array(wseg)
        lc.set_linewidth(linewidth)
        ax.add_collection(lc)
        mappables.append(lc)

    # symmetry verticals and ticks
    if kpos:
        for xx in kpos:
            ax.axvline(xx, color="k", lw=1.0, alpha=0.6)
        ax.set_xticks(kpos)
        ax.set_xticklabels(klab, fontsize=12)

    ax.axhline(0.0, color="k", lw=1.1, alpha=0.7)
    ax.set_xlim(float(np.min(bands[0][:, 0])), float(np.max(bands[0][:, 0])))
    ax.set_ylim(*energy_range)
    ax.set_xlabel("Wavevector k", fontsize=13)
    ax.set_ylabel(r"$E - E_f$ (eV)", fontsize=13)
    ax.set_title(title, fontsize=16, pad=12)

    if mappables:
        cbar = fig.colorbar(mappables[-1], ax=ax, pad=0.03)
        if weight_mode == "raw01":
            cbar.set_label("Projection weight (0..1)", fontsize=12)
        elif weight_mode == "stretch01":
            cbar.set_label("Scaled projection (w/max) 0..1", fontsize=12)
        elif weight_mode == "by_tot":
            cbar.set_label("Orbital fraction (w/tot) 0..1", fontsize=12)
        else:
            cbar.set_label("Projection weight (raw)", fontsize=12)

    fig.tight_layout()
    if out_png is not None:
        fig.savefig(out_png, dpi=250, bbox_inches="tight")
        print(f"Saved: {out_png}")
    return fig, ax


def write_gnuplot_export(
    out_prefix: Path,
    bands: List[np.ndarray],
    cols: List[str],
    orb_cols: List[str],
    kpos: List[float],
    klab: List[str],
    e_shift: float,
    energy_range: Tuple[float, float],
    title: str,
    png_name: str,
    weight_mode: str,
    norm_vmax: float,
    global_wmax: float,
):
    """
    Write:
      - <prefix>_proj.dat : x  E  w  (blank line between bands)
      - <prefix>_proj.gnu : gnuplot script to reproduce the plot
    """
    col_index = {c: i for i, c in enumerate(cols)}
    dat_path = out_prefix.with_suffix("").as_posix() + "_proj.dat"
    gnu_path = out_prefix.with_suffix("").as_posix() + "_proj.gnu"

    with open(dat_path, "w") as f:
        f.write("# x   E(E-Ef)   weight\n")
        for b in bands:
            x = b[:, 0]
            E = b[:, 1] - e_shift
            raw_w = np.zeros_like(E)
            for oc in orb_cols:
                raw_w += b[:, 2 + col_index[oc]]
            w = transform_weight(raw_w, b, cols, mode=weight_mode, global_wmax=global_wmax)

            for xi, Ei, wi in zip(x, E, w):
                f.write(f"{xi:12.6f} {Ei:12.6f} {wi:12.6f}\n")
            f.write("\n")

    # palette similar to pt_like
    palette = 'set palette defined (0 "blue", 0.33 "black", 0.66 "red", 1 "yellow")\n'

    # xtics string
    xtic_parts = []
    for lab, xx in zip(klab, kpos):
        lab_gp = lab
        if lab == "Γ":
            lab_gp = "{/Symbol G}"
        xtic_parts.append(f'"{lab_gp}" {xx:.6f}')
    xtics = "set xtics (" + ", ".join(xtic_parts) + ")\n" if xtic_parts else ""

    # vlines
    arrows = ""
    for i, xx in enumerate(kpos, 1):
        arrows += f"set arrow {i} from {xx:.6f}, graph 0 to {xx:.6f}, graph 1 nohead lc rgb 'black' lw 1 dt 1\n"

    # gnuplot label consistent with the matplotlib colorbar
    if weight_mode == "raw01":
        cblabel = "Projection weight (0..1)"
    elif weight_mode == "stretch01":
        cblabel = "Scaled projection (w/max) 0..1"
    elif weight_mode == "by_tot":
        cblabel = "Orbital fraction (w/tot) 0..1"
    else:
        cblabel = "Projection weight (raw)"

    with open(gnu_path, "w") as g:
        g.write("set terminal pngcairo size 900,700 enhanced font 'Arial,14'\n")
        g.write(f"set output '{png_name}'\n")
        g.write("set xlabel 'Wavevector k'\n")
        g.write("set ylabel 'E - E_f (eV)'\n")
        g.write(f"set title '{title}'\n")
        g.write(f"set cblabel '{cblabel}'\n")
        g.write(f"set cbrange [0:{float(norm_vmax):.6f}]\n")
        g.write(palette)
        g.write("set yrange [%g:%g]\n" % (energy_range[0], energy_range[1]))
        g.write("set grid ytics\n")
        g.write(xtics)
        g.write(arrows)
        g.write("unset key\n")
        g.write("plot '%s' using 1:2:3 with lines lc palette lw 2\n" % Path(dat_path).name)

    print(f"Wrote: {dat_path}")
    print(f"Wrote: {gnu_path}")


# ----------------------------- main -----------------------------

def main() -> int:
    print("\n=== PBAND projected bands (colormap) [v4] ===")
    folder = Path(_prompt("Folder with PBAND_*.dat and (optional) KLABELS", ".")).expanduser().resolve()
    if not folder.exists():
        print(f"! Folder not found: {folder}")
        return 2

    pband_files = sorted(folder.glob("PBAND*.dat"))
    if not pband_files:
        print("! No PBAND*.dat files found.")
        return 2

    chosen = _choose_from_list([p.name for p in pband_files], "Choose PBAND file", default_idx=0)
    pband_path = folder / chosen
    cols, nkpts, nbands, bands = parse_pband(pband_path)
    print(f"\nParsed: {pband_path.name}  (NKPTS={nkpts}, NBANDS={nbands})")
    print("Columns:", ", ".join(cols))

    # klabels
    klabels_path = folder / "KLABELS"
    kpos, klab = read_klabels(klabels_path)
    if kpos:
        print(f"Found KLABELS with {len(kpos)} symmetry points.")
    else:
        print("KLABELS not found (or empty). Plot will use numeric x-axis.")

    # orbital selection
    print("\nOrbital selection examples:")
    print("  tot   | s | p | pxy | d | custom (e.g. px+py or dxy+dyz+dz2)")
    while True:
        spec = _prompt("Choose projection (orbital/element) to color by", "p")
        try:
            orb_cols, orb_lab = expand_orbital_selection(cols, spec)
            break
        except ValueError as e:
            print(f"! {e}")

    # colormap
    cmap_choice = _choose_from_list(MATPLOTLIB_CMAPS, "Choose colormap", default_idx=0)
    cmap_name = cmap_choice.split()[0]  # first token

    # energy controls
    e_shift = _prompt_float("Energy shift to subtract (E_F)", 0.0)
    erange = _prompt_range("Energy window (eV)", (-3.0, 3.0))

    # linewidth
    lw = _prompt_float("Band line width", 2.0)

    # --- normalization handling (NEW) ---
    diag = detect_vaspkit_normalization(cols, bands)
    wmin, wmax, wp99 = compute_weight_stats(bands, cols, orb_cols)

    print("\n--- Weight diagnostics ---")
    print(f"All projection columns (file): min={diag.weights_min:.4f} max={diag.weights_max:.4f} p99={diag.weights_p99:.4f}")
    if diag.has_tot and diag.tot_stats is not None:
        tmin, tmax, tmean, tstd = diag.tot_stats
        msg = (
            f"Detected 'tot' column: tot min={tmin:.4f} max={tmax:.4f} mean={tmean:.4f} std={tstd:.4f}"
        )
        if diag.tot_near_one:
            msg += "  (tot ~ 1 may indicate per-state normalization inside this PBAND file)"
        else:
            msg += "  (NOTE: in many PBAND_<El>.dat files, 'tot' is the element contribution and is not expected to be 1)"
        print(msg)
    print(f"Selected projection raw stats: min={wmin:.4f} max={wmax:.4f} p99={wp99:.4f}")
    sel_bounded = (wmax <= 1.05) and (wmin >= -0.05)
    print(f"Selected projection appears bounded in [0,1]: {'YES' if sel_bounded else 'NO'}")
    print(f"File projection columns bounded in [0,1]: {'YES' if diag.weights_bounded_01 else 'NO'}")

    # Suggest a safe/default mode automatically.
    #
    # Heuristic:
    # - If the selected projection already looks bounded in [0,1], it is *very likely* you enabled
    #   VASPKit NORMALIZE_ORBITAL_WEIGHTS=.TRUE. -> use raw01.
    # - If it is bounded but the maximum is far from 1, raw01 may look "washed out"; in that case
    #   stretch01 gives better visual contrast (still 0..1, but no longer an absolute weight).
    # - If weights are not bounded and 'tot' exists, by_tot is a physically meaningful way to get
    #   an orbital *fraction* (0..1) within that element.
    # - Otherwise, stretch01 is a reasonable visualization fallback.
    if sel_bounded:
        if 0 < wmax < 0.25:
            suggested_mode = "stretch01"
            suggested_desc = "AUTO (recommended): stretch contrast (w/max) because max weight is small"
        else:
            suggested_mode = "raw01"
            suggested_desc = "AUTO (recommended): use weights as-is (0..1) [best for VASPKit NORMALIZE_ORBITAL_WEIGHTS=.TRUE.]"
    else:
        if diag.has_tot:
            suggested_mode = "by_tot"
            suggested_desc = "AUTO (recommended): use orbital fraction (w/tot) to get 0..1"
        else:
            suggested_mode = "stretch01"
            suggested_desc = "AUTO (recommended): stretch contrast (w/max) to get 0..1"

    options: List[str] = []
    modes: List[str] = []

    options.append(suggested_desc)
    modes.append("auto")

    # Always offer these explicit modes
    options.append("Use weights as-is (assume 0..1), clamp to [0,1]  [best if VASPKit NORMALIZE_ORBITAL_WEIGHTS=.TRUE.]")
    modes.append("raw01")
    options.append("Stretch contrast to full 0..1 (divide by global max)")
    modes.append("stretch01")
    options.append("Use raw weights with raw colorbar (no forced normalization)")
    modes.append("raw")
    if diag.has_tot:
        options.append("Use orbital fraction w/tot (then clamp to [0,1])")
        modes.append("by_tot")

    choice = _choose_from_list(options, "Weight scaling / normalization", default_idx=0)
    mode = modes[options.index(choice)]
    if mode == "auto":
        mode = suggested_mode
        print(f"\n>>> Using AUTO mode -> '{mode}'")

    if mode == "raw":
        # choose a reasonable vmax to avoid single outlier saturation
        suggested = wp99 if wp99 > 0 else (wmax if wmax > 0 else 1.0)
        norm_vmax = _prompt_float("Colorbar vmax for raw weights (recommend p99)", float(suggested))
        if norm_vmax <= 0:
            norm_vmax = 1.0
    else:
        norm_vmax = 1.0

    # output
    out_png = folder / _prompt("Output PNG name", f"{pband_path.stem}_{orb_lab}_cmap.png")

    title = f"{pband_path.stem}  |  {orb_lab}"
    plot_colormap_bands(
        bands=bands,
        cols=cols,
        orb_cols=orb_cols,
        title=title,
        kpos=kpos,
        klab=klab,
        e_shift=e_shift,
        energy_range=erange,
        cmap_name=cmap_name,
        weight_mode=mode,
        norm_vmax=norm_vmax,
        global_wmax=wmax,
        linewidth=lw,
        out_png=out_png,
    )

    # gnuplot export
    if _yesno("Write gnuplot export (.dat + .gnu)?", True):
        prefix = folder / out_png.stem
        write_gnuplot_export(
            out_prefix=prefix,
            bands=bands,
            cols=cols,
            orb_cols=orb_cols,
            kpos=kpos,
            klab=klab,
            e_shift=e_shift,
            energy_range=erange,
            title=title,
            png_name=out_png.name,
            weight_mode=mode,
            norm_vmax=norm_vmax,
            global_wmax=wmax,
        )

    if _yesno("Show interactive plot window?", True):
        plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


