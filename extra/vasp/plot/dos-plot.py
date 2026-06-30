#!/usr/bin/env python3
"""
Paper-style DOS plotting for VASPkit outputs (PDOS_*.dat / IPDOS_*.dat)
using Matplotlib (direct PNG export) and/or GNUplot script generation.

Your conventions (as you said):
  - PDOS_*.dat  : projected DOS (DOS)
  - IPDOS_*.dat : integrated DOS (IDOS)
  - Energies are already E - Ef  -> Ef is at 0 eV (no shifting needed)

SOC vs No-SOC file names supported:
  Non-SOC:
    PDOS_Bi.dat, IPDOS_Bi.dat
  SOC (non-spin-polarized charge):
    PDOS_Bi_SOC.dat, IPDOS_Bi_SOC.dat
  SOC magnetization components:
    PDOS_Bi_SOC_MX.dat / _MY.dat / _MZ.dat (and same for IPDOS)

Figure style (matches your example):
  - Lines for the whole energy range
  - Fill ONLY for energies below Ef (E < 0 eV)
  - No fill above Ef
  - Dashed vertical line at E=0 (Fermi energy)

Examples
--------
1) No-SOC: total + p-orbital of each element (gives 1 + N elements curves)
   python vaspkit_dos_mpl_gnuplot.py --path . --kind PDOS --mode NOSOC \
       --elements Bi Sb Se Te --orbitals p --emin -6 --emax 2 \
       --ask-colors element --out pdos_p_nosoc.png

2) SOC charge PDOS:
   python vaspkit_dos_mpl_gnuplot.py --path . --kind PDOS --mode SOC \
       --elements Bi Sb Se Te --orbitals s p d --emin -6 --emax 2 \
       --ask-colors curve --out pdos_spd_soc.png

3) Generate GNUplot script + data instead of plotting with Matplotlib:
   python vaspkit_dos_mpl_gnuplot.py --path . --kind PDOS --mode SOC \
       --elements Bi Sb Se Te --orbitals p --emin -6 --emax 2 \
       --backend gnuplot --gnuplot-prefix mydos

   Then run:
       gnuplot mydos.gp
   (This produces mydos.png)

Notes
-----
- To get a correct "total" curve by summation, include all elements in --elements.
- If you do NOT want the summed total curve, add --no-total.
- If your energy is NOT E-Ef (rare for vaspkit), you can shift with --shift (eV).

"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Headless-safe matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def first_nonempty_line(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                return line.rstrip("\n")
    raise ValueError(f"Empty file: {path}")


def read_vaspkit_table(path: Path) -> pd.DataFrame:
    """
    VASPkit DOS tables look like:
      #Energy s py pz px dxy dyz dz2 dxz dx2-y2 tot
    """
    header = first_nonempty_line(path).strip()
    cols = header.replace("#", "").split()
    if len(cols) < 2:
        raise ValueError(f"Could not parse columns from header in {path}:\n{header}")

    df = pd.read_csv(
        path,
        sep=r"\s+",
        names=cols,
        skiprows=1,
        engine="python",
    )

    # convert to numeric
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[df.columns[0]])

    if df.columns[0] != "Energy":
        df = df.rename(columns={df.columns[0]: "Energy"})

    return df


def add_orbital_sums(df: pd.DataFrame) -> pd.DataFrame:
    """Add p and d totals if possible."""
    df = df.copy()

    if "p" not in df.columns and all(c in df.columns for c in ("px", "py", "pz")):
        df["p"] = df["px"] + df["py"] + df["pz"]

    d_parts = ["dxy", "dyz", "dz2", "dxz", "dx2-y2"]
    if "d" not in df.columns and any(c in df.columns for c in d_parts):
        cols = [c for c in d_parts if c in df.columns]
        df["d"] = df[cols].sum(axis=1)

    return df


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average; window=1 -> unchanged."""
    window = int(window)
    if window <= 1:
        return y
    if window % 2 == 0:
        window += 1
    pad = window // 2
    ypad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(ypad, kernel, mode="valid")


def parse_elements_from_files(folder: Path, kind: str, mode: str) -> List[str]:
    """
    Auto-detect element names from filenames in folder.

    Important detail (matches your folders):
      - For PDOS in SOC runs you often have: PDOS_Bi_SOC.dat
      - For IPDOS in SOC runs you may still have: IPDOS_Bi.dat (charge),
        plus IPDOS_Bi_SOC_MX/MY/MZ.dat (magnetization)

    So for mode="SOC" we accept either *_SOC.dat OR the plain *.dat as a fallback.
    """
    if mode == "NOSOC":
        pats = [re.compile(rf"^{kind}_(.+)\.dat$")]
    elif mode == "SOC":
        # Accept both SOC charge file and plain file (fallback used by some vaspkit outputs, esp. IPDOS).
        pats = [
            re.compile(rf"^{kind}_(.+)_SOC\.dat$"),
            re.compile(rf"^{kind}_(.+)\.dat$"),
        ]
    else:  # SOC_MX / SOC_MY / SOC_MZ
        comp = mode.split("_", 1)[1]
        pats = [re.compile(rf"^{kind}_(.+)_SOC_{comp}\.dat$")]

    elems: List[str] = []
    for f in folder.glob(f"{kind}_*.dat"):
        for pat in pats:
            m = pat.match(f.name)
            if m:
                elems.append(m.group(1))
                break
    return sorted(set(elems))


def resolve_file(folder: Path, kind: str, element: str, mode: str) -> Path:
    """
    Pick the correct filename for the chosen mode.
    """
    if mode == "NOSOC":
        fname = f"{kind}_{element}.dat"
    elif mode == "SOC":
        fname = f"{kind}_{element}_SOC.dat"
    elif mode in ("SOC_MX", "SOC_MY", "SOC_MZ"):
        comp = mode.split("_", 1)[1]
        fname = f"{kind}_{element}_SOC_{comp}.dat"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    path = folder / fname
    if path.exists():
        return path

    # Helpful fallback: if SOC charge file isn't present, try NOSOC name (some users keep only one set)
    if mode == "SOC":
        fallback = folder / f"{kind}_{element}.dat"
        if fallback.exists():
            return fallback

    raise FileNotFoundError(f"Cannot find required file: {path}")


def energy_align(base_E: np.ndarray, E: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Ensure y is on base_E grid (interpolate if needed).
    """
    if len(E) == len(base_E) and np.allclose(E, base_E, atol=1e-10, rtol=1e-10):
        return y
    return np.interp(base_E, E, y)


def parse_color_string(s: str) -> Tuple[str, str]:
    """
    Parse mapping like "Bi=#00aaff" or "Bi-p-orbital=red"
    """
    if "=" not in s:
        raise ValueError(f"Color must be KEY=VALUE, got: {s}")
    k, v = s.split("=", 1)
    return k.strip(), v.strip()


def get_default_palette(n: int) -> List[str]:
    # Matplotlib default cycle
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not cycle:
        cycle = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]
    # repeat if needed
    out = []
    for i in range(n):
        out.append(cycle[i % len(cycle)])
    return out


def build_curves(
    folder: Path,
    kind: str,
    mode: str,
    elements: List[str],
    orbitals: List[str],
    smooth_window: int,
    shift: float,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Returns:
      E (energy grid),
      curves dict: label -> y(E)
    """
    curves: Dict[str, np.ndarray] = {}

    # Read each element file
    element_data: Dict[str, pd.DataFrame] = {}
    for el in elements:
        fpath = resolve_file(folder, kind, el, mode)
        df = add_orbital_sums(read_vaspkit_table(fpath))

        # shift energy if requested
        if shift:
            df["Energy"] = df["Energy"] + float(shift)

        element_data[el] = df

    # Choose base grid from first element
    base_el = elements[0]
    base_E = element_data[base_el]["Energy"].to_numpy(dtype=float)

    # Build selected orbital curves per element
    for el in elements:
        df = element_data[el]
        E = df["Energy"].to_numpy(dtype=float)

        for orb in orbitals:
            if orb.lower() == "all":
                # Add all columns except Energy
                for col in df.columns:
                    if col == "Energy":
                        continue
                    label = f"{el}-{col}-orbital"
                    y = df[col].to_numpy(dtype=float)
                    y = energy_align(base_E, E, y)
                    if smooth_window > 1:
                        y = smooth(y, smooth_window)
                    curves[label] = y
                continue

            col = orb
            if col not in df.columns:
                raise KeyError(
                    f"Orbital '{orb}' not found in {kind}_{el}* file columns.\n"
                    f"Available columns: {list(df.columns)}"
                )

            label = f"{el}-{orb}-orbital"
            y = df[col].to_numpy(dtype=float)
            y = energy_align(base_E, E, y)
            if smooth_window > 1:
                y = smooth(y, smooth_window)
            curves[label] = y

    return base_E, curves


def sum_total(E: np.ndarray, curves: Dict[str, np.ndarray], elements: List[str]) -> np.ndarray:
    """
    Build total curve as sum of *element tot* if present in curves.
    If user selected orbitals without tot, we still try to rebuild total from element tot
    by reading them separately in main (preferred). Here we only sum tot curves already present.
    """
    tot = np.zeros_like(E, dtype=float)
    found = False
    for el in elements:
        key = f"{el}-tot-orbital"
        if key in curves:
            tot += curves[key]
            found = True
    if not found:
        # no tot in curves: return zeros; caller can handle or compute total separately if desired
        return tot
    return tot


def plot_matplotlib(
    E: np.ndarray,
    curves: Dict[str, np.ndarray],
    out_png: Path,
    emin: Optional[float],
    emax: Optional[float],
    title: str,
    ylabel: str,
    total_curve: Optional[np.ndarray],
    total_label: str,
    colors: Dict[str, str],
    fill_alpha: float,
    line_width: float,
    total_line_width: float,
    dpi: int,
):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    # Plot total (black) first so fills from others appear on top
    if total_curve is not None:
        ax.plot(E, total_curve, color=colors.get(total_label, "black"), lw=total_line_width, label=total_label)
        # Fill below Ef only (optional). Keep subtle by using low alpha.
        ax.fill_between(E, total_curve, 0.0, where=(E <= 0.0), interpolate=True,
                        color=colors.get(total_label, "black"), alpha=min(fill_alpha, 0.20), linewidth=0)

    # Plot each curve
    for label, y in curves.items():
        c = colors.get(label, None)
        ax.plot(E, y, lw=line_width, label=label, color=c)
        # Fill only below Ef:
        ax.fill_between(E, y, 0.0, where=(E <= 0.0), interpolate=True,
                        color=c, alpha=fill_alpha, linewidth=0)

    # Fermi level
    ax.axvline(0.0, color="k", ls="--", lw=1.0)
    ax.text(0.02, 0.95, "Fermi energy", transform=ax.transAxes, rotation=90,
            va="top", ha="left", fontsize=9)

    if emin is not None or emax is not None:
        xmin = emin if emin is not None else float(np.min(E))
        xmax = emax if emax is not None else float(np.max(E))
        ax.set_xlim(xmin, xmax)

    ax.set_xlabel("Energy (eV)  (E - Ef)")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    # Tidy styling for papers
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_gnuplot(
    E: np.ndarray,
    curves: Dict[str, np.ndarray],
    prefix: Path,
    emin: Optional[float],
    emax: Optional[float],
    title: str,
    ylabel: str,
    total_curve: Optional[np.ndarray],
    total_label: str,
    colors: Dict[str, str],
    fill_alpha: float,
    line_width: float,
    total_line_width: float,
    png_width: int,
    png_height: int,
):
    """
    Create:
      prefix.dat  : data (Energy + columns for each curve + optional total)
      prefix.gp   : gnuplot script to generate prefix.png

    Fill below Ef is done with a conditional: ($1<=0 ? y : 1/0)
    """
    prefix = prefix.with_suffix("")  # drop any extension
    data_path = prefix.with_suffix(".dat")
    gp_path = prefix.with_suffix(".gp")
    png_path = prefix.with_suffix(".png")

    labels: List[str] = []
    arrays: List[np.ndarray] = []

    if total_curve is not None:
        labels.append(total_label)
        arrays.append(total_curve)

    for label, y in curves.items():
        labels.append(label)
        arrays.append(y)

    # Write data file with header
    mat = np.column_stack([E] + arrays)
    header = "Energy " + " ".join([re.sub(r"\s+", "_", lab) for lab in labels])
    np.savetxt(data_path, mat, header=header, comments="")

    # Gnuplot script
    def rgb(c: str) -> str:
        # gnuplot wants rgb "#RRGGBB" or named colors; we pass through.
        return c

    def col_index(i: int) -> int:
        # In gnuplot, column 1 is Energy, column 2 is first curve
        return 2 + i

    plot_parts = []
    for i, lab in enumerate(labels):
        c = colors.get(lab, "black" if lab == total_label else "blue")
        lw = total_line_width if lab == total_label else line_width
        col = col_index(i)

        # Fill below Ef only
        # Use transparent solid fill
        fill = (
            f"'{data_path.name}' using 1:($1<=0?${col}:1/0) "
            f"with filledcurves x1 fs transparent solid {fill_alpha:.3f} "
            f"lc rgb '{rgb(c)}' notitle"
        )
        line = (
            f"'' using 1:{col} with lines lw {lw:.2f} "
            f"lc rgb '{rgb(c)}' title '{lab}'"
        )
        plot_parts.append(fill)
        plot_parts.append(line)

    xrange_cmd = ""
    if emin is not None or emax is not None:
        xmin = emin if emin is not None else "*"
        xmax = emax if emax is not None else "*"
        xrange_cmd = f"set xrange [{xmin}:{xmax}]\n"

    plot_cmd = ", \\\n  ".join(plot_parts)

    gp = f"""set terminal pngcairo size {png_width},{png_height} enhanced font "Arial,12"
set output "{png_path.name}"

set xlabel "Energy (eV)  (E - Ef)"
set ylabel "{ylabel}"
set title "{title}"

# Fermi level at 0 eV
set arrow 1 from 0, graph 0 to 0, graph 1 nohead dt 2 lw 1 lc rgb "black"
set label 1 "Fermi energy" at graph 0.03, graph 0.95 rotate by 90

set key top right
set tics in
set border linewidth 1
{xrange_cmd}
plot \\
  {plot_cmd}
"""
    gp_path.write_text(gp)
    print(f"[OK] Wrote gnuplot data:  {data_path}")
    print(f"[OK] Wrote gnuplot script:{gp_path}")
    print(f"     Run: gnuplot {gp_path.name}  -> produces {png_path.name}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Paper-style DOS plotter for vaspkit PDOS/IPDOS (PNG via matplotlib or gnuplot script).")
    ap.add_argument("--path", type=str, default=".", help="Folder containing PDOS_*.dat / IPDOS_*.dat")
    ap.add_argument("--kind", type=str, choices=["PDOS", "IPDOS"], default="PDOS", help="PDOS (projected) or IPDOS (integrated)")
    ap.add_argument("--mode", type=str, choices=["NOSOC", "SOC", "SOC_MX", "SOC_MY", "SOC_MZ"], default="NOSOC",
                    help="Choose which files to read")
    ap.add_argument("--elements", nargs="*", default=None, help="Elements list (e.g. Bi Sb Se Te). If omitted: auto-detect.")
    ap.add_argument("--orbitals", nargs="+", default=["p"], help="Orbitals to plot: e.g. p, s, d, tot, px py pz ...  Use 'all' for all columns.")
    ap.add_argument("--no-total", action="store_true", help="Do not plot summed total curve.")
    ap.add_argument("--include-element-tot", action="store_true",
                    help="Also include each element's tot curve (in addition to selected orbitals).")
    ap.add_argument("--emin", type=float, default=None, help="Min energy to display (eV)")
    ap.add_argument("--emax", type=float, default=None, help="Max energy to display (eV)")
    ap.add_argument("--smooth", type=int, default=1, help="Moving average smoothing window (odd is best). 1 = off.")
    ap.add_argument("--shift", type=float, default=0.0, help="Shift energy axis by +shift (eV). Use 0 for E-Ef data.")
    ap.add_argument("--fill-alpha", type=float, default=0.35, help="Fill transparency below Ef (0..1)")
    ap.add_argument("--lw", type=float, default=1.2, help="Line width for element/orbital curves")
    ap.add_argument("--lw-total", type=float, default=1.4, help="Line width for total curve")
    ap.add_argument("--dpi", type=int, default=600, help="PNG dpi (matplotlib backend)")
    ap.add_argument("--out", type=str, default="dos.png", help="Output PNG (matplotlib backend)")
    ap.add_argument("--title", type=str, default="", help="Plot title (optional)")

    ap.add_argument("--backend", choices=["mpl", "gnuplot"], default="mpl",
                    help="mpl: render PNG with matplotlib; gnuplot: write .dat + .gp (and you run gnuplot)")
    ap.add_argument("--gnuplot-prefix", type=str, default="dos_plot", help="Prefix for gnuplot outputs (without extension)")
    ap.add_argument("--png-size", type=str, default="900x520", help="Gnuplot PNG size like 900x520")

    ap.add_argument("--ask-colors", choices=["none", "element", "curve"], default="none",
                    help="Prompt for colors at runtime (useful if you want to choose interactively).")
    ap.add_argument("--color", action="append", default=[],
                    help="Color override mapping: KEY=VALUE. KEY is element (element mode) or curve label (curve mode). Can repeat.")

    args = ap.parse_args(argv)

    folder = Path(args.path).expanduser().resolve()
    if not folder.exists():
        print(f"[ERROR] Folder not found: {folder}", file=sys.stderr)
        return 2

    kind = args.kind
    mode = args.mode

    elements = args.elements
    if not elements:
        elements = parse_elements_from_files(folder, kind=kind, mode=mode)
        if not elements:
            print(f"[ERROR] Could not auto-detect elements for {kind}, {mode} in {folder}", file=sys.stderr)
            return 2

    orbitals = list(args.orbitals)

    # Optionally include element tot curves
    if args.include_element_tot and "tot" not in orbitals:
        orbitals = orbitals + ["tot"]

    # Build curves
    E, curves = build_curves(
        folder=folder,
        kind=kind,
        mode=mode,
        elements=elements,
        orbitals=orbitals,
        smooth_window=int(args.smooth),
        shift=float(args.shift),
    )

    # Total curve: sum of element tot (preferred) by reading tot directly for each element
    total_curve = None
    if not args.no_total:
        # Ensure we have each element tot available: if not already in curves, read it quickly
        tot_curves = []
        for el in elements:
            fpath = resolve_file(folder, kind, el, mode)
            df = add_orbital_sums(read_vaspkit_table(fpath))
            if args.shift:
                df["Energy"] = df["Energy"] + float(args.shift)
            if "tot" not in df.columns:
                continue
            y = df["tot"].to_numpy(dtype=float)
            y = energy_align(E, df["Energy"].to_numpy(dtype=float), y)
            if int(args.smooth) > 1:
                y = smooth(y, int(args.smooth))
            tot_curves.append(y)
        if tot_curves:
            total_curve = np.sum(np.vstack(tot_curves), axis=0)

    # Labels and y-axis title
    ylabel = "DOS (states/eV)" if kind == "PDOS" else "Integrated DOS (states)"
    if mode in ("SOC_MX", "SOC_MY", "SOC_MZ"):
        ylabel = "Magnetization DOS (states/eV)" if kind == "PDOS" else "Integrated magnetization (states)"

    total_label = "total"

    # -------- Colors ----------
    # Build default palette for curves (not including total)
    curve_labels = list(curves.keys())
    palette = get_default_palette(len(curve_labels))

    color_map: Dict[str, str] = {}

    # Apply user overrides
    overrides: Dict[str, str] = {}
    for s in args.color:
        k, v = parse_color_string(s)
        overrides[k] = v

    if args.ask_colors == "element":
        # one color per element, reused for all curves of that element
        default_el_colors = get_default_palette(len(elements))
        for i, el in enumerate(elements):
            key = el
            default = overrides.get(key, default_el_colors[i])
            if sys.stdin.isatty():
                resp = input(f"Color for {el} [default {default}]: ").strip()
                chosen = resp if resp else default
            else:
                chosen = default
            color_map[key] = chosen

        # assign curve colors from element prefix
        for lab in curve_labels:
            el = lab.split("-", 1)[0]
            color_map[lab] = overrides.get(lab, color_map.get(el, None))

    elif args.ask_colors == "curve":
        # one color per curve label
        for i, lab in enumerate(curve_labels):
            default = overrides.get(lab, palette[i])
            if sys.stdin.isatty():
                resp = input(f"Color for {lab} [default {default}]: ").strip()
                chosen = resp if resp else default
            else:
                chosen = default
            color_map[lab] = chosen

    else:
        # no prompts: assign defaults + apply overrides
        for i, lab in enumerate(curve_labels):
            color_map[lab] = overrides.get(lab, palette[i])

    # total curve color
    color_map[total_label] = overrides.get(total_label, "black")

    # ---------- Output ----------
    if args.backend == "mpl":
        out_png = Path(args.out).expanduser().resolve()
        plot_matplotlib(
            E=E,
            curves=curves,
            out_png=out_png,
            emin=args.emin,
            emax=args.emax,
            title=args.title,
            ylabel=ylabel,
            total_curve=total_curve,
            total_label=total_label,
            colors=color_map,
            fill_alpha=float(args.fill_alpha),
            line_width=float(args.lw),
            total_line_width=float(args.lw_total),
            dpi=int(args.dpi),
        )
        print(f"[OK] Wrote PNG: {out_png}")

    else:
        # gnuplot outputs
        try:
            w, h = args.png_size.lower().split("x")
            w, h = int(w), int(h)
        except Exception:
            w, h = 900, 520

        prefix = Path(args.gnuplot_prefix)
        write_gnuplot(
            E=E,
            curves=curves,
            prefix=prefix,
            emin=args.emin,
            emax=args.emax,
            title=args.title,
            ylabel=ylabel,
            total_curve=total_curve,
            total_label=total_label,
            colors={k: v for k, v in color_map.items() if v is not None},
            fill_alpha=float(args.fill_alpha),
            line_width=float(args.lw),
            total_line_width=float(args.lw_total),
            png_width=w,
            png_height=h,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

