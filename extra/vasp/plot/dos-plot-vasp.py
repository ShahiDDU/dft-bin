#!/usr/bin/env python3
"""vaspkit_dos_paperstyle_interactive_v3.py

Paper-style DOS plotting (like journal PDOS figures) from VASPkit .dat outputs.

✅ What you asked for (implemented)
---------------------------------
1) Works for BOTH:
   - **No SOC**  (files like PDOS_Bi.dat, IPDOS_Bi.dat)
   - **SOC (non-spin-polarized)** (files like PDOS_Bi_SOC.dat, IPDOS_Bi_SOC.dat)
     and optional magnetization components: *_SOC_MX/MY/MZ.dat

2) Energy axis is assumed to be **E - Ef** (as your VASPkit output already is).
   - A dashed vertical line is drawn at **E = 0 eV** (Fermi level).

3) **Fill ONLY below the Fermi level** (E <= 0):
   - Below Ef: filled area
   - Above Ef: lines only (no fill)

4) **Interactively ask colors** (terminal prompt):
   - If you run in a terminal, the script can ask for colors.
   - Two modes are supported:
       * per **element** (Bi/Sb/Se/Te)
       * per **curve** (Bi-p-orbital, Sb-s-orbital, ...)
   - Press Enter to accept the suggested default.
   - You can also pass colors non-interactively with --color KEY=VALUE.

Supported input formats for colors:
  - Hex: #1f77b4
  - CSS names: red, blue, black, etc.
  - rgb/rgba strings

Typical examples
----------------
(No SOC PDOS, 5 curves example: total + Bi-p + Sb-p + Se-p + Te-p)
  python vaspkit_dos_paperstyle_interactive_v3.py \
    --path . --kind PDOS --mode NOSOC \
    --elements Bi Sb Se Te --orbitals p \
    --emin -6 --emax 2 --smooth 5 --ask-colors element \
    --out pdos_nosoc_p.html

(SOC non-spin-polarized charge PDOS)
  python vaspkit_dos_paperstyle_interactive_v3.py \
    --path . --kind PDOS --mode SOC \
    --elements Bi Sb Se Te --orbitals s p d \
    --emin -6 --emax 2 --smooth 5 --ask-colors element \
    --out pdos_soc_spd.html

(SOC magnetization PDOS along z)
  python vaspkit_dos_paperstyle_interactive_v3.py \
    --path . --kind PDOS --mode SOC_MZ \
    --elements Bi Sb Se Te --orbitals tot \
    --emin -6 --emax 2 --smooth 5 \
    --out pdos_soc_mz_tot.html

Static export (PDF/PNG/SVG) requires kaleido:
  pip install -U kaleido
  python vaspkit_dos_paperstyle_interactive_v3.py --path . --out fig.html --export fig.pdf
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.colors


@dataclass(frozen=True)
class FileKey:
    element: str          # e.g. Bi
    kind: str             # PDOS or IDOS
    mode: str             # NOSOC / SOC / SOC_MX / SOC_MY / SOC_MZ
    path: Path


@dataclass(frozen=True)
class Curve:
    element: str
    legend: str
    y: np.ndarray


MODE_ORDER = {"NOSOC": 0, "SOC": 1, "SOC_MX": 2, "SOC_MY": 3, "SOC_MZ": 4}


def parse_filename(path: Path) -> Optional[FileKey]:
    """Parse VASPkit file names like PDOS_Bi.dat, PDOS_Bi_SOC_MX.dat, IPDOS_Se_SOC.dat."""
    name = path.name
    if not name.endswith(".dat"):
        return None
    stem = name[:-4]

    if stem.startswith("PDOS_"):
        kind = "PDOS"
        rest = stem[len("PDOS_"):]
    elif stem.startswith("IPDOS_"):
        kind = "IDOS"
        rest = stem[len("IPDOS_"):]
    else:
        return None

    # rest patterns:
    #   Bi
    #   Bi_SOC
    #   Bi_SOC_MX
    m = re.match(r"^(?P<elem>.+?)(?:_SOC(?:_(?P<comp>MX|MY|MZ))?)?$", rest)
    if not m:
        elem = rest
        mode = "NOSOC"
    else:
        elem = m.group("elem")
        comp = m.group("comp")
        if "_SOC" not in rest:
            mode = "NOSOC"
        else:
            mode = "SOC" if comp is None else f"SOC_{comp}"

    return FileKey(element=elem, kind=kind, mode=mode, path=path)


def read_vaspkit_dat(path: Path) -> pd.DataFrame:
    """Read a VASPkit whitespace table with header in the first line."""
    header = ""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                header = line.strip()
                break
    if not header:
        raise ValueError(f"Empty file: {path}")

    cols = header.replace("#", "").split()
    if len(cols) < 2:
        raise ValueError(f"Could not parse header columns in {path}: {header}")

    df = pd.read_csv(path, sep=r"\s+", names=cols, skiprows=1, engine="python")

    # numeric conversion
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # normalize Energy column name
    df = df.dropna(subset=[df.columns[0]])
    if df.columns[0] != "Energy":
        df = df.rename(columns={df.columns[0]: "Energy"})

    # sort Energy ascending (robustness)
    df = df.sort_values("Energy").reset_index(drop=True)

    return df


def add_orbital_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add p and d groups if missing (px+py+pz and sum of d-components)."""
    df = df.copy()

    # p group
    if "p" not in df.columns and all(c in df.columns for c in ("px", "py", "pz")):
        df["p"] = df["px"] + df["py"] + df["pz"]

    # d group
    d_components = ["dxy", "dyz", "dz2", "dxz", "dx2-y2"]
    if "d" not in df.columns:
        cols = [c for c in d_components if c in df.columns]
        if cols:
            df["d"] = df[cols].sum(axis=1)

    return df


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    """Centered moving-average smoothing; window=1 -> no smoothing."""
    window = int(window)
    if window <= 1:
        return y
    if window % 2 == 0:
        window += 1
    pad = window // 2
    y_pad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(y_pad, kernel, mode="valid")


def discover_files(root: Path, recursive: bool) -> Dict[FileKey, pd.DataFrame]:
    patterns = ["PDOS_*.dat", "IPDOS_*.dat"]
    paths: List[Path] = []
    for pat in patterns:
        paths.extend(root.rglob(pat) if recursive else root.glob(pat))

    data: Dict[FileKey, pd.DataFrame] = {}
    for p in sorted(paths):
        key = parse_filename(p)
        if key is None:
            continue
        try:
            df = add_orbital_groups(read_vaspkit_dat(p))
            data[key] = df
        except Exception as exc:
            print(f"[WARN] Skip {p} ({exc})", file=sys.stderr)

    if not data:
        raise FileNotFoundError(f"No readable PDOS_*.dat / IPDOS_*.dat found under: {root}")
    return data


def choose_auto_mode(keys: Sequence[FileKey], kind: str) -> str:
    """Prefer SOC charge if present, otherwise NOSOC."""
    modes = sorted({k.mode for k in keys if k.kind == kind}, key=lambda m: MODE_ORDER.get(m, 99))
    if "SOC" in modes:
        return "SOC"
    if "NOSOC" in modes:
        return "NOSOC"
    return modes[0] if modes else "NOSOC"


def _below_fermi_segment(E: np.ndarray, y: np.ndarray, ef: float = 0.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return (E_fill, y_fill) for E<=ef, including an interpolated point at ef."""
    E = np.asarray(E, dtype=float)
    y = np.asarray(y, dtype=float)
    if E.size == 0:
        return None

    # if entirely above ef -> no fill segment
    if E[0] > ef:
        return None

    # entirely below ef -> whole curve
    if E[-1] <= ef:
        return E, y

    # Find first index with E > ef
    idx = int(np.searchsorted(E, ef, side="right"))

    # If ef exists exactly at idx-1
    if idx > 0 and np.isclose(E[idx - 1], ef, atol=1e-12, rtol=0.0):
        return E[:idx], y[:idx]

    # Otherwise ef lies between idx-1 and idx
    i1 = max(idx - 1, 0)
    i2 = min(idx, len(E) - 1)
    x1, x2 = float(E[i1]), float(E[i2])
    y1, y2 = float(y[i1]), float(y[i2])

    if np.isclose(x2, x1):
        y0 = y1
    else:
        y0 = y1 + (y2 - y1) * (ef - x1) / (x2 - x1)

    E_fill = np.concatenate([E[:idx], np.array([ef])])
    y_fill = np.concatenate([y[:idx], np.array([y0])])
    return E_fill, y_fill


def _parse_color_overrides(items: List[str]) -> Dict[str, str]:
    """Parse repeated --color KEY=VALUE into a dict."""
    out: Dict[str, str] = {}
    for it in items:
        if "=" not in it:
            raise ValueError(f"Invalid --color '{it}'. Use KEY=VALUE, e.g. Bi=#1f77b4")
        k, v = it.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k:
            raise ValueError(f"Invalid --color '{it}' (empty key)")
        if not v:
            raise ValueError(f"Invalid --color '{it}' (empty value)")
        out[k] = v
    return out


def _suggest_palette(n: int) -> List[str]:
    """Return n default colors (hex strings) using Plotly qualitative palette."""
    pal = list(plotly.colors.qualitative.Plotly)
    if n <= len(pal):
        return pal[:n]
    # repeat if needed
    return [pal[i % len(pal)] for i in range(n)]


def _maybe_prompt_element_colors(
    elements: List[str],
    ask_mode: str,
    overrides: Dict[str, str],
) -> Dict[str, str]:
    """Return mapping element->color. If ask_mode=='element', prompt in terminal."""
    defaults = _suggest_palette(len(elements))
    mapping: Dict[str, str] = {}

    interactive = sys.stdin.isatty()
    do_ask = interactive and (ask_mode == "element")

    for el, default in zip(elements, defaults):
        if el in overrides:
            mapping[el] = overrides[el]
            continue

        if do_ask:
            try:
                ans = input(f"Color for {el} [default {default}]: ").strip()
            except EOFError:
                ans = ""
            mapping[el] = ans if ans else default
        else:
            mapping[el] = default

    return mapping


def _maybe_prompt_curve_colors(
    curve_labels: List[str],
    ask_mode: str,
    overrides: Dict[str, str],
) -> Dict[str, str]:
    """Return mapping curve_label->color. If ask_mode=='curve', prompt in terminal."""
    defaults = _suggest_palette(len(curve_labels))
    mapping: Dict[str, str] = {}

    interactive = sys.stdin.isatty()
    do_ask = interactive and (ask_mode == "curve")

    for lab, default in zip(curve_labels, defaults):
        if lab in overrides:
            mapping[lab] = overrides[lab]
            continue

        if do_ask:
            try:
                ans = input(f"Color for {lab} [default {default}]: ").strip()
            except EOFError:
                ans = ""
            mapping[lab] = ans if ans else default
        else:
            mapping[lab] = default

    return mapping


def build_paper_style_figure(
    data: Dict[FileKey, pd.DataFrame],
    kind: str,
    mode: str,
    elements: Optional[List[str]],
    orbitals: List[str],
    emin: Optional[float],
    emax: Optional[float],
    smooth_window: int,
    fermi: float,
    fill_below_only: bool,
    fill_alpha: float,
    fill: bool,
    total_fill: bool,
    ask_colors: str,
    color_overrides: Dict[str, str],
    title: Optional[str],
) -> go.Figure:
    # Filter by kind & mode
    keys = [k for k in data.keys() if k.kind == kind and k.mode == mode]
    if not keys:
        available = sorted({(k.kind, k.mode) for k in data.keys()})
        raise ValueError(f"No files for kind={kind} mode={mode}. Available kind/mode: {available}")

    # Filter elements if requested
    if elements:
        keys = [k for k in keys if k.element in elements]
        if not keys:
            present = sorted({k.element for k in data.keys() if k.kind == kind and k.mode == mode})
            raise ValueError(f"No matching elements. Requested={elements}. Present={present}")

    keys = sorted(keys, key=lambda k: (k.element, str(k.path)))

    # Reference energy axis
    ref_df = data[keys[0]]
    E = ref_df["Energy"].to_numpy(dtype=float)

    # helper: get (smoothed) series and align grids
    def get_series(df: pd.DataFrame, col: str) -> Optional[np.ndarray]:
        if col not in df.columns:
            return None
        x = df["Energy"].to_numpy(dtype=float)
        y = df[col].to_numpy(dtype=float)
        if smooth_window > 1:
            y = smooth(y, smooth_window)
        if len(x) == len(E) and np.allclose(x, E, atol=1e-8, rtol=0):
            return y
        return np.interp(E, x, y)

    # Total DOS from sum of element 'tot'
    total = np.zeros_like(E)
    for k in keys:
        y_tot = get_series(data[k], "tot")
        if y_tot is not None:
            total += y_tot

    # Build element-orbital curves
    curves: List[Curve] = []
    for k in keys:
        df = data[k]
        for orb in orbitals:
            col = orb.lower()
            # try lower-case name first
            y = get_series(df, col)
            if y is None:
                # try as-is
                y = get_series(df, orb)
            if y is None:
                continue

            if col == "tot":
                legend = f"{k.element}-tot"
            else:
                legend = f"{k.element}-{col}-orbital"

            curves.append(Curve(element=k.element, legend=legend, y=y))

    # Color mapping
    # - ask_colors == 'element' -> prompt for each element
    # - ask_colors == 'curve'   -> prompt for each legend curve
    # - ask_colors == 'none'    -> use defaults
    curve_labels = []
    seen = set()
    for c in curves:
        if c.legend not in seen:
            curve_labels.append(c.legend)
            seen.add(c.legend)

    elements_in_plot = sorted({c.element for c in curves})

    element_color = {}
    curve_color = {}
    if ask_colors == "curve":
        curve_color = _maybe_prompt_curve_colors(
            curve_labels=curve_labels,
            ask_mode=ask_colors,
            overrides=color_overrides,
        )
    else:
        element_color = _maybe_prompt_element_colors(
            elements=elements_in_plot,
            ask_mode=ask_colors,
            overrides=color_overrides,
        )

    fig = go.Figure()

    # Legend group click toggles both fill+line together
    fig.update_layout(legend=dict(groupclick="togglegroup"))

    # --- TOTAL: grey fill below Ef + black line ---
    if fill and total_fill:
        if fill_below_only:
            seg = _below_fermi_segment(E, total, ef=fermi)
            if seg is not None:
                Ex, Yx = seg
                fig.add_trace(
                    go.Scatter(
                        x=Ex,
                        y=Yx,
                        mode="lines",
                        name="total",
                        showlegend=False,
                        legendgroup="total",
                        fill="tozeroy",
                        fillcolor="rgba(120,120,120,1.0)",
                        opacity=0.35,
                        line=dict(width=0),
                        hoverinfo="skip",
                    )
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=E,
                    y=total,
                    mode="lines",
                    name="total",
                    showlegend=False,
                    legendgroup="total",
                    fill="tozeroy",
                    fillcolor="rgba(120,120,120,1.0)",
                    opacity=0.35,
                    line=dict(width=0),
                    hoverinfo="skip",
                )
            )

    # --- Element fills (below Ef only) ---
    if fill:
        for c in curves:
            color = curve_color.get(c.legend) if curve_color else element_color.get(c.element, "#1f77b4")
            if fill_below_only:
                seg = _below_fermi_segment(E, c.y, ef=fermi)
                if seg is None:
                    continue
                Ex, Yx = seg
            else:
                Ex, Yx = E, c.y

            fig.add_trace(
                go.Scatter(
                    x=Ex,
                    y=Yx,
                    mode="lines",
                    name=c.legend,
                    showlegend=False,
                    legendgroup=c.legend,
                    fill="tozeroy",
                    fillcolor=color,
                    opacity=float(fill_alpha),
                    line=dict(width=0),
                    hoverinfo="skip",
                )
            )

    # --- Element lines (full range) ---
    for c in curves:
        color = curve_color.get(c.legend) if curve_color else element_color.get(c.element, "#1f77b4")
        fig.add_trace(
            go.Scatter(
                x=E,
                y=c.y,
                mode="lines",
                name=c.legend,
                legendgroup=c.legend,
                line=dict(color=color, width=1.6),
                hovertemplate=f"{c.legend}<br>E - Ef=%{{x:.3f}} eV<br>Value=%{{y:.6g}}<extra></extra>",
            )
        )

    # Total black outline last (on top) WITH legend entry
    fig.add_trace(
        go.Scatter(
            x=E,
            y=total,
            mode="lines",
            name="total",
            legendgroup="total",
            line=dict(color="black", width=2.2),
            hovertemplate="total<br>E - Ef=%{x:.3f} eV<br>Value=%{y:.6g}<extra></extra>",
        )
    )

    # Axis titles
    ytitle = "DOS" if kind == "PDOS" else "Integrated DOS"
    if mode in {"SOC_MX", "SOC_MY", "SOC_MZ"}:
        ytitle = "Magnetization DOS" if kind == "PDOS" else "Integrated magnetization"

    fig.update_layout(
        template="plotly_white",
        title=title if title else f"{kind} ({mode})",
        xaxis_title="Energy (eV)",
        yaxis_title=ytitle,
        hovermode="x unified",
        margin=dict(l=80, r=20, t=70, b=70),
    )

    # Fermi line at 0 eV (because your data is E-Ef) or user-specified fermi
    fig.add_vline(x=fermi, line_dash="dash", line_width=1)
    fig.add_annotation(
        x=fermi,
        y=1.02,
        xref="x",
        yref="paper",
        text="Fermi energy",
        showarrow=False,
        textangle=90,
        font=dict(size=12),
    )

    # x-range
    if emin is not None or emax is not None:
        xmin = float(np.nanmin(E)) if emin is None else float(emin)
        xmax = float(np.nanmax(E)) if emax is None else float(emax)
        fig.update_xaxes(range=[xmin, xmax])

    return fig


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Paper-style DOS plot from VASPkit PDOS_*.dat / IPDOS_*.dat (fill only below Ef)."
    )
    ap.add_argument("--path", type=str, default=".", help="Folder containing PDOS_*.dat / IPDOS_*.dat (default: .)")
    ap.add_argument("--recursive", action="store_true", help="Search subfolders recursively.")
    ap.add_argument("--kind", type=str, default="PDOS", choices=["PDOS", "IDOS"], help="Plot PDOS or IDOS (default: PDOS).")
    ap.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "NOSOC", "SOC", "SOC_MX", "SOC_MY", "SOC_MZ"],
        help="Which dataset to plot. 'auto' prefers SOC if present else NOSOC.",
    )
    ap.add_argument(
        "--elements",
        nargs="*",
        default=None,
        help="Elements to include, e.g. --elements Bi Sb Se Te (default: all present in that mode).",
    )
    ap.add_argument(
        "--orbitals",
        nargs="*",
        default=["s", "p", "d"],
        help="Orbitals/groups per element (columns in the VASPkit file). Typical: s p d. For '5 curves': use only p.",
    )
    ap.add_argument("--emin", type=float, default=None, help="x-axis min (eV).")
    ap.add_argument("--emax", type=float, default=None, help="x-axis max (eV).")
    ap.add_argument("--smooth", type=int, default=1, help="Smoothing window (moving average). 1 = no smoothing.")
    ap.add_argument("--fermi", type=float, default=0.0, help="Fermi energy on the x-axis (default 0 because E-Ef).")

    ap.add_argument(
        "--fill-below-only",
        action="store_true",
        help="Fill ONLY for E<=Ef (default behavior for paper-style valence fill).",
    )
    ap.add_argument(
        "--fill-all",
        action="store_true",
        help="Fill across the full energy range (overrides --fill-below-only).",
    )
    ap.add_argument("--fill-alpha", type=float, default=0.45, help="Opacity for colored fills (0..1).")
    ap.add_argument("--no-fill", action="store_true", help="Disable fill under curves.")
    ap.add_argument("--no-total-fill", action="store_true", help="Disable grey fill for the total curve.")

    ap.add_argument(
        "--ask-colors",
        type=str,
        default="auto",
        choices=["auto", "none", "element", "curve"],
        help=(
            "Ask colors interactively. "
            "'element' asks one color per element. "
            "'curve' asks one color per legend curve (e.g., Bi-p-orbital). "
            "'auto' asks only if running in a terminal."
        ),
    )
    ap.add_argument(
        "--color",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override colors (repeatable). Example: --color Bi=#1f77b4 --color Sb=red",
    )

    ap.add_argument("--title", type=str, default=None, help="Optional plot title.")
    ap.add_argument("--out", type=str, default="dos_paperstyle.html", help="Output interactive HTML filename.")
    ap.add_argument("--export", type=str, default=None, help="Optional static export: .png/.pdf/.svg (needs kaleido).")

    args = ap.parse_args(argv)

    root = Path(args.path).expanduser().resolve()
    if not root.exists():
        print(f"[ERROR] Path not found: {root}", file=sys.stderr)
        return 2

    data = discover_files(root, recursive=bool(args.recursive))

    mode = args.mode
    if mode == "auto":
        mode = choose_auto_mode(list(data.keys()), kind=args.kind)

    # Ask-colors mode
    ask = args.ask_colors
    if ask == "auto":
        ask = "element" if sys.stdin.isatty() else "none"

    try:
        color_overrides = _parse_color_overrides(list(args.color))
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    # Fill behavior
    # default: fill below only unless user requested fill-all
    fill_below_only = True
    if args.fill_all:
        fill_below_only = False
    elif args.fill_below_only:
        fill_below_only = True

    fig = build_paper_style_figure(
        data=data,
        kind=args.kind,
        mode=mode,
        elements=args.elements,
        orbitals=args.orbitals,
        emin=args.emin,
        emax=args.emax,
        smooth_window=int(args.smooth),
        fermi=float(args.fermi),
        fill_below_only=bool(fill_below_only),
        fill_alpha=float(args.fill_alpha),
        fill=not bool(args.no_fill),
        total_fill=not bool(args.no_total_fill),
        ask_colors=ask,
        color_overrides=color_overrides,
        title=args.title,
    )

    out_path = Path(args.out).expanduser().resolve()
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"[OK] Wrote interactive HTML: {out_path}")

    if args.export:
        export_path = Path(args.export).expanduser().resolve()
        try:
            fig.write_image(str(export_path))
            print(f"[OK] Exported static figure: {export_path}")
        except Exception as exc:
            print(
                "[WARN] Static export failed. Install kaleido for export:\n"
                "       pip install -U kaleido\n"
                f"       Error: {exc}",
                file=sys.stderr,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

