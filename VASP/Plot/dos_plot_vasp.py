#!/usr/bin/env python3
"""
Interactive DOS/PDOS plotting for VASP / VASPKIT outputs (non-SOC example supported).

Expected (VASPKIT-style) files in the working directory:
  - PDOS_*.dat   (projected DOS per element; columns include Energy ... tot)
  - IPDOS_*.dat  (integrated projected DOS; optional)
  - DOSCAR       (optional; total DOS from VASP)
  - FERMI_ENERGY or FERMI_ENERGY.in (optional; a single numeric value)

Run:
  python3 dos_interactive.py
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RangeSlider, Slider, RadioButtons, CheckButtons


@dataclass
class DosData:
    label: str
    energy: np.ndarray
    cols: Dict[str, np.ndarray]
    kind: str  # 'PDOS', 'IPDOS', 'TDOS'


def _first_float_in_text(text: str) -> Optional[float]:
    m = re.search(r'([-+]?\d+\.\d+(?:[Ee][-+]?\d+)?|[-+]?\d+(?:[Ee][-+]?\d+)?)', text)
    return float(m.group(1)) if m else None


def read_fermi_energy() -> Tuple[Optional[float], Optional[str]]:
    """Return (Ef, path) if found, else (None, None)."""
    for fn in ("FERMI_ENERGY", "FERMI_ENERGY.in"):
        if os.path.isfile(fn):
            with open(fn, "r", errors="ignore") as f:
                val = _first_float_in_text(f.read())
            if val is not None:
                return val, fn

    # OUTCAR fallback
    if os.path.isfile("OUTCAR"):
        with open("OUTCAR", "r", errors="ignore") as f:
            for line in f:
                if "E-fermi" in line:
                    val = _first_float_in_text(line)
                    if val is not None:
                        return val, "OUTCAR"
    return None, None


def read_vaspkit_dat(filepath: str, kind: str, label: Optional[str] = None) -> DosData:
    """Read VASPKIT PDOS/IPDOS .dat (whitespace columns; header starts with '#')."""
    if label is None:
        base = os.path.basename(filepath)
        m = re.match(r"^[PI]PDOS_(.+)\.dat$", base)
        label = m.group(1) if m else os.path.splitext(base)[0]

    header_tokens: Optional[List[str]] = None
    with open(filepath, "r", errors="ignore") as f:
        for line in f:
            if line.strip().startswith("#") and "Energy" in line:
                header_tokens = line.strip().lstrip("#").split()
                break

    data = np.loadtxt(filepath, comments="#")
    if data.ndim == 1:
        data = data[None, :]
    ncol = data.shape[1]

    if header_tokens and len(header_tokens) == ncol:
        names = header_tokens
    else:
        names = ["Energy"] + [f"col{i}" for i in range(1, ncol)]

    cols: Dict[str, np.ndarray] = {names[i]: data[:, i] for i in range(ncol)}
    energy = cols.get("Energy", data[:, 0])
    return DosData(label=label, energy=energy, cols=cols, kind=kind)


def read_doscar() -> Optional[DosData]:
    """Read VASP DOSCAR (TDOS only). Supports non-spin and spin-polarized."""
    if not os.path.isfile("DOSCAR"):
        return None

    with open("DOSCAR", "r", errors="ignore") as f:
        lines = f.readlines()

    if len(lines) < 7:
        return None

    meta = lines[5].split()  # Emax Emin NEDOS Ef ...
    if len(meta) < 4:
        return None
    try:
        nedos = int(float(meta[2]))
        ef = float(meta[3])
    except ValueError:
        return None

    block = lines[6:6 + nedos]
    arr = np.array([[float(x) for x in ln.split()] for ln in block if ln.strip()])

    energy = arr[:, 0]
    cols: Dict[str, np.ndarray] = {"Energy": energy, "Ef_DOSCAR": np.full_like(energy, ef)}
    if arr.shape[1] == 3:
        cols["dos"] = arr[:, 1]
        cols["idos"] = arr[:, 2]
    elif arr.shape[1] >= 5:
        cols["dos_up"] = arr[:, 1]
        cols["dos_dn"] = arr[:, 2]
        cols["idos_up"] = arr[:, 3]
        cols["idos_dn"] = arr[:, 4]
        cols["dos"] = arr[:, 1] + arr[:, 2]
        cols["idos"] = arr[:, 3] + arr[:, 4]
    else:
        return None

    return DosData(label="TDOS(DOSCAR)", energy=energy, cols=cols, kind="TDOS")


def extract_quantity(dos: DosData, quantity: str) -> np.ndarray:
    """Return a 1D array for a selected orbital aggregate."""
    c = dos.cols
    e = dos.energy
    z = np.zeros_like(e)

    if quantity == "tot":
        if "tot" in c:
            return c["tot"]
        if "dos" in c:
            return c["dos"]
        out = z.copy()
        for k, v in c.items():
            if k != "Energy":
                out += v
        return out

    if quantity == "s":
        return c.get("s", z)

    if quantity == "p":
        out = z.copy()
        for k in ("px", "py", "pz"):
            if k in c:
                out += c[k]
        if np.allclose(out, 0.0):
            for k, v in c.items():
                if k.startswith("p") and k not in ("px", "py", "pz"):
                    out += v
        return out

    if quantity == "d":
        out = z.copy()
        for k in ("dxy", "dyz", "dz2", "dxz", "dx2-y2"):
            if k in c:
                out += c[k]
        if np.allclose(out, 0.0):
            for k, v in c.items():
                if k.startswith("d") and k not in ("dxy", "dyz", "dz2", "dxz", "dx2-y2"):
                    out += v
        return out

    if quantity in c:
        return c[quantity]

    raise ValueError(f"Unknown quantity: {quantity}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive DOS plotter for VASPKIT/VASP outputs.")
    parser.add_argument("--pdos", default="PDOS_*.dat", help="Glob pattern for VASPKIT PDOS files.")
    parser.add_argument("--ipdos", default="IPDOS_*.dat", help="Glob pattern for VASPKIT integrated PDOS files.")
    parser.add_argument("--no-doscar", action="store_true", help="Do not read DOSCAR even if present.")
    args = parser.parse_args()

    ef, ef_src = read_fermi_energy()

    pdos_files = sorted(glob.glob(args.pdos))
    ipdos_files = sorted(glob.glob(args.ipdos))

    pdos_list: List[DosData] = [read_vaspkit_dat(f, kind="PDOS") for f in pdos_files]
    ipdos_map: Dict[str, DosData] = {read_vaspkit_dat(f, kind="IPDOS").label: read_vaspkit_dat(f, kind="IPDOS") for f in ipdos_files}

    tdos = None if args.no_doscar else read_doscar()

    if not pdos_list and not tdos:
        raise SystemExit("No PDOS_*.dat (or DOSCAR) found in the current folder.")

    labels = [d.label for d in pdos_list]
    has_ipdos = any(lbl in ipdos_map for lbl in labels)

    ref_energy = (pdos_list[0].energy if pdos_list else tdos.energy)
    emin0, emax0 = float(np.min(ref_energy)), float(np.max(ref_energy))

    fig, (ax_dos, ax_idos) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 7),
        gridspec_kw={"height_ratios": [3, 2]}
    )
    plt.subplots_adjust(left=0.28, bottom=0.28, hspace=0.05)

    ax_dos.set_ylabel("DOS (states/eV)")
    ax_idos.set_ylabel("Integrated DOS")
    ax_idos.set_xlabel("Energy (eV)")
    ax_dos.axvline(0.0, lw=1.0, ls="--")  # reference line (often Ef=0)

    quantity_options = ["tot", "s", "p", "d"]
    quantity = "tot"

    ref_modes = ["as-is", "E-Ef", "E+Ef"]
    ref_mode = "as-is"

    def energy_shift(mode: str) -> float:
        if ef is None:
            return 0.0
        if mode == "E-Ef":
            return -ef
        if mode == "E+Ef":
            return +ef
        return 0.0

    lines_dos = {}
    lines_idos = {}

    for d in pdos_list:
        x = d.energy + energy_shift(ref_mode)
        y = extract_quantity(d, quantity)
        (ln,) = ax_dos.plot(x, y, label=d.label)
        lines_dos[d.label] = ln

        if d.label in ipdos_map:
            idat = ipdos_map[d.label]
            xi = idat.energy + energy_shift(ref_mode)
            yi = extract_quantity(idat, quantity)
            (lni,) = ax_idos.plot(xi, yi, label=d.label)
            lines_idos[d.label] = lni

    if tdos is not None:
        xt = tdos.energy + energy_shift(ref_mode)
        yt = extract_quantity(tdos, "dos")
        ax_dos.plot(xt, yt, lw=1.5, label=tdos.label)

    ax_dos.legend(loc="upper right", frameon=False)

    ax_rng = fig.add_axes([0.28, 0.16, 0.65, 0.03])
    rng = RangeSlider(ax_rng, "E-window", emin0, emax0, valinit=(emin0, emax0))

    ax_cur = fig.add_axes([0.28, 0.11, 0.65, 0.03])
    cur = Slider(ax_cur, "E-cursor", emin0, emax0, valinit=0.0)

    ax_q = fig.add_axes([0.03, 0.58, 0.20, 0.25])
    rb_q = RadioButtons(ax_q, quantity_options, active=0)
    ax_q.set_title("Quantity", fontsize=10)

    ax_r = fig.add_axes([0.03, 0.38, 0.20, 0.15])
    rb_r = RadioButtons(ax_r, ref_modes, active=0)
    ax_r.set_title("Energy axis", fontsize=10)

    ax_cb = fig.add_axes([0.03, 0.12, 0.20, 0.22])
    states = [True] * len(labels)
    cb = CheckButtons(ax_cb, labels, states)
    ax_cb.set_title("Show/Hide", fontsize=10)

    vline = ax_dos.axvline(cur.val, lw=1.0, ls=":")
    readout = ax_dos.text(
        0.02, 0.98, "", transform=ax_dos.transAxes,
        va="top", ha="left", fontsize=9
    )

    def update_readout(xval: float) -> None:
        parts = [f"E = {xval: .3f} eV"]
        total = 0.0
        for lbl, ln in lines_dos.items():
            if not ln.get_visible():
                continue
            xd = ln.get_xdata()
            yd = ln.get_ydata()
            yv = float(np.interp(xval, xd, yd))
            total += yv
            parts.append(f"{lbl}: {yv: .4f}")
        parts.append(f"Sum: {total: .4f}")
        if ef is not None:
            parts.append(f"Ef={ef:.6f} (from {ef_src})")
        readout.set_text("\n".join(parts))

    def rescale_y() -> None:
        y_max = 0.0
        for ln in lines_dos.values():
            if ln.get_visible():
                y_max = max(y_max, float(np.nanmax(ln.get_ydata())))
        if y_max <= 0:
            y_max = 1.0
        ax_dos.set_ylim(0, 1.05 * y_max)

        if has_ipdos:
            yi_max = 0.0
            for ln in lines_idos.values():
                if ln.get_visible():
                    yi_max = max(yi_max, float(np.nanmax(ln.get_ydata())))
            if yi_max <= 0:
                yi_max = 1.0
            ax_idos.set_ylim(0, 1.05 * yi_max)

    def apply_quantity(new_q: str) -> None:
        nonlocal quantity
        quantity = new_q
        shift = energy_shift(ref_mode)

        for d in pdos_list:
            ln = lines_dos[d.label]
            ln.set_xdata(d.energy + shift)
            ln.set_ydata(extract_quantity(d, quantity))

            if d.label in lines_idos:
                idat = ipdos_map[d.label]
                lni = lines_idos[d.label]
                lni.set_xdata(idat.energy + shift)
                lni.set_ydata(extract_quantity(idat, quantity))

        rescale_y()
        vline.set_xdata([cur.val, cur.val])
        update_readout(cur.val)
        fig.canvas.draw_idle()

    def apply_refmode(new_mode: str) -> None:
        nonlocal ref_mode
        ref_mode = new_mode
        apply_quantity(quantity)

    def on_range(val) -> None:
        lo, hi = rng.val
        ax_idos.set_xlim(lo, hi)
        if cur.val < lo:
            cur.set_val(lo)
        elif cur.val > hi:
            cur.set_val(hi)
        fig.canvas.draw_idle()

    def on_cursor(val) -> None:
        xval = float(val)
        vline.set_xdata([xval, xval])
        update_readout(xval)
        fig.canvas.draw_idle()

    def on_check(label: str) -> None:
        ln = lines_dos[label]
        ln.set_visible(not ln.get_visible())
        if label in lines_idos:
            lines_idos[label].set_visible(ln.get_visible())
        rescale_y()
        update_readout(cur.val)
        fig.canvas.draw_idle()

    rb_q.on_clicked(apply_quantity)
    rb_r.on_clicked(apply_refmode)
    rng.on_changed(on_range)
    cur.on_changed(on_cursor)
    cb.on_clicked(on_check)

    ax_idos.set_xlim(emin0, emax0)
    rescale_y()
    update_readout(cur.val)

    fig.suptitle("Interactive DOS / PDOS (VASPKIT / VASP)", fontsize=12)
    plt.show()


if __name__ == "__main__":
    main()

