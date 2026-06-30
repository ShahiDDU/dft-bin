#!/usr/bin/env python3
"""
Interactive band plot (Non-SOC + SOC + SOC spin components) from VASPKIT PBAND files.

Expected in the working directory:
  - PBAND_*.dat
      Non-SOC:       PBAND_Bi.dat, PBAND_Te.dat, ...
      SOC:           PBAND_Bi_SOC.dat, ...
      SOC spin comps PBAND_Bi_SOC_SX.dat, ... (optional)
  - KLABELS (recommended) for x-ticks and labels
  - FERMI_ENERGY (recommended) for Ef
  - KLINES.dat (optional) for default energy window and vlines

Run:
  python3 band_interactive_soc_nonsoc.py
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RangeSlider, Slider, RadioButtons, CheckButtons


# -------------------- Data containers --------------------
@dataclass
class PBand:
    element: str
    mode: str                 # nonSOC, SOC, SOC_SX, SOC_SY, SOC_SZ
    columns: List[str]        # ["K-Path","Energy", ... orbitals ...]
    e: np.ndarray             # (nbands, nkpts)
    w: Dict[str, np.ndarray]  # orbital -> (nbands, nkpts)


# -------------------- Small utilities --------------------
def _first_float(text: str) -> Optional[float]:
    m = re.search(r'([-+]?\d+\.\d+(?:[Ee][-+]?\d+)?|[-+]?\d+(?:[Ee][-+]?\d+)?)', text)
    return float(m.group(1)) if m else None


def read_fermi_energy() -> Optional[float]:
    for fn in ("FERMI_ENERGY", "FERMI_ENERGY.in"):
        if os.path.isfile(fn):
            with open(fn, "r", errors="ignore") as f:
                v = _first_float(f.read())
            if v is not None:
                return v
    if os.path.isfile("OUTCAR"):
        with open("OUTCAR", "r", errors="ignore") as f:
            for line in f:
                if "E-fermi" in line:
                    v = _first_float(line)
                    if v is not None:
                        return v
    return None


def pretty_label(lbl: str) -> str:
    return r"$\Gamma$" if lbl.strip().upper() == "GAMMA" else lbl.strip()


def read_klabels(path: str = "KLABELS") -> Tuple[List[float], List[str]]:
    if not os.path.isfile(path):
        return [], []
    xs: List[float] = []
    labs: List[str] = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if (not line) or line.startswith("K-Label") or line.startswith("*"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                labs.append(pretty_label(parts[0]))
                xs.append(float(parts[1]))
    return xs, labs


def read_klines(path: str = "KLINES.dat") -> Tuple[List[float], Optional[Tuple[float, float]]]:
    """
    KLINES.dat typically includes vertical lines and an energy window.
    We use it to infer default y-limits and extra vlines if KLABELS is absent.
    """
    if not os.path.isfile(path):
        return [], None
    arr = np.loadtxt(path, comments="#")
    if arr.ndim != 2 or arr.shape[1] < 2:
        return [], None
    xs = sorted(set(float(x) for x in arr[:, 0]))
    ymin, ymax = float(np.min(arr[:, 1])), float(np.max(arr[:, 1]))
    return xs, (ymin, ymax)


def parse_pband_filename(fname: str) -> Tuple[str, str]:
    """
    PBAND_Bi.dat           -> (Bi, nonSOC)
    PBAND_Bi_SOC.dat       -> (Bi, SOC)
    PBAND_Bi_SOC_SX.dat    -> (Bi, SOC_SX)  (similarly SY/SZ)
    """
    m = re.match(r"PBAND_(.+)\.dat$", os.path.basename(fname))
    if not m:
        raise ValueError(f"Not a PBAND file: {fname}")
    core = m.group(1)

    if core.endswith("_SOC_SX"):
        return core[:-7], "SOC_SX"
    if core.endswith("_SOC_SY"):
        return core[:-7], "SOC_SY"
    if core.endswith("_SOC_SZ"):
        return core[:-7], "SOC_SZ"
    if core.endswith("_SOC"):
        return core[:-4], "SOC"
    return core, "nonSOC"


# -------------------- Robust PBAND reader --------------------
def read_pband(filepath: str) -> Tuple[np.ndarray, PBand]:
    """
    Parses both formats:
      (i) With '# NKPTS & NBANDS: ...' line
      (ii) Without it (common in *_SOC_SX/SY/SZ), using '# Band-Index' blocks

    Returns:
      k_ref : (nkpts,)
      PBand : energies and weights in (nbands, nkpts)
    """
    element, mode = parse_pband_filename(filepath)

    columns: Optional[List[str]] = None
    band_blocks: List[np.ndarray] = []
    current: List[List[float]] = []

    with open(filepath, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("#K-Path"):
                columns = line.lstrip("#").split()
                continue

            if line.strip().startswith("# Band-Index"):
                if current:
                    band_blocks.append(np.array(current, dtype=float))
                    current = []
                continue

            if line.startswith("#") or (not line.strip()):
                continue

            parts = line.split()
            try:
                nums = [float(x) for x in parts]
            except ValueError:
                continue
            current.append(nums)

    if current:
        band_blocks.append(np.array(current, dtype=float))

    if not band_blocks:
        raise ValueError(f"No numeric data found in {filepath}")

    ncol = band_blocks[0].shape[1]
    nkpts = band_blocks[0].shape[0]
    nbands = len(band_blocks)

    # Fallback column names if header is missing
    if columns is None or len(columns) != ncol:
        columns = ["K-Path", "Energy"] + [f"col{i}" for i in range(1, ncol - 1)]

    # Validate shapes
    for b in band_blocks:
        if b.shape != (nkpts, ncol):
            raise ValueError(f"Inconsistent block shapes in {filepath}")

    k_ref = band_blocks[0][:, 0].copy()
    e = np.stack([b[:, 1] for b in band_blocks], axis=0)

    w: Dict[str, np.ndarray] = {}
    for j, name in enumerate(columns[2:], start=2):
        w[name] = np.stack([b[:, j] for b in band_blocks], axis=0)

    return k_ref, PBand(element=element, mode=mode, columns=columns, e=e, w=w)


def grouped_orbital(pband: PBand, orb: str) -> np.ndarray:
    """Return (nbands, nkpts) for an orbital or grouped orbital (p, d)."""
    if orb in pband.w:
        return pband.w[orb]

    z = np.zeros_like(pband.e)

    if orb == "tot":
        if "tot" in pband.w:
            return pband.w["tot"]
        out = z.copy()
        for v in pband.w.values():
            out += v
        return out

    if orb == "p":
        out = z.copy()
        for k in ("px", "py", "pz"):
            if k in pband.w:
                out += pband.w[k]
        return out

    if orb == "d":
        out = z.copy()
        for k in ("dxy", "dyz", "dz2", "dxz", "dx2-y2"):
            if k in pband.w:
                out += pband.w[k]
        return out

    # Unknown orbital -> zeros (robust behaviour)
    return z


# -------------------- Main interactive UI --------------------
def main() -> None:
    files = sorted(glob.glob("PBAND_*.dat"))
    if not files:
        raise SystemExit("No PBAND_*.dat files found in the current directory.")

    # Load all PBAND files
    modes: Dict[str, Dict[str, PBand]] = {}
    k_by_mode: Dict[str, np.ndarray] = {}

    for f in files:
        k_ref, pb = read_pband(f)
        modes.setdefault(pb.mode, {})[pb.element] = pb
        # store a representative k grid per mode (first seen)
        k_by_mode.setdefault(pb.mode, k_ref)

    available_modes = [m for m in ["nonSOC", "SOC", "SOC_SX", "SOC_SY", "SOC_SZ"] if m in modes]
    if not available_modes:
        raise SystemExit("No recognized modes found (nonSOC/SOC/SOC_SX/SOC_SY/SOC_SZ).")

    ef = read_fermi_energy()
    kxs, klabs = read_klabels("KLABELS")
    kl_xs, kl_window = read_klines("KLINES.dat")

    # Reference band energies:
    # - nonSOC uses nonSOC reference
    # - SOC & SOC_* prefer SOC energies (higher precision) if present
    def get_band_reference(mode: str) -> Tuple[np.ndarray, np.ndarray]:
        if mode == "nonSOC":
            ref_el = sorted(modes["nonSOC"].keys())[0]
            k_ref = k_by_mode["nonSOC"]
            e_ref = modes["nonSOC"][ref_el].e
            return k_ref, e_ref

        # SOC family
        if "SOC" in modes:
            ref_el = sorted(modes["SOC"].keys())[0]
            k_ref = k_by_mode["SOC"]
            e_ref = modes["SOC"][ref_el].e
            return k_ref, e_ref

        # Fallback: use this mode itself
        ref_el = sorted(modes[mode].keys())[0]
        k_ref = k_by_mode[mode]
        e_ref = modes[mode][ref_el].e
        return k_ref, e_ref

    # Defaults
    current_mode = available_modes[0]
    current_element = sorted(modes[current_mode].keys())[0]
    energy_axis_shift = True if ef is not None else False

    k_ref, e_ref = get_band_reference(current_mode)
    e_plot0 = e_ref - (ef if (ef is not None and energy_axis_shift) else 0.0)

    # Default y window: prefer KLINES if available, else ±6 eV around 0 (or min/max)
    emin, emax = float(np.nanmin(e_plot0)), float(np.nanmax(e_plot0))
    if kl_window is not None:
        ylo0, yhi0 = kl_window
        # If plotting E-Ef, keep window; otherwise it is still acceptable as a default
    else:
        ylo0 = max(emin, -6.0)
        yhi0 = min(emax, +6.0)

    # Orbital list (auto from any file, plus grouped p/d)
    def orbital_options_for(mode: str, element: str) -> List[str]:
        pb = modes[mode][element]
        base = ["tot"]
        # include columns present
        for x in pb.columns[2:]:
            if x not in base:
                base.append(x)
        # include grouped orbitals (if meaningful)
        if any(o in pb.w for o in ("px", "py", "pz")) and "p" not in base:
            base.insert(2, "p")
        if any(o in pb.w for o in ("dxy", "dyz", "dz2", "dxz", "dx2-y2")) and "d" not in base:
            base.insert(2, "d")
        # keep a stable order preference
        prefer = ["tot", "s", "p", "px", "py", "pz", "d", "dxy", "dyz", "dz2", "dxz", "dx2-y2"]
        ordered = [o for o in prefer if o in base]
        ordered += [o for o in base if o not in ordered]
        return ordered

    current_orb = "tot"

    # -------------------- Figure --------------------
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    plt.subplots_adjust(left=0.33, bottom=0.26)

    ax.set_xlabel("k-path")
    ax.set_ylabel("Energy (eV)")
    ax.set_title("Band structure (VASPKIT PBAND) — Non-SOC / SOC / SOC spin projections")

    # High symmetry lines & ticks
    if kxs:
        for x in kxs:
            ax.axvline(x, lw=0.8, ls="--")
        ax.set_xticks(kxs)
        ax.set_xticklabels(klabs)
    elif kl_xs:
        for x in kl_xs:
            ax.axvline(x, lw=0.8, ls="--")

    fline = ax.axhline(0.0, lw=0.9, ls="--")
    fline.set_visible(energy_axis_shift)

    # Create band lines
    band_lines = []
    for ib in range(e_plot0.shape[0]):
        (ln,) = ax.plot(k_ref, e_plot0[ib, :], lw=0.8)
        band_lines.append(ln)

    scat = ax.scatter([], [], s=[], alpha=0.65)

    # -------------------- Widgets --------------------
    ax_rng = fig.add_axes([0.33, 0.16, 0.63, 0.03])
    rng = RangeSlider(ax_rng, "E-window", emin, emax, valinit=(ylo0, yhi0))

    ax_ms = fig.add_axes([0.33, 0.11, 0.63, 0.03])
    ms = Slider(ax_ms, "Fatband scale", 0.0, 900.0, valinit=260.0)

    # Mode selector
    ax_mode = fig.add_axes([0.03, 0.62, 0.26, 0.28])
    rb_mode = RadioButtons(ax_mode, available_modes, active=available_modes.index(current_mode))
    ax_mode.set_title("Mode", fontsize=10)

    # Element selector (we will auto-switch to a valid element when mode changes)
    all_elements = sorted(set(el for mm in modes.values() for el in mm.keys()))
    ax_el = fig.add_axes([0.03, 0.38, 0.26, 0.20])
    rb_el = RadioButtons(ax_el, all_elements, active=all_elements.index(current_element))
    ax_el.set_title("Element (weights)", fontsize=10)

    # Orbital selector (fixed list; if absent, weights become 0)
    orb_list = ["tot", "s", "p", "px", "py", "pz", "d", "dxy", "dyz", "dz2", "dxz", "dx2-y2"]
    ax_orb = fig.add_axes([0.03, 0.12, 0.26, 0.22])
    rb_orb = RadioButtons(ax_orb, orb_list, active=0)
    ax_orb.set_title("Orbital", fontsize=10)

    # Options
    ax_cb = fig.add_axes([0.33, 0.03, 0.30, 0.08])
    cb = CheckButtons(
        ax_cb,
        ["Show fatbands", "Plot E−Ef (if Ef exists)", "Use |weight| for size"],
        [True, energy_axis_shift, True],
    )

    # -------------------- Update logic --------------------
    def current_band_data() -> Tuple[np.ndarray, np.ndarray]:
        """Return (k_ref, e_ref) for the currently selected mode (using SOC reference for SOC_* when possible)."""
        return get_band_reference(current_mode)

    def energy_transform(e: np.ndarray) -> np.ndarray:
        use_shift = cb.get_status()[1] and (ef is not None)
        return e - ef if use_shift else e

    def update_bands() -> None:
        nonlocal k_ref, e_ref
        k_ref, e_ref = current_band_data()
        eplot = energy_transform(e_ref)

        # recreate band lines if nbands changed
        nb_new = eplot.shape[0]
        if nb_new != len(band_lines):
            for ln in band_lines:
                ln.remove()
            band_lines.clear()
            for ib in range(nb_new):
                (ln,) = ax.plot(k_ref, eplot[ib, :], lw=0.8)
                band_lines.append(ln)
        else:
            for ib, ln in enumerate(band_lines):
                ln.set_xdata(k_ref)
                ln.set_ydata(eplot[ib, :])

        # Fermi line visibility
        fline.set_visible(cb.get_status()[1] and (ef is not None))

        # update slider bounds (keep current window if possible)
        global emin, emax
        emin_new, emax_new = float(np.nanmin(eplot)), float(np.nanmax(eplot))
        emin, emax = emin_new, emax_new
        rng.valmin = emin_new
        rng.valmax = emax_new
        rng.ax.set_xlim(emin_new, emax_new)

        lo, hi = rng.val
        ax.set_ylim(lo, hi)

    def update_fatbands() -> None:
        show = cb.get_status()[0]
        use_abs = cb.get_status()[2]

        if not show:
            scat.set_offsets(np.zeros((0, 2)))
            scat.set_sizes([])
            return

        # If current element not available in this mode, choose first available element in the mode
        nonlocal current_element
        if current_element not in modes[current_mode]:
            current_element = sorted(modes[current_mode].keys())[0]
            rb_el.set_active(all_elements.index(current_element))

        pb = modes[current_mode][current_element]

        # For SOC_SX/SY/SZ, energies should still follow SOC reference bands, but weights come from this file.
        eplot = energy_transform(e_ref)

        w = grouped_orbital(pb, current_orb)
        wflat = w.reshape(-1)

        # Use reference k-grid for positions (avoids rounding differences in *_SX/SY/SZ)
        x = np.tile(k_ref, eplot.shape[0])
        y = eplot.reshape(-1)

        scale = ms.val
        weight_for_size = np.abs(wflat) if use_abs else np.clip(wflat, 0.0, None)

        # Stable sizing; add a small base so low weights remain visible
        sizes = 6.0 + scale * (weight_for_size ** 1.2)

        scat.set_offsets(np.column_stack([x, y]))
        scat.set_sizes(sizes)

    def refresh(_=None) -> None:
        update_bands()
        update_fatbands()
        fig.canvas.draw_idle()

    def on_mode(label: str) -> None:
        nonlocal current_mode
        current_mode = label
        # auto-switch element to first valid element in this mode
        nonlocal current_element
        current_element = sorted(modes[current_mode].keys())[0]
        rb_el.set_active(all_elements.index(current_element))
        refresh()

    def on_element(label: str) -> None:
        nonlocal current_element
        current_element = label
        refresh()

    def on_orbital(label: str) -> None:
        nonlocal current_orb
        current_orb = label
        refresh()

    rb_mode.on_clicked(on_mode)
    rb_el.on_clicked(on_element)
    rb_orb.on_clicked(on_orbital)
    rng.on_changed(lambda val: ax.set_ylim(*rng.val) or refresh())
    ms.on_changed(refresh)
    cb.on_clicked(lambda _: refresh())

    # Initial view
    ax.set_ylim(*rng.val)
    refresh()
    plt.show()


if __name__ == "__main__":
    main()

