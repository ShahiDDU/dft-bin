#!/usr/bin/env python3
"""
VASP_Wannier plot menu — DOS, band, fat-band, overlay vs VASPKIT DFT band.

Run from inside a 06_wann_pbe_soc/ folder containing wannier90 outputs.
Automatically finds the sibling 04_band_soc/ for the overlay/fat-band.
"""
from __future__ import annotations
import os
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path.cwd()


def col(s, c):
    codes = {"r": 31, "g": 32, "y": 33, "b": 34, "m": 35, "c": 36, "w": 37}
    return f"\033[{codes.get(c, 37)}m{s}\033[0m"


def banner(msg, c="c"):
    print(col("=" * 72, c))
    print(col(f"  {msg}", c))
    print(col("=" * 72, c))


def ask(prompt, default=None):
    suf = f" [{default}]" if default is not None else ""
    a = input(f"{prompt}{suf}: ").strip()
    return a or default


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def find_dft_dir(cwd):
    for c in [cwd / "../04_band_soc", cwd / "../band_soc"]:
        c = c.resolve()
        if (c / "BAND.dat").is_file():
            return c
    return None


def find_dft_dos_dir(cwd):
    for c in [cwd / "../03_dos_soc", cwd / "../dos_soc", cwd / "../04_band_soc"]:
        c = c.resolve()
        if (c / "DOSCAR").is_file():
            return c
    return None


def read_efermi(cwd):
    """Try (in order): ./.efermi, ./FERMI_ENERGY, ../04_band_soc/FERMI_ENERGY,
    ../02_scf_soc/OUTCAR.

    Parser is hardened to:
      - skip lines starting with '#' (comments)
      - skip blank lines
      - require the float to be at the start of the line (so it won't pick up
        a number embedded in a comment like '# DOS at 5.0 eV')
      - accept scientific notation
    """
    # Recognise '5.890' or '5.890038e-02' as the first non-whitespace token,
    # optionally followed by whitespace + more text (e.g. inline comment).
    NUM_RE = re.compile(
        r"^\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?:\s|#|$)"
    )
    for f in [cwd / ".efermi",
              cwd / "FERMI_ENERGY",
              cwd / "../04_band_soc/FERMI_ENERGY",
              cwd / "../band_soc/FERMI_ENERGY"]:
        f = f.resolve()
        if not f.is_file():
            continue
        for line in f.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            m = NUM_RE.match(line)
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    continue
    for f in [cwd / "../02_scf_soc/OUTCAR", cwd / "../scf_soc/OUTCAR"]:
        f = f.resolve()
        if not f.is_file():
            continue
        # OUTCAR may contain many E-fermi lines (per ionic step). Use the last.
        ef = None
        for line in f.read_text().splitlines():
            if "E-fermi" in line:
                try:
                    ef = float(line.split()[2])
                except (IndexError, ValueError):
                    pass
        if ef is not None:
            return ef
    return None


def read_klabels(cwd):
    """Parse VASPKIT KLABELS file from sibling band folder."""
    bp = find_dft_dir(cwd)
    if bp is None:
        return []
    klab = bp / "KLABELS"
    if not klab.is_file():
        return []
    pts = []
    for line in klab.read_text().splitlines():
        m = re.match(r"\s*(\S+)\s+(\d+\.\d+)\s*$", line)
        if m and m.group(1) not in ("K-Label",):
            name, x = m.group(1), float(m.group(2))
            name = name.replace("Gamma", r"$\Gamma$").replace("_1", r"$_1$")
            pts.append((name, x))
    return pts


def read_w90_band(path):
    bands, cur_k, cur_E = [], [], []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s:
            if cur_k:
                bands.append((np.array(cur_k), np.array(cur_E)))
                cur_k, cur_E = [], []
            continue
        if s.startswith("#"):
            continue
        parts = s.split()
        cur_k.append(float(parts[0])); cur_E.append(float(parts[1]))
    if cur_k:
        bands.append((np.array(cur_k), np.array(cur_E)))
    return bands


def read_doscar_total(path):
    """Read total DOS block from a VASP DOSCAR.

    Only the first NEDOS rows after the six-line DOSCAR header are used; any
    site-projected blocks after that are ignored.
    """
    lines = Path(path).read_text().splitlines()
    if len(lines) < 7:
        raise ValueError(f"too few lines in {path}")
    header = lines[5].split()
    if len(header) < 4:
        raise ValueError(f"cannot parse DOSCAR header in {path}")
    nedos = int(float(header[2]))
    efermi = float(header[3])
    rows = []
    for line in lines[6:6 + nedos]:
        parts = line.split()
        if len(parts) >= 2:
            rows.append((float(parts[0]), float(parts[1])))
    if not rows:
        raise ValueError(f"no total DOS rows found in {path}")
    data = np.array(rows, dtype=float)
    return data[:, 0], data[:, 1], efermi


def read_vaspkit_blocks(path, ncols):
    """VASPKIT block format separated by '#' or blank lines.
    Returns list of [col0_arr, col1_arr, ...]."""
    blocks, cur = [], [[] for _ in range(ncols)]
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s:
            if cur[0]:
                blocks.append([np.array(c) for c in cur])
                cur = [[] for _ in range(ncols)]
            continue
        if s.startswith("#"):
            if cur[0]:
                blocks.append([np.array(c) for c in cur])
                cur = [[] for _ in range(ncols)]
            continue
        parts = s.split()
        for i in range(ncols):
            cur[i].append(float(parts[i]))
    if cur[0]:
        blocks.append([np.array(c) for c in cur])
    return blocks


def style_kpath(ax, kls, xmax=None):
    if not kls:
        return
    for _, x in kls:
        ax.axvline(x, color="gray", lw=0.4)
    ax.set_xticks([x for _, x in kls])
    ax.set_xticklabels([n for n, _ in kls])
    ax.set_xlim(0, xmax or kls[-1][1])


# ---------------------------------------------------------------------------
# Individual plot functions
# ---------------------------------------------------------------------------
def plot_dos(ef, ymax_quantile=0.99):
    """Wannier DOS near E_F (-5 .. +3 eV)."""
    f = HERE / "wannier90-dos.dat"
    if not f.is_file():
        print(col("  no wannier90-dos.dat in this folder", "y"))
        return
    d = np.loadtxt(f)
    e_sh = d[:, 0] - ef
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(e_sh, d[:, 1], color="navy", lw=1.2)
    ax.fill_between(e_sh, 0, d[:, 1], where=(e_sh <= 0),
                    color="navy", alpha=0.18, label="occupied")
    ax.axvline(0, color="k", ls="--", lw=0.5, label=r"$E_{\rm F}$")
    mask = (e_sh >= -5) & (e_sh <= 3)
    ax.set_xlim(-5, 3); ax.set_ylim(0, d[mask, 1].max() * 1.10)
    ax.set_xlabel(r"$E - E_{\rm F}$ (eV)"); ax.set_ylabel("DOS (states / eV / cell)")
    ax.set_title("Wannier-interpolated DOS near $E_{\\rm F}$")
    ax.grid(alpha=0.25); ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    out = HERE / "wannier_dos.png"; plt.savefig(out, dpi=160); plt.close()
    print(col(f"  wrote {out.name}", "g"))


def plot_dos_full(ef):
    f = HERE / "wannier90-dos.dat"
    if not f.is_file():
        print(col("  no wannier90-dos.dat", "y")); return
    d = np.loadtxt(f); e_sh = d[:, 0] - ef
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(e_sh, d[:, 1], color="navy", lw=0.8)
    ax.axvline(0, color="k", ls="--", lw=0.5)
    ax.set_xlim(e_sh.min(), e_sh.max()); ax.set_ylim(0, d[:, 1].max() * 1.05)
    ax.set_xlabel(r"$E - E_{\rm F}$ (eV)"); ax.set_ylabel("DOS (states / eV / cell)")
    ax.set_title("Wannier DOS over full band manifold")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    out = HERE / "wannier_dos_full.png"; plt.savefig(out, dpi=160); plt.close()
    print(col(f"  wrote {out.name}", "g"))


def plot_dos_overlay(ef):
    """Overlay Wannier DOS against direct PBE+SOC VASP DOS."""
    wf = HERE / "wannier90-dos.dat"
    ddir = find_dft_dos_dir(HERE)
    if not wf.is_file():
        print(col("  no wannier90-dos.dat", "y")); return
    if ddir is None:
        print(col("  no sibling 03_dos_soc/ or 04_band_soc/ DOSCAR", "y")); return

    w = np.loadtxt(wf)
    we = w[:, 0] - ef
    wd = w[:, 1]
    de, dd, dft_ef = read_doscar_total(ddir / "DOSCAR")
    de = de - dft_ef

    window = (-5.0, 3.0)
    wmask = (we >= window[0]) & (we <= window[1])
    dmask = (de >= window[0]) & (de <= window[1])
    if not np.any(wmask) or not np.any(dmask):
        print(col("  DOS window has no overlapping data", "y")); return

    fig, axes = plt.subplots(2, 1, figsize=(7.5, 7.0), sharex=True)

    axes[0].plot(de[dmask], dd[dmask], color="steelblue", lw=1.1, label="DFT PBE+SOC DOSCAR")
    axes[0].plot(we[wmask], wd[wmask], color="red", lw=1.1, ls="--", label="Wannier/postw90 DOS")
    axes[0].axvline(0, color="k", ls=":", lw=0.6)
    axes[0].set_ylabel("DOS (states / eV / cell)")
    ymax = np.nanquantile(np.r_[dd[dmask], wd[wmask]], 0.995)
    if np.isfinite(ymax) and ymax > 0:
        axes[0].set_ylim(0, ymax * 1.15)
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].grid(alpha=0.25)

    dnorm = dd[dmask] / max(np.nanmax(dd[dmask]), 1e-12)
    wnorm = wd[wmask] / max(np.nanmax(wd[wmask]), 1e-12)
    axes[1].plot(de[dmask], dnorm, color="steelblue", lw=1.1, label="DFT normalized")
    axes[1].plot(we[wmask], wnorm, color="red", lw=1.1, ls="--", label="Wannier normalized")
    axes[1].axvline(0, color="k", ls=":", lw=0.6)
    axes[1].set_xlim(*window)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_xlabel(r"$E - E_{\rm F}$ (eV)")
    axes[1].set_ylabel("normalized DOS")
    axes[1].legend(loc="upper left", fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.suptitle("PBE+SOC DOS vs Wannier DOS")
    plt.tight_layout()
    out = HERE / "dos_overlay_dft_wannier.png"
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(col(f"  wrote {out.name}", "g"))


def plot_w90_band(ef, kls):
    f = HERE / "wannier90_band.dat"
    if not f.is_file():
        print(col("  no wannier90_band.dat", "y")); return
    bands = read_w90_band(f)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for k, E in bands:
        ax.plot(k, E - ef, color="red", lw=0.6)
    style_kpath(ax, kls)
    ax.axhline(0, color="k", ls=":", lw=0.5)
    ax.set_ylim(-3, 3); ax.set_ylabel(r"$E - E_{\rm F}$ (eV)")
    ax.set_title(f"Wannier-interpolated band ({len(bands)} WFs)")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    out = HERE / "wannier_band.png"; plt.savefig(out, dpi=160); plt.close()
    print(col(f"  wrote {out.name}", "g"))


def plot_fatband(kls):
    """Te-vs-Zr style fat-band: assumes VASPKIT BAND has cols (k, E, w_X, w_Y, ...)."""
    bp = find_dft_dir(HERE)
    if bp is None:
        print(col("  no sibling 04_band_soc; cannot make fat band", "y")); return
    # Find a PBAND_ELEMENTS_*.dat — try non-SOC and SOC names
    for cand in ("PBAND_ELEMENTS_SOC.dat", "PBAND_ELEMENTS.dat"):
        f = bp / cand
        if f.is_file(): break
    else:
        print(col("  no PBAND_ELEMENTS_*.dat found", "y")); return
    # Find element labels from header
    head = f.read_text().splitlines()[0].split()
    labels = head[2:]                     # skip "#K-Path" "Energy"
    if len(labels) < 2:
        print(col("  too few element columns to fat-band", "y")); return
    ncols = 2 + len(labels)
    blocks = read_vaspkit_blocks(f, ncols)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["red", "blue", "green", "orange", "purple"]
    for block in blocks:
        k, E = block[0], block[1]
        ax.plot(k, E, color="lightgray", lw=0.3, zorder=1)
        for i, lab in enumerate(labels):
            w = block[2 + i]
            ax.scatter(k, E, s=40 * w, c=colors[i % len(colors)],
                       alpha=0.55, edgecolors='none', zorder=2 + i)
    style_kpath(ax, kls)
    ax.axhline(0, color="k", ls=":", lw=0.6)
    ax.set_ylim(-3, 3); ax.set_ylabel(r"$E - E_{\rm F}$ (eV)")
    ax.set_title(f"Element-projected fat band ({', '.join(labels)})")
    handles = [Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=colors[i % len(colors)],
                      markersize=10, label=lab)
               for i, lab in enumerate(labels)]
    ax.legend(handles=handles, loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    out = HERE / "fatband.png"; plt.savefig(out, dpi=160); plt.close()
    print(col(f"  wrote {out.name}", "g"))


def plot_side_by_side(ef, kls):
    bp = find_dft_dir(HERE)
    if bp is None:
        print(col("  no sibling 04_band_soc; cannot panel", "y")); return
    dft = read_vaspkit_blocks(bp / "BAND.dat", 2)
    wann = read_w90_band(HERE / "wannier90_band.dat")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for k, E in dft:
        axes[0].plot(k, E, color="navy", lw=0.7)
    style_kpath(axes[0], kls)
    axes[0].axhline(0, color="k", ls=":", lw=0.5)
    axes[0].set_ylim(-3, 3); axes[0].set_ylabel(r"$E - E_{\rm F}$ (eV)")
    axes[0].set_title("(a) DFT PBE+SOC"); axes[0].grid(alpha=0.2)
    for k, E in wann:
        axes[1].plot(k, E - ef, color="red", lw=0.55)
    style_kpath(axes[1], kls)
    axes[1].axhline(0, color="k", ls=":", lw=0.5)
    axes[1].set_title(f"(b) Wannier ({len(wann)} WFs)"); axes[1].grid(alpha=0.2)
    plt.tight_layout()
    out = HERE / "comparison_panel.png"; plt.savefig(out, dpi=160); plt.close()
    print(col(f"  wrote {out.name}", "g"))


def plot_fatband_cmap(kls):
    """Color-map fat band: each band is a continuous line whose color
    smoothly interpolates between the elements based on their relative
    weight at each k-point (VASPKIT's 'cmap' style).

    Uses RdBu_r so red = pure species 0, blue = pure species 1.
    For >2 species, uses the rainbow over the dominant species index.
    """
    from matplotlib.collections import LineCollection
    import matplotlib.cm as cm

    bp = find_dft_dir(HERE)
    if bp is None:
        print(col("  no sibling 04_band_soc; cannot make cmap fat band", "y"))
        return
    for cand in ("PBAND_ELEMENTS_SOC.dat", "PBAND_ELEMENTS.dat"):
        f = bp / cand
        if f.is_file():
            break
    else:
        print(col("  no PBAND_ELEMENTS_*.dat found", "y"))
        return

    head = f.read_text().splitlines()[0].split()
    labels = head[2:]
    if len(labels) < 2:
        print(col("  too few element columns to fat-band", "y"))
        return

    ncols = 2 + len(labels)
    blocks = read_vaspkit_blocks(f, ncols)

    fig, ax = plt.subplots(figsize=(10, 6))
    if len(labels) == 2:
        cmap = plt.get_cmap("RdBu_r")
    else:
        cmap = plt.get_cmap("rainbow")

    for block in blocks:
        k, E = block[0], block[1]
        w = np.column_stack([block[2 + i] for i in range(len(labels))])
        wsum = w.sum(axis=1) + 1e-12
        if len(labels) == 2:
            # 2 elements: scalar = (w0 / (w0+w1)); 0 → species 0 (red), 1 → species 1 (blue)
            scalar = w[:, 0] / wsum
        else:
            # >2: encode dominant species index as scalar 0..1
            scalar = w.argmax(axis=1) / (len(labels) - 1)
        # Build line segments
        pts = np.column_stack([k, E])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        # Average color of each segment endpoints
        seg_scalar = 0.5 * (scalar[:-1] + scalar[1:])
        lc = LineCollection(segs, cmap=cmap, linewidths=1.4, alpha=0.95)
        lc.set_array(seg_scalar)
        lc.set_clim(0, 1)
        ax.add_collection(lc)

    style_kpath(ax, kls)
    ax.axhline(0, color="k", ls=":", lw=0.6)
    ax.set_ylim(-3, 3)
    ax.set_ylabel(r"$E - E_{\rm F}$ (eV)")
    ax.set_title(
        f"Weight-coloured fat band — colour = "
        + " / ".join(labels) + " character"
    )

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    if len(labels) == 2:
        cbar.set_label(f"weight: {labels[1]} ← → {labels[0]}")
        cbar.set_ticks([0, 0.5, 1])
        cbar.set_ticklabels([labels[1], "mixed", labels[0]])
    else:
        cbar.set_label("dominant species")
        cbar.set_ticks(np.linspace(0, 1, len(labels)))
        cbar.set_ticklabels(labels)

    ax.grid(alpha=0.2)
    plt.tight_layout()
    out = HERE / "fatband_cmap.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    print(col(f"  wrote {out.name}", "g"))


def plot_fatband_lw(kls):
    """Line-width-modulated fat band (alternative to dot-size style).
    Each band line's width is proportional to total non-vacuum weight,
    and color is taken from RdBu_r interpolation."""
    from matplotlib.collections import LineCollection

    bp = find_dft_dir(HERE)
    if bp is None:
        print(col("  no sibling 04_band_soc", "y")); return
    for cand in ("PBAND_ELEMENTS_SOC.dat", "PBAND_ELEMENTS.dat"):
        f = bp / cand
        if f.is_file(): break
    else:
        print(col("  no PBAND_ELEMENTS_*.dat found", "y")); return

    head = f.read_text().splitlines()[0].split()
    labels = head[2:]
    if len(labels) < 2:
        print(col("  too few element columns", "y")); return

    ncols = 2 + len(labels)
    blocks = read_vaspkit_blocks(f, ncols)

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.get_cmap("RdBu_r") if len(labels) == 2 else plt.get_cmap("rainbow")

    for block in blocks:
        k, E = block[0], block[1]
        w = np.column_stack([block[2 + i] for i in range(len(labels))])
        wsum = w.sum(axis=1) + 1e-12
        scalar = (w[:, 0] / wsum) if len(labels) == 2 else (w.argmax(1) / (len(labels) - 1))
        pts = np.column_stack([k, E])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        seg_scalar = 0.5 * (scalar[:-1] + scalar[1:])
        seg_w      = 0.5 * (wsum[:-1] + wsum[1:])
        # Line width: 0.3 to 2.5
        lw = 0.3 + 2.2 * np.clip(seg_w / max(wsum.max(), 1e-12), 0, 1)
        lc = LineCollection(segs, cmap=cmap, linewidths=lw, alpha=0.95)
        lc.set_array(seg_scalar)
        lc.set_clim(0, 1)
        ax.add_collection(lc)

    style_kpath(ax, kls)
    ax.axhline(0, color="k", ls=":", lw=0.6)
    ax.set_ylim(-3, 3)
    ax.set_ylabel(r"$E - E_{\rm F}$ (eV)")
    ax.set_title("Weight-coloured + width-modulated fat band")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    if len(labels) == 2:
        cbar.set_label(f"weight: {labels[1]} ← → {labels[0]}")
        cbar.set_ticks([0, 0.5, 1])
        cbar.set_ticklabels([labels[1], "mixed", labels[0]])
    ax.grid(alpha=0.2)
    plt.tight_layout()
    out = HERE / "fatband_lw.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    print(col(f"  wrote {out.name}", "g"))


def plot_overlay(ef, kls):
    bp = find_dft_dir(HERE)
    if bp is None:
        print(col("  no sibling 04_band_soc; cannot overlay", "y")); return
    dft = read_vaspkit_blocks(bp / "BAND.dat", 2)
    wann = read_w90_band(HERE / "wannier90_band.dat")
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, E in dft:
        ax.plot(k, E, color="steelblue", lw=0.8, alpha=0.85, zorder=1)
    for k, E in wann:
        ax.plot(k, E - ef, color="red", lw=0.55, ls="--", alpha=0.9, zorder=2)
    style_kpath(ax, kls)
    ax.axhline(0, color="k", ls=":", lw=0.5)
    ax.set_ylim(-3, 3); ax.set_ylabel(r"$E - E_{\rm F}$ (eV)")
    ax.set_title("DFT (blue solid) vs Wannier (red dashed)")
    ax.legend(handles=[Line2D([0], [0], color="steelblue", lw=1.4, label="DFT"),
                       Line2D([0], [0], color="red", lw=1.2, ls="--",
                              label="Wannier")],
              loc="upper right")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    out = HERE / "band_overlay.png"; plt.savefig(out, dpi=160); plt.close()
    print(col(f"  wrote {out.name}", "g"))


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------
def main():
    banner("Wannier90 plot menu", "c")
    print(f"  cwd: {HERE}")
    ef = read_efermi(HERE)
    if ef is None:
        print(col("  WARNING: could not auto-detect E_F", "y"))
        ef = float(ask("Enter E_F (eV)", default="0.0"))
    print(f"  E_F = {ef:.4f} eV")
    kls = read_klabels(HERE)
    print(f"  K-labels: {[n for n, _ in kls]}" if kls else
          col("  no K-labels (no sibling 04_band_soc/KLABELS)", "y"))

    while True:
        print("\n  1) Wannier DOS near E_F (-5..+3 eV)")
        print("  2) Wannier DOS over full band manifold")
        print("  3) Wannier band only")
        print("  4) Element-projected fat band  (dot-size style, from DFT PBAND)")
        print("  5) Side-by-side: VASPKIT DFT band | Wannier band")
        print("  6) Direct overlay: Wannier on DFT")
        print("  8) Weight-coloured fat band  (cmap style — bands as colour-coded lines)")
        print("  9) Weight-coloured + width-modulated fat band")
        print("  10) DOS overlay: PBE+SOC DOSCAR vs Wannier DOS")
        print("  7) All of the above")
        print("  q) Quit")
        c = ask("Choice", default="7")
        if c == "1": plot_dos(ef)
        elif c == "2": plot_dos_full(ef)
        elif c == "3": plot_w90_band(ef, kls)
        elif c == "4": plot_fatband(kls)
        elif c == "5": plot_side_by_side(ef, kls)
        elif c == "6": plot_overlay(ef, kls)
        elif c == "8": plot_fatband_cmap(kls)
        elif c == "9": plot_fatband_lw(kls)
        elif c == "10": plot_dos_overlay(ef)
        elif c == "7":
            plot_dos(ef); plot_dos_full(ef); plot_w90_band(ef, kls)
            plot_fatband(kls); plot_side_by_side(ef, kls); plot_overlay(ef, kls)
            plot_fatband_cmap(kls); plot_fatband_lw(kls); plot_dos_overlay(ef)
        elif c == "q": break


if __name__ == "__main__":
    main()
