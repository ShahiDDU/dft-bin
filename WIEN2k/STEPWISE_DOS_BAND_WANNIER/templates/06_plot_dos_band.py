#!/usr/bin/env python3
"""
Publication-quality DOS + Band structure plot
WIEN2k | MBJ + DFT-D3 + SOC

Usage:
    python 06_plot_dos_band.py [case_name]
    # If case_name is omitted, auto-detected from script directory name.

Reads:
    <case>.spaghetti_ene  – band energies (eV, EF=0)
    <case>.dos1ev         – total DOS (states/eV/cell)
    <case>.dos2ev ..      – partial DOS per atom/orbital
    <case>.klist_band     – k-path labels
"""

import sys
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — never opens a window
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator

# ── Matplotlib rc for publication style ──────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":        "DejaVu Serif",
    "font.size":          11,
    "axes.labelsize":     12,
    "axes.titlesize":     12,
    "xtick.labelsize":    10,
    "ytick.labelsize":    10,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.major.size":   5,
    "ytick.major.size":   5,
    "xtick.minor.size":   3,
    "ytick.minor.size":   3,
    "axes.linewidth":     1.0,
    "lines.linewidth":    1.2,
    "legend.fontsize":    9,
    "legend.framealpha":  0.85,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
})

# ── Case name (auto-detect from cwd if no arg) + optional phase label ────────
DIR   = os.path.dirname(os.path.abspath(__file__))
CASE  = sys.argv[1] if len(sys.argv) > 1 else os.path.basename(DIR)
LABEL = sys.argv[2] if len(sys.argv) > 2 else "MBJ_SOC"   # appended to filename

def path(ext):
    return os.path.join(DIR, f"{CASE}.{ext}")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Parse klist_band → high-symmetry labels and their k-indices
# ══════════════════════════════════════════════════════════════════════════════
def parse_klist_band(fname):
    """Return list of (k_sequential_index, label) for labeled k-points."""
    labels = []
    idx = 0
    with open(fname) as f:
        for line in f:
            line = line.rstrip()
            if not line or line.strip() == "END":
                continue
            # A labeled line starts with a non-space character that is NOT a digit
            # Typical: "GAMMA         0    0    0   40  2.0"
            # Unlabeled: "              2    0    0   40  2.0"
            if line[0] != " ":
                label = line.split()[0]
                # Convert Greek-letter names
                label = label.replace("GAMMA", r"$\Gamma$")
                labels.append((idx, label))
            idx += 1
    return labels


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Parse spaghetti_ene → bands array [n_bands × n_kpts], k_dist [n_kpts]
# ══════════════════════════════════════════════════════════════════════════════
def parse_spaghetti(fname):
    """Return (k_dist, bands) where bands[i] is energy array for band i."""
    bands   = []
    k_dist  = None
    current = []
    k_tmp   = []

    with open(fname) as f:
        for line in f:
            line = line.strip()
            if line.startswith("bandindex"):
                if current:
                    bands.append(np.array(current))
                current = []
                k_tmp   = []
                continue
            if not line:
                continue
            vals = line.split()
            if len(vals) >= 5:
                k_tmp.append(float(vals[3]))   # cumulative k-distance
                current.append(float(vals[4])) # energy (eV)

    if current:
        bands.append(np.array(current))

    if bands:
        # Rebuild k_dist from first band parse
        k_dist = None
        with open(fname) as f:
            tmp = []
            in_band = False
            for line in f:
                line = line.strip()
                if line.startswith("bandindex"):
                    if tmp:
                        k_dist = np.array(tmp)
                        break
                    in_band = True
                    tmp = []
                    continue
                if not line or not in_band:
                    continue
                vals = line.split()
                if len(vals) >= 5:
                    tmp.append(float(vals[3]))
            if k_dist is None and tmp:
                k_dist = np.array(tmp)

    return k_dist, bands


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Parse DOS files (case.dos1ev = total, case.dos2ev+ = partial)
# ══════════════════════════════════════════════════════════════════════════════
def parse_dos(fname):
    """Return (energy, dos) arrays, skipping comment lines."""
    energy, dos = [], []
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith(":"):
                continue
            vals = line.split()
            if len(vals) >= 2:
                try:
                    energy.append(float(vals[0]))
                    dos.append(float(vals[1]))
                except ValueError:
                    continue
    return np.array(energy), np.array(dos)


def load_partial_dos(max_files=6):
    """Load atom-projected DOS files dos2ev, dos3ev, ..."""
    partials = {}
    labels_map = {
        2: "Te1 (s+p)",
        3: "Te2 (s+p)",
        4: "Te3 (s+p)",
        5: "Zr  (d)",
        6: "Total",
    }
    colors_map = {
        2: "#E74C3C",
        3: "#3498DB",
        4: "#2ECC71",
        5: "#9B59B6",
        6: "#2C3E50",
    }
    for i in range(2, max_files + 1):
        fn = path(f"dos{i}ev")
        if os.path.isfile(fn):
            try:
                e, d = parse_dos(fn)
                partials[i] = {
                    "energy": e, "dos": d,
                    "label":  labels_map.get(i, f"DOS{i}"),
                    "color":  colors_map.get(i, "gray"),
                }
            except Exception:
                pass
    return partials


def load_species_totals():
    """Build species-total DOS curves from dos_legend.txt when available."""
    legend = path("dos_legend.txt")
    if not os.path.isfile(legend):
        return {}

    entries = []
    with open(legend) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            dos_name, _, _, label, element = parts[:5]
            if not label.endswith("_tot"):
                continue
            if dos_name == "dos1ev":
                continue
            m = re.match(r"dos(\d+)ev", dos_name)
            if not m:
                continue
            idx = int(m.group(1))
            fn = path(f"dos{idx}ev")
            if os.path.isfile(fn):
                entries.append((element, label, fn))

    species = {}
    energy_ref = None
    for element, label, fn in entries:
        energy, dos = parse_dos(fn)
        if energy_ref is None:
            energy_ref = energy
        if element not in species:
            species[element] = {"energy": energy, "dos": dos.copy()}
        else:
            species[element]["dos"] += dos

    out = {}
    if "Te" in species:
        out["Te"] = {
            "energy": species["Te"]["energy"],
            "dos": species["Te"]["dos"],
            "label": "Total Te",
            "color": "#1F77B4",
        }
    if "Zr" in species:
        out["Zr"] = {
            "energy": species["Zr"]["energy"],
            "dos": species["Zr"]["dos"],
            "label": "Total Zr",
            "color": "#E67E22",
        }
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 4.  High-symmetry tick positions from k_dist array
# ══════════════════════════════════════════════════════════════════════════════
def hs_ticks_from_klist(klist_fname, k_dist):
    """Map labeled k-point sequential indices → cumulative distances."""
    labeled = parse_klist_band(klist_fname)
    ticks, ticklabels = [], []
    for (idx, label) in labeled:
        if idx < len(k_dist):
            ticks.append(k_dist[idx])
            ticklabels.append(label)
    return ticks, ticklabels


# ══════════════════════════════════════════════════════════════════════════════
# 5.  Main figure
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Check required files ─────────────────────────────────────────────────
    missing = []
    for ext in ("spaghetti_ene", "klist_band"):
        if not os.path.isfile(path(ext)):
            missing.append(path(ext))
    has_dos = os.path.isfile(path("dos1ev"))

    if missing:
        print("Missing files (run band/DOS calculations first):")
        for m in missing:
            print(f"  {m}")
        sys.exit(1)

    # ── Load data ────────────────────────────────────────────────────────────
    print(f"Reading {path('spaghetti_ene')} ...")
    k_dist, bands = parse_spaghetti(path("spaghetti_ene"))
    print(f"  {len(bands)} bands, {len(k_dist)} k-points")

    hs_ticks, hs_labels = hs_ticks_from_klist(path("klist_band"), k_dist)
    print(f"  High-symmetry points: {' - '.join(hs_labels)}")

    if has_dos:
        print(f"Reading {path('dos1ev')} ...")
        e_dos, total_dos = parse_dos(path("dos1ev"))
        species_totals = load_species_totals()
    else:
        print("WARNING: dos1ev not found – DOS panel will be empty.")
        e_dos, total_dos, species_totals = None, None, {}

    # ── Energy window ────────────────────────────────────────────────────────
    EMIN, EMAX = -4.0, 3.0   # eV around EF

    # ── Figure layout: band (wider) | DOS ────────────────────────────────────
    fig = plt.figure(figsize=(10, 6))
    gs  = gridspec.GridSpec(
        1, 2,
        width_ratios=[2.5, 1],
        wspace=0.04,
    )
    ax_band = fig.add_subplot(gs[0])
    ax_dos  = fig.add_subplot(gs[1], sharey=ax_band)

    # ══════ Band structure panel ══════════════════════════════════════════════
    for band in bands:
        ax_band.plot(k_dist, band, color="#2C3E50", linewidth=0.8, zorder=2)

    # Fermi level
    ax_band.axhline(0, color="#C0392B", linewidth=0.9, linestyle="--",
                    zorder=3, label=r"$E_\mathrm{F}$")

    # High-symmetry vertical lines
    for xt in hs_ticks:
        ax_band.axvline(xt, color="gray", linewidth=0.7, linestyle="-",
                        zorder=1, alpha=0.8)

    ax_band.set_xticks(hs_ticks)
    ax_band.set_xticklabels(hs_labels, fontsize=11)
    ax_band.set_xlim(k_dist[0], k_dist[-1])
    ax_band.set_ylim(EMIN, EMAX)
    ax_band.set_ylabel(r"Energy (eV)", fontsize=12)
    ax_band.set_xlabel("")
    ax_band.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax_band.tick_params(axis="x", which="both", bottom=True, top=True)
    ax_band.tick_params(axis="y", which="both", left=True, right=True)

    # (annotation removed — was always the same hardcoded text)

    # ══════ DOS panel ═════════════════════════════════════════════════════════
    if has_dos and total_dos is not None:
        mask = (e_dos >= EMIN) & (e_dos <= EMAX)
        e_w, d_w = e_dos[mask], total_dos[mask]

        # Total DOS as filled area
        ax_dos.fill_betweenx(e_w, 0, d_w,
                             color="#BDC3C7", alpha=0.5,
                             label="Total")
        ax_dos.plot(d_w, e_w, color="#2C3E50", linewidth=1.2, label="Total")

        # Species-total DOS contributions
        for pdata in species_totals.values():
            pm = (pdata["energy"] >= EMIN) & (pdata["energy"] <= EMAX)
            ax_dos.plot(
                pdata["dos"][pm], pdata["energy"][pm],
                color=pdata["color"],
                linewidth=1.2,
                label=pdata["label"],
            )

        dos_max = np.max(d_w) * 1.15 if len(d_w) > 0 else 10
        ax_dos.set_xlim(0, dos_max)
        handles, labels = ax_dos.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax_dos.legend(uniq.values(), uniq.keys(), loc="upper right", fontsize=7.5, handlelength=1.2)
    else:
        ax_dos.text(
            0.5, 0.5,
            "DOS not\ncomputed yet\n(run 03_dos_calc.sh)",
            transform=ax_dos.transAxes,
            ha="center", va="center",
            fontsize=9, color="gray",
        )
        ax_dos.set_xlim(0, 10)

    # Fermi level on DOS panel
    ax_dos.axhline(0, color="#C0392B", linewidth=0.9, linestyle="--", zorder=3)

    ax_dos.set_xlabel(r"DOS (states eV$^{-1}$ cell$^{-1}$)", fontsize=10)
    ax_dos.yaxis.set_visible(True)
    ax_dos.tick_params(axis="y", labelleft=False)
    ax_dos.tick_params(axis="y", which="both", left=True, right=True)
    ax_dos.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax_dos.xaxis.set_minor_locator(AutoMinorLocator(2))

    # ── Final adjustments ────────────────────────────────────────────────────
    plt.setp(ax_band.get_xticklabels(), fontweight="bold")

    outfile = os.path.join(DIR, f"{CASE}_{LABEL}_band_dos.pdf")
    fig.savefig(outfile, format="pdf")
    print(f"\nSaved → {outfile}")

    outfile_png = outfile.replace(".pdf", ".png")
    fig.savefig(outfile_png, format="png", dpi=300)
    print(f"Saved → {outfile_png}")

    # ── Append to COMMANDS_LOG.md ────────────────────────────────────────────
    log_path = os.path.join(DIR, "COMMANDS_LOG.md")
    if os.path.exists(log_path):
        from datetime import datetime
        with open(log_path, 'a') as f:
            f.write(f"\n## {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  —  STEP 6  Publication figure (Python)\n\n")
            f.write("```bash\n")
            f.write(f"python3 06_plot_dos_band.py {CASE}\n")
            f.write("```\n\n")
            f.write(f"**Result:** Generated publication-quality DOS+band figure.\n")
            f.write(f"- {os.path.basename(outfile)}: {os.path.getsize(outfile)//1024} KB (vector)\n")
            f.write(f"- {os.path.basename(outfile_png)}: {os.path.getsize(outfile_png)//1024} KB (300 DPI)\n\n")

    plt.close(fig)  # was plt.show() — blocks workflow on interactive backend


if __name__ == "__main__":
    main()
