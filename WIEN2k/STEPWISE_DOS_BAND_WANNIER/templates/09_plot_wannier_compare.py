#!/usr/bin/env python3
"""
09_plot_wannier_compare.py — overlay Wannier-interpolated bands + DOS on
the WIEN2k reference for scalar PBE or PBE+SOC.

Inputs:
  WIEN2k reference  (cwd or phase save/):
      ${CASE}.spaghetti_ene   – band energies along klist_band (eV vs EF)
      ${CASE}.dos1ev          – total tetra DOS (states/eV/cell)
      ${CASE}.klist_band      – high-symmetry labels

  Wannier interpolation (${CASE}_<phase>_w2w*/):
      ${W2W_CASE}_band.dat   – wannier90 bands_plot output
                                (k_dist (Å^-1)   E (eV) — multi-band, blank-line separated)
      ${W2W_CASE}-dos.dat    – wannier90 DOS    (E (eV)   DOS)

Output:
  ${CASE}_<phase>_wannier_vs_wien2k.{pdf,png}

Usage:  python3 09_plot_wannier_compare.py [CASE]
"""
import sys, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator

# ── matplotlib publication style ────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":     "DejaVu Serif",
    "font.size":       11,
    "axes.labelsize":  12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "axes.linewidth":  1.0,
    "lines.linewidth": 1.2,
    "legend.fontsize": 9,
    "figure.dpi":      150,
    "savefig.dpi":     300,
    "savefig.bbox":    "tight",
})

DIR  = os.path.dirname(os.path.abspath(__file__))
CASE = sys.argv[1] if len(sys.argv) > 1 else os.path.basename(DIR)
PHASE = os.environ.get("PHASE", "pbe")
W2W_DIR  = os.environ.get("WANN_SUBDIR", os.path.join(DIR, f"{CASE}_pbe_w2w_nohdlo"))
if not os.path.isabs(W2W_DIR):
    W2W_DIR = os.path.join(DIR, W2W_DIR)
if not os.path.isdir(W2W_DIR):
    fallback = os.path.join(DIR, f"{CASE}_pbe_w2w")
    if os.path.isdir(fallback):
        W2W_DIR = fallback
W2W_CASE = os.path.basename(W2W_DIR)

EMIN, EMAX = -4.0, 3.0


# ── WIEN2k spaghetti parser (same as 06_plot_dos_band.py) ──────────────────
def parse_spaghetti(fname):
    bands, k_dist = [], None
    current = []
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if line.startswith("bandindex"):
                if current:
                    bands.append(np.array(current))
                current = []
                continue
            if not line:
                continue
            vals = line.split()
            if len(vals) >= 5:
                current.append((float(vals[3]), float(vals[4])))
    if current:
        bands.append(np.array(current))
    if bands:
        k_dist = bands[0][:, 0]
        bands  = [b[:, 1] for b in bands]
    return k_dist, bands


def parse_klist_labels(fname):
    """Return list of (sequential_index, label)."""
    labels, idx = [], 0
    with open(fname) as f:
        for line in f:
            line = line.rstrip()
            if not line.strip() or line.strip() == "END":
                continue
            if line[0] != " ":
                lab = line.split()[0]
                lab = lab.replace("GAMMA", r"$\Gamma$")
                labels.append((idx, lab))
            idx += 1
    return labels


def parse_dos1ev(fname):
    e, d = [], []
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith(":"):
                continue
            v = line.split()
            if len(v) >= 2:
                try:
                    e.append(float(v[0])); d.append(float(v[1]))
                except ValueError:
                    pass
    return np.array(e), np.array(d)


# ── Wannier90 band file parser ─────────────────────────────────────────────
def parse_w90_band(fname):
    """wannier90 _band.dat: blank-line separated bands; cols: k_dist  E."""
    bands = []
    cur_k, cur_e = [], []
    with open(fname) as f:
        for line in f:
            ls = line.strip()
            if not ls:
                if cur_k:
                    bands.append((np.array(cur_k), np.array(cur_e)))
                    cur_k, cur_e = [], []
                continue
            v = ls.split()
            if len(v) >= 2:
                try:
                    cur_k.append(float(v[0])); cur_e.append(float(v[1]))
                except ValueError:
                    pass
        if cur_k:
            bands.append((np.array(cur_k), np.array(cur_e)))
    return bands


def parse_w90_dos(fname):
    e, d = [], []
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            v = line.split()
            if len(v) >= 2:
                try:
                    e.append(float(v[0])); d.append(float(v[1]))
                except ValueError:
                    pass
    return np.array(e), np.array(d)


# ── EF and rescaling ───────────────────────────────────────────────────────
def get_ef_eV(scf_path):
    """Return Fermi energy in eV (from last :FER in case.scf, Ry → eV)."""
    if not os.path.isfile(scf_path):
        return 0.0
    last = 0.0
    with open(scf_path) as f:
        for line in f:
            if ":FER" in line:
                m = re.search(r"=\s*(-?[\d.]+)", line)
                if m:
                    last = float(m.group(1))
    return last * 13.6057


# ── Locate input files ─────────────────────────────────────────────────────
SAVE_DIR = os.environ.get("SAVE_DIR_OVERRIDE", os.path.join(DIR, f"{CASE}_{PHASE}_save"))
if not os.path.isabs(SAVE_DIR):
    SAVE_DIR = os.path.join(DIR, SAVE_DIR)
def first(*paths):
    for p in paths:
        if os.path.isfile(p):
            return p
    return None

f_spagh = first(os.path.join(DIR,      f"{CASE}.spaghetti_ene"),
                os.path.join(SAVE_DIR, f"{CASE}.spaghetti_ene"))
f_kband = first(os.path.join(DIR,      f"{CASE}.klist_band"),
                os.path.join(SAVE_DIR, f"{CASE}.klist_band"))
f_dos1  = first(os.path.join(DIR,      f"{CASE}.dos1ev"),
                os.path.join(SAVE_DIR, f"{CASE}.dos1ev"))
f_scf   = first(os.path.join(DIR,      f"{CASE}.scf"),
                os.path.join(SAVE_DIR, f"{CASE}.scf"))
f_wband = first(os.path.join(W2W_DIR, f"{W2W_CASE}_band.dat"))
f_wdos  = first(os.path.join(W2W_DIR, f"{W2W_CASE}-dos.dat"),
                os.path.join(W2W_DIR, f"{W2W_CASE}_dos.dat"))

missing = []
for tag, p in [("WIEN2k spaghetti", f_spagh),
               ("WIEN2k klist_band", f_kband),
               ("Wannier band.dat",  f_wband)]:
    if p is None:
        missing.append(tag)
if missing:
    print("Missing required files:")
    for m in missing:
        print(f"  - {m}")
    sys.exit(1)

# WIEN2k spaghetti_ene is already EF-centred.  In this workflow, Wannier90
# band.dat and postw90 DOS are also referenced to EF=0, so no extra shift
# should be applied to the Wannier data when overlaying.
EF_eV = get_ef_eV(f_scf)
print(f"Fermi energy (from {os.path.basename(f_scf) if f_scf else 'NONE'}): {EF_eV:.4f} eV")

w_bands = parse_w90_band(f_wband)
print(f"Wannier bands : {len(w_bands)} bands from {os.path.basename(f_wband)}")

k_dist, w_bands_ref = parse_spaghetti(f_spagh)
print(f"WIEN2k bands  : {len(w_bands_ref)} bands, {len(k_dist)} k-pts")

labels = parse_klist_labels(f_kband)
hs_ticks = []
hs_lbls  = []
for idx, lab in labels:
    if idx < len(k_dist):
        hs_ticks.append(k_dist[idx])
        hs_lbls.append(lab)
print(f"  high-symmetry: {' - '.join(hs_lbls)}")

# Wannier band k-distance is in Å^-1; WIEN2k k_dist is dimensionless cumulative.
# To overlay, rescale Wannier k onto WIEN2k k axis by ratio of total lengths.
if len(w_bands) > 0:
    w_kmax = w_bands[0][0][-1]
    wien_kmax = k_dist[-1]
    scale = wien_kmax / w_kmax if w_kmax > 0 else 1.0
    print(f"  k-axis scale (Wannier→WIEN2k): {scale:.6f}")

# DOS
has_dos = (f_dos1 is not None) and (f_wdos is not None)
if has_dos:
    e_dos_ref, d_dos_ref = parse_dos1ev(f_dos1)
    e_dos_w,   d_dos_w   = parse_w90_dos(f_wdos)
    print(f"WIEN2k DOS    : {len(e_dos_ref)} pts ({os.path.basename(f_dos1)})")
    print(f"Wannier DOS   : {len(e_dos_w)} pts ({os.path.basename(f_wdos)})")
else:
    print("DOS comparison skipped (one of the DOS files missing).")

# ── Plot ───────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(10, 6))
gs  = gridspec.GridSpec(1, 2, width_ratios=[2.5, 1], wspace=0.04)
ax_b = fig.add_subplot(gs[0])
ax_d = fig.add_subplot(gs[1], sharey=ax_b)

# WIEN2k bands (black solid)
for b in w_bands_ref:
    ax_b.plot(k_dist, b, color="#2C3E50", linewidth=0.9, zorder=2,
              label="_nolegend_")
# Wannier bands (red dashed) — overlay, scaled k axis
for (kw, ew) in w_bands:
    ax_b.plot(kw * scale, ew, color="#C0392B",
              linewidth=0.9, linestyle="--", zorder=3, label="_nolegend_")

# Custom legend (one entry per source)
from matplotlib.lines import Line2D
ax_b.legend(handles=[
    Line2D([0],[0], color="#2C3E50", lw=1.4,            label="WIEN2k (LAPW)"),
    Line2D([0],[0], color="#C0392B", lw=1.4, ls="--",   label="Wannier interp."),
    Line2D([0],[0], color="#888", lw=0.9, ls=":",        label=r"$E_\mathrm{F}$"),
], loc="upper right", fontsize=9)

ax_b.axhline(0, color="#888", linewidth=0.9, linestyle=":", zorder=1)
for xt in hs_ticks:
    ax_b.axvline(xt, color="gray", linewidth=0.6, alpha=0.7, zorder=1)
ax_b.set_xticks(hs_ticks)
ax_b.set_xticklabels(hs_lbls, fontweight="bold")
ax_b.set_xlim(k_dist[0], k_dist[-1])
ax_b.set_ylim(EMIN, EMAX)
ax_b.set_ylabel("Energy (eV)")
ax_b.yaxis.set_minor_locator(AutoMinorLocator(2))
ax_b.tick_params(axis="x", which="both", bottom=True, top=True)
ax_b.tick_params(axis="y", which="both", left=True, right=True)

# DOS panel
if has_dos:
    mask_ref = (e_dos_ref >= EMIN) & (e_dos_ref <= EMAX)
    mask_w   = (e_dos_w   >= EMIN) & (e_dos_w   <= EMAX)
    ax_d.fill_betweenx(e_dos_ref[mask_ref], 0, d_dos_ref[mask_ref],
                       color="#BDC3C7", alpha=0.5, label="WIEN2k tetra")
    ax_d.plot(d_dos_ref[mask_ref], e_dos_ref[mask_ref],
              color="#2C3E50", linewidth=1.0)
    ax_d.plot(d_dos_w[mask_w], e_dos_w[mask_w],
              color="#C0392B", linewidth=1.0, linestyle="--",
              label="Wannier interp.")
    ax_d.set_xlim(0, max(d_dos_ref[mask_ref].max(), d_dos_w[mask_w].max()) * 1.15)
    ax_d.legend(loc="upper right", fontsize=8)
else:
    ax_d.text(0.5, 0.5, "DOS comparison\nnot available\n(file missing)",
              transform=ax_d.transAxes, ha="center", va="center",
              fontsize=9, color="gray")
    ax_d.set_xlim(0, 10)

ax_d.axhline(0, color="#888", linewidth=0.9, linestyle=":", zorder=1)
ax_d.set_xlabel(r"DOS (states eV$^{-1}$ cell$^{-1}$)")
ax_d.tick_params(axis="y", labelleft=False)
ax_d.tick_params(axis="y", which="both", left=True, right=True)
ax_d.yaxis.set_minor_locator(AutoMinorLocator(2))
ax_d.xaxis.set_minor_locator(AutoMinorLocator(2))

out_pdf = os.path.join(DIR, f"{CASE}_{PHASE}_wannier_vs_wien2k.pdf")
out_png = out_pdf.replace(".pdf", ".png")
fig.savefig(out_pdf, format="pdf")
fig.savefig(out_png, format="png", dpi=300)
if PHASE == "pbe":
    fig.savefig(os.path.join(DIR, f"{CASE}_wannier_vs_wien2k.pdf"), format="pdf")
    fig.savefig(os.path.join(DIR, f"{CASE}_wannier_vs_wien2k.png"), format="png", dpi=300)
plt.close(fig)

print(f"\nSaved → {out_pdf}")
print(f"Saved → {out_png}")
state_file = os.path.join(DIR, "wien2k_workflow_state.json")
if os.path.isfile(state_file):
    try:
        import json
        with open(state_file) as fh:
            data = json.load(fh)
        data.setdefault("status", {})["plots"] = "completed"
        with open(state_file, "w") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
    except Exception:
        pass
