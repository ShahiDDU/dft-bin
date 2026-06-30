#!/usr/bin/env python3
"""
compare_wien2k_vasp.py — side-by-side band-structure comparison of a WIEN2k
calculation vs a VASP/VASPKIT calculation, for the same material on the same
high-symmetry k-path (different k-point counts handled).

Usage:
    python3 compare_wien2k_vasp.py WIEN_DIR VASP_DIR LABEL OUT_PREFIX [EMIN EMAX]

Example:
    python3 compare_wien2k_vasp.py \\
        /home/shahi/WIEN2k/ZrTe5_Amb_repeat/ZrTe5_Amb_repeat_pbe \\
        /home/shahi/Dropbox/Linux/VASP/ZrTe5/ZrTe5/ZrTe5_bulk/P0/04_band \\
        "ZrTe5 ambient — PBE" \\
        /home/shahi/WIEN2k/ZrTe5_Amb_repeat/cmp_pbe_vs_vasp

Reads:
    WIEN_DIR/<case>.spaghetti_ene  — bands in eV vs EF=0
    WIEN_DIR/<case>.scf            — for EF (just for printout)
    WIEN_DIR/../<case>.klist_band  — for high-sym labels (case auto-detected from save-dir name)
    VASP_DIR/BAND.dat              — k_dist, absolute E in eV
    VASP_DIR/FERMI_ENERGY          — for EF subtraction
    VASP_DIR/KLABELS               — for VASP high-sym labels
    VASP_DIR/BAND_GAP              — for VBM/CBM/gap printout

Writes:
    OUT_PREFIX.pdf, OUT_PREFIX.png — side-by-side panels
"""
import sys, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

matplotlib.rcParams.update({
    "font.family":   "DejaVu Serif",
    "font.size":     10,
    "axes.labelsize":11,
    "axes.titlesize":12,
    "lines.linewidth": 0.7,
    "xtick.direction":"in", "ytick.direction":"in",
    "xtick.major.size":4, "ytick.major.size":4,
    "xtick.minor.size":2, "ytick.minor.size":2,
    "axes.linewidth": 0.9,
    "savefig.dpi":   300, "savefig.bbox": "tight",
})

def parse_wien2k_spaghetti(path):
    """Returns (k_dist, bands) from WIEN2k case.spaghetti_ene.
    Energies are already in eV with EF=0."""
    bands, cur = [], []
    k_dist = None
    with open(path) as f:
        for ln in f:
            s = ln.strip()
            if s.startswith("bandindex"):
                if cur:
                    arr = np.array(cur)
                    bands.append(arr[:, 4])
                    if k_dist is None: k_dist = arr[:, 3]
                cur = []
                continue
            if not s: continue
            v = s.split()
            if len(v) >= 5:
                cur.append([float(x) for x in v[:5]])
    if cur:
        arr = np.array(cur)
        bands.append(arr[:, 4])
        if k_dist is None: k_dist = arr[:, 3]
    return k_dist, np.array(bands)  # bands shape (n_bands, n_kpts)

def parse_wien_klist_labels(path):
    """Return list of (k_index, label) where label is non-empty."""
    labels = []
    idx = 0
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip()
            if not ln or ln.strip() == "END": continue
            if ln[0] != " ":
                lab = ln.split()[0]
                lab = lab.replace("GAMMA", r"$\Gamma$").replace("X_1", r"$X_1$").replace("A_1", r"$A_1$")
                labels.append((idx, lab))
            idx += 1
    return labels

def parse_vasp_band(path):
    """Read VASPKIT BAND.dat. Returns (k_dist, bands [n_bands × n_kpts])."""
    bands, cur = [], []
    k_dist = None
    nkpts = nbands = None
    with open(path) as f:
        for ln in f:
            s = ln.strip()
            if s.startswith("# NKPTS"):
                m = re.search(r":\s*(\d+)\s+(\d+)", s)
                if m: nkpts, nbands = int(m.group(1)), int(m.group(2))
                continue
            if s.startswith("# Band-Index"):
                if cur:
                    arr = np.array(cur)
                    bands.append(arr[:, 1])
                    if k_dist is None: k_dist = arr[:, 0]
                cur = []
                continue
            if not s or s.startswith("#"): continue
            v = s.split()
            if len(v) >= 2:
                cur.append([float(v[0]), float(v[1])])
    if cur:
        arr = np.array(cur)
        bands.append(arr[:, 1])
        if k_dist is None: k_dist = arr[:, 0]
    return k_dist, np.array(bands)

def parse_vasp_klabels(path):
    """Return list of (k_dist, label)."""
    out = []
    with open(path) as f:
        for ln in f:
            v = ln.split()
            if len(v) == 2:
                try:
                    d = float(v[1])
                except ValueError:
                    continue
                lab = v[0].replace("Gamma", r"$\Gamma$").replace("X_1", r"$X_1$").replace("A_1", r"$A_1$")
                out.append((d, lab))
    return out

def parse_vasp_fermi(path):
    with open(path) as f:
        for ln in f:
            s = ln.strip()
            if s.startswith("#"): continue
            v = s.split()
            if v:
                return float(v[0])
    raise RuntimeError(f"No EF in {path}")

def parse_vasp_gap(path):
    """Returns dict with vbm, cbm, gap, fermi."""
    out = {}
    with open(path) as f:
        for ln in f:
            m = re.match(r"\s*(.+?):\s+(.+?)\s*$", ln.strip("|+- "))
            if m:
                k, v = m.group(1).strip(), m.group(2).strip()
                if "Band Gap" in k:
                    try: out["gap"] = float(v)
                    except: pass
                elif "VBM" in k and "Eigenvalue" in k:
                    try: out["vbm"] = float(v)
                    except: pass
                elif "CBM" in k and "Eigenvalue" in k:
                    try: out["cbm"] = float(v)
                    except: pass
                elif "Fermi Energy" in k:
                    try: out["fermi"] = float(v)
                    except: pass
                elif "Band Character" in k:
                    out["character"] = v
    return out

def compute_gap_from_bands(bands):
    """Indirect gap from EF=0-shifted bands. Returns (vbm, cbm, gap, metallic)."""
    vbm = -1e9; cbm = +1e9
    for b in bands:
        if b.max() < 0:
            vbm = max(vbm, b.max())
        elif b.min() > 0:
            cbm = min(cbm, b.min())
    if vbm > -1e8 and cbm < 1e8:
        return vbm, cbm, cbm - vbm, False
    return None, None, None, True

def main():
    if len(sys.argv) < 5:
        print(__doc__); sys.exit(1)
    wien_dir, vasp_dir, label, out_prefix = sys.argv[1:5]
    EMIN = float(sys.argv[5]) if len(sys.argv) > 5 else -2.0
    EMAX = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0

    # Auto-detect WIEN2k case from save dir name (e.g., ZrTe5_Amb_repeat_pbe → case=ZrTe5_Amb_repeat)
    save_basename = os.path.basename(wien_dir.rstrip("/"))
    parent = os.path.dirname(wien_dir.rstrip("/"))
    # Try to detect case by stripping common phase suffixes
    case = save_basename
    for suf in ("_pbe_mbj_soc", "_pbe_mbj", "_pbe_soc", "_pbe"):
        if case.endswith(suf):
            case = case[:-len(suf)]; break

    wien_spag = os.path.join(wien_dir, f"{case}.spaghetti_ene")
    wien_klist = os.path.join(parent, f"{case}.klist_band")
    print(f"WIEN2k:  case={case}  spag={wien_spag}")
    print(f"VASP:    {vasp_dir}")

    wien_kd, wien_bands = parse_wien2k_spaghetti(wien_spag)
    print(f"  WIEN2k: {wien_bands.shape[0]} bands × {wien_bands.shape[1]} k-pts; range [{wien_bands.min():.2f}, {wien_bands.max():.2f}] eV")
    wien_labels = parse_wien_klist_labels(wien_klist) if os.path.isfile(wien_klist) else []

    vasp_kd, vasp_bands = parse_vasp_band(os.path.join(vasp_dir, "BAND.dat"))
    vasp_ef = parse_vasp_fermi(os.path.join(vasp_dir, "FERMI_ENERGY"))
    vasp_bands = vasp_bands - vasp_ef  # shift to EF=0
    print(f"  VASP:   {vasp_bands.shape[0]} bands × {vasp_bands.shape[1]} k-pts; EF = {vasp_ef:.4f} eV")
    vasp_labels = parse_vasp_klabels(os.path.join(vasp_dir, "KLABELS"))

    # Gaps
    vbm_w, cbm_w, gap_w, met_w = compute_gap_from_bands(wien_bands)
    vasp_gap_info = parse_vasp_gap(os.path.join(vasp_dir, "BAND_GAP"))

    # ── Plot ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)

    # Left: WIEN2k
    ax = axes[0]
    for b in wien_bands:
        ax.plot(wien_kd, b, color="#1a4d8b", lw=0.7)
    ax.axhline(0, color="#888", lw=0.6, ls=":")
    if wien_labels:
        ticks = [wien_kd[i] for i, _ in wien_labels if i < len(wien_kd)]
        labs = [lab for _, lab in wien_labels]
        ax.set_xticks(ticks); ax.set_xticklabels(labs, fontweight="bold")
        for t in ticks:
            ax.axvline(t, color="#bbb", lw=0.4)
    ax.set_xlim(wien_kd.min(), wien_kd.max())
    ax.set_ylim(EMIN, EMAX)
    ax.set_ylabel(r"$E - E_F$ (eV)")
    ax.set_title(f"WIEN2k FP-LAPW  ({wien_bands.shape[1]} k-pts)")
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(top=True, right=True, which="both")
    if not met_w and gap_w is not None:
        ax.text(0.98, 0.02, f"$E_g$ = {gap_w*1000:.0f} meV (indirect)",
                ha="right", va="bottom", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff8dc", ec="#aaa"))

    # Right: VASP
    ax = axes[1]
    for b in vasp_bands:
        ax.plot(vasp_kd, b, color="#b22222", lw=0.7)
    ax.axhline(0, color="#888", lw=0.6, ls=":")
    if vasp_labels:
        ticks = [d for d, _ in vasp_labels]
        labs = [lab for _, lab in vasp_labels]
        ax.set_xticks(ticks); ax.set_xticklabels(labs, fontweight="bold")
        for t in ticks:
            ax.axvline(t, color="#bbb", lw=0.4)
    ax.set_xlim(vasp_kd.min(), vasp_kd.max())
    ax.set_title(f"VASP PAW  ({vasp_bands.shape[1]} k-pts)")
    ax.tick_params(top=True, right=True, which="both", labelleft=False)
    if "gap" in vasp_gap_info:
        char = vasp_gap_info.get("character", "")
        ax.text(0.98, 0.02, f"$E_g$ = {vasp_gap_info['gap']*1000:.1f} meV ({char})",
                ha="right", va="bottom", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff8dc", ec="#aaa"))

    fig.suptitle(label, y=0.99, fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_pdf = out_prefix + ".pdf"
    out_png = out_prefix + ".png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=300)
    print(f"\nSaved → {out_pdf}")
    print(f"Saved → {out_png}")

    # Summary
    print("\n=== Gap comparison ===")
    if gap_w is not None:
        print(f"  WIEN2k indirect gap : {gap_w*1000:8.1f} meV   (VBM={vbm_w:+.4f}, CBM={cbm_w:+.4f} eV vs EF=0)")
    else:
        print(f"  WIEN2k              : metallic / no gap")
    if "gap" in vasp_gap_info:
        print(f"  VASP                : {vasp_gap_info['gap']*1000:8.1f} meV   ({vasp_gap_info.get('character','')})")
        print(f"      VBM (abs)       : {vasp_gap_info.get('vbm','?')} eV")
        print(f"      CBM (abs)       : {vasp_gap_info.get('cbm','?')} eV")
        print(f"      EF  (abs)       : {vasp_gap_info.get('fermi','?')} eV")
    if gap_w is not None and "gap" in vasp_gap_info:
        delta = (gap_w - vasp_gap_info['gap']) * 1000
        print(f"  Δ (WIEN2k - VASP)   : {delta:+.1f} meV")

if __name__ == "__main__":
    main()
