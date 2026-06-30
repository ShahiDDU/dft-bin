#!/usr/bin/env python3
"""
07_plot_element_projected.py — Publication-ready band + DOS with ELEMENT-resolved
character (fat bands colored by element + element-projected DOS curves).

Reads:
  ${CASE}.qtl              — per-band, per-k atom × orbital weights (from lapw2 -qtl)
  ${CASE}.dos*ev           — partial DOS files (from tetra after gen_case_int.py)
  ${CASE}.dos_legend.txt   — mapping dosNev → (atom, orbital, label, element)
  ${CASE}.scf              — Fermi energy
  ${CASE}.klist_band       — high-symmetry tick labels

Usage:
  python3 07_plot_element_projected.py [CASE] [LABEL]
  # CASE auto-detected from cwd. LABEL appended to filename.

Output:
  ${CASE}_${LABEL}_element_band_dos.{pdf,png}

Algorithm:
  Bands → for each (band, k) sum qtl weights over atoms-of-element:
          weight_Te(b,k) = qtl_atom1_tot(b,k) + qtl_atom2_tot(b,k) + qtl_atom3_tot(b,k)
          weight_Zr(b,k) = qtl_atom4_tot(b,k)
          fraction_Te(b,k) = weight_Te / (weight_Te + weight_Zr + interstitial)
          color = blend Te-blue and Zr-red by fraction
  DOS  → group dos*ev by element (sum tot of all atoms of same element).
"""
import sys, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import AutoMinorLocator
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

matplotlib.rcParams.update({
    "font.family":     "DejaVu Serif",
    "font.size":       10,
    "axes.labelsize":  11,
    "axes.linewidth":  0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "savefig.dpi":     300,
    "savefig.bbox":    "tight",
})

DIR    = os.path.dirname(os.path.abspath(__file__))
CASE   = sys.argv[1] if len(sys.argv) > 1 else os.path.basename(DIR)
LABEL  = sys.argv[2] if len(sys.argv) > 2 else "element"

PLOT_EMIN = float(os.environ.get("PLOT_EMIN", -2.0))
PLOT_EMAX = float(os.environ.get("PLOT_EMAX",  2.0))

# Per-element colors (extend as needed for other materials)
ELEMENT_COLORS = {
    "Te": "#1F77B4",   # blue
    "Zr": "#D62728",   # red
    "Ti": "#D62728",
    "Hf": "#D62728",
    "Bi": "#2CA02C",
    "Sb": "#9467BD",
}
ELEMENT_FALLBACK = "#7F7F7F"   # gray for unknown


# ─── Parsers ────────────────────────────────────────────────────────────────
def path_in(name, search_dirs=None):
    """Return path of ${CASE}.<name> looking in DIR + optional save dirs."""
    for d in [DIR] + (search_dirs or []):
        p = os.path.join(d, f"{CASE}.{name}")
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return None


def parse_legend(legend_path):
    """Return dict { dos_index (1-based) : {atom, col, label, element} }"""
    legend = {}
    if not legend_path or not os.path.isfile(legend_path):
        return legend
    with open(legend_path) as f:
        for line in f:
            m = re.match(r'\s*dos(\d+)ev\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)', line)
            if m:
                n, atom, col, lab, elem = m.groups()
                legend[int(n)] = {
                    "atom": int(atom), "col": int(col),
                    "label": lab, "element": elem,
                }
    return legend


def parse_struct_atoms(fname):
    """Return list of (atom_idx, element) for each inequivalent atom."""
    atoms = []
    cur = None
    with open(fname) as f:
        for line in f:
            m = re.match(r'\s*ATOM\s+-?(\d+):', line)
            if m:
                cur = int(m.group(1))
            m2 = re.match(r'^([A-Za-z][A-Za-z0-9]*)\s+NPT', line)
            if m2 and cur is not None:
                name = m2.group(1)
                element = re.sub(r'\d+$', '', name)
                atoms.append((cur, element))
                cur = None
    return atoms


def parse_klist_band(fname):
    labels = []
    idx = 0
    with open(fname) as f:
        for line in f:
            line = line.rstrip()
            if not line or line.strip() == "END": continue
            if line[0] != " ":
                lab = line.split()[0].replace("GAMMA", r"$\Gamma$")
                labels.append((idx, lab))
            idx += 1
    return labels


def parse_spaghetti(fname):
    """Returns (k_dist, bands_list_of_arrays)."""
    bands, current = [], []
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if line.startswith("bandindex"):
                if current:
                    bands.append(np.array(current))
                current = []; continue
            if not line: continue
            v = line.split()
            if len(v) >= 5:
                current.append((float(v[3]), float(v[4])))
    if current:
        bands.append(np.array(current))
    if not bands:
        return None, []
    k_dist = bands[0][:, 0]
    band_E = [b[:, 1] for b in bands]
    return k_dist, band_E


def parse_qtl(fname, n_atoms):
    """Parse case.qtl. For each band: list of dicts mapping
    {atom_idx -> array of length n_kpts of total weight}.
    Returns: dict band_idx (1-based) -> { atom_idx -> [w_k0, w_k1, ...] }
    plus n_kpts inferred from data.
    The qtl format: per band, per k-point, (n_atoms+1) lines.
    Each atom line: energy atom_idx tot s p PX PY PZ d DZ2 DX2Y2 DXY DXZ DYZ f
    The last 'atom' (n_atoms+1) is the interstitial (tot only)."""
    if not fname or not os.path.isfile(fname):
        return {}, 0
    qtl_data = {}
    band = None
    with open(fname) as f:
        for line in f:
            s = line.strip()
            if s.startswith("BAND"):
                m = re.search(r'BAND\s+(\d+)', s)
                if m:
                    band = int(m.group(1))
                    qtl_data.setdefault(band, {a: [] for a in range(1, n_atoms+2)})
                continue
            if band is None:
                continue
            v = s.split()
            if len(v) < 3:
                continue
            try:
                atom_idx = int(v[1])
                tot = float(v[2])
            except ValueError:
                continue
            if atom_idx in qtl_data[band]:
                qtl_data[band][atom_idx].append(tot)
    # Convert to arrays
    n_kpts = 0
    for b in qtl_data:
        for a in qtl_data[b]:
            qtl_data[b][a] = np.array(qtl_data[b][a])
            n_kpts = max(n_kpts, len(qtl_data[b][a]))
    return qtl_data, n_kpts


def parse_dos(fname):
    """Backward-compat wrapper: returns (energy, first_DOS_column) only.
    For multi-column DOS files use parse_dos_multi() instead."""
    e, all_cols, _ = parse_dos_multi(fname)
    if not all_cols:
        return np.array(e), np.array([])
    return np.array(e), np.array(all_cols[0])


def parse_dos_multi(fname):
    """Returns (energy, list_of_dos_columns, list_of_column_labels).

    Handles WIEN2k's multi-column dos*ev format: each file has up to NDOS
    cases packed as columns (default NDOS=7). The header line names the
    columns, e.g. '# ENERGY  total-DOS  1:total  1:s  1:p  1:d  2:total  2:s'."""
    energy = []
    cols   = None      # list of lists, one per DOS column
    labels = []        # column labels parsed from header
    with open(fname) as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                # Header line that starts with "# ENERGY" carries the labels
                if "ENERGY" in stripped.upper():
                    parts = stripped.lstrip("#").split()
                    if len(parts) >= 2:
                        labels = parts[1:]   # everything after "ENERGY"
                continue
            v = stripped.split()
            if len(v) < 2:
                continue
            try:
                e = float(v[0])
                vals = [float(x) for x in v[1:]]
            except ValueError:
                continue
            energy.append(e)
            if cols is None:
                cols = [[] for _ in range(len(vals))]
            for i, x in enumerate(vals):
                if i < len(cols):
                    cols[i].append(x)
    if cols is None:
        return np.array(energy), [], []
    arrays = [np.array(c) for c in cols]
    # Pad labels list if missing
    while len(labels) < len(arrays):
        labels.append(f"col{len(labels)+1}")
    return np.array(energy), arrays, labels[:len(arrays)]


# ─── Plotting helpers ──────────────────────────────────────────────────────
def colored_band_segments(k, E, fractions_per_element, element_colors):
    """Build a LineCollection where each segment between consecutive k-points
    is colored by the dominant element fraction at the band+k mid-point."""
    pts = np.array([k, E]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    # compute mid-segment color: blend by element fractions
    elements = list(element_colors.keys())
    colors = np.zeros((len(segs), 4))
    for i in range(len(segs)):
        c = np.zeros(3)
        s = 0
        for e in elements:
            f = 0.5 * (fractions_per_element[e][i] + fractions_per_element[e][i+1])
            rgb = matplotlib.colors.to_rgb(element_colors[e])
            c += f * np.array(rgb)
            s += f
        if s > 0:
            c /= s
        else:
            c = np.array(matplotlib.colors.to_rgb("#888888"))
        colors[i] = (c[0], c[1], c[2], 0.95)
    lc = LineCollection(segs, colors=colors, linewidths=1.0, capstyle="round")
    return lc


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    # Locate input files. If running from a save dir context (no qtl in cwd),
    # also look in CASE_<phase>/ subdirs.
    qtl_path  = path_in("qtl")
    spag_path = path_in("spaghetti_ene")
    legend_path = path_in("dos_legend.txt")
    klist_path = path_in("klist_band")
    scf_path = path_in("scf")
    struct_path = path_in("struct")

    if not (spag_path and klist_path and struct_path):
        sys.exit(f"ERROR: missing required files (spaghetti_ene, klist_band, struct)")

    atoms = parse_struct_atoms(struct_path)
    n_atoms = len(atoms)
    elements = sorted(set(e for _, e in atoms))
    print(f"Atoms: {atoms}")
    print(f"Elements: {elements}")

    element_colors = {e: ELEMENT_COLORS.get(e, ELEMENT_FALLBACK) for e in elements}

    # Group atoms by element for sum
    atoms_of = {e: [a for a, ee in atoms if ee == e] for e in elements}
    print(f"Atoms-by-element: {atoms_of}")

    # Bands
    k_dist, bands = parse_spaghetti(spag_path)
    if not bands:
        sys.exit(f"ERROR: no bands parsed from {spag_path}")
    n_bands = len(bands)
    n_kpts  = len(k_dist)
    print(f"Bands: {n_bands}  k-points: {n_kpts}")

    # qtl (atom-projected weights)
    qtl_data, qtl_nk = parse_qtl(qtl_path, n_atoms)
    if qtl_data:
        print(f"Parsed qtl for {len(qtl_data)} bands × {qtl_nk} k-points")
        # qtl k-points for band data may be different (band path uses klist_band)
        # we will resample qtl to match spaghetti k-points using nearest-index
    else:
        print("Note: no qtl data — bands will be plotted without element coloring.")

    # Partial DOS
    legend = parse_legend(legend_path)
    dos_files = sorted(
        [(int(re.search(r'dos(\d+)ev', f).group(1)), os.path.join(DIR, f))
         for f in os.listdir(DIR)
         if re.match(rf"{re.escape(CASE)}\.dos\d+ev$", f)],
        key=lambda x: x[0]
    )
    if not dos_files:
        # also try save dir if running from cwd-with-only-results-elsewhere
        pass
    print(f"Found {len(dos_files)} dos*ev files; legend has {len(legend)} entries")

    # Sum DOS per element by walking ALL columns of ALL dos*ev files.
    # WIEN2k packs up to NDOS=7 cases per dos*ev file as separate columns.
    # Header format: '# ENERGY  total-DOS  1:total  1:s  1:p  1:d  ...'
    # We sum the 'total' column per atom (label like '<atom_idx>:total').
    # Map atom_idx -> element via the struct atoms list.
    atom_to_element = {a: e for a, e in atoms}
    dos_energy = None
    dos_per_element = {e: None for e in elements}
    dos_total = None
    for n, fp in dos_files:
        e_arr, col_arrays, col_labels = parse_dos_multi(fp)
        if dos_energy is None or len(e_arr) > len(dos_energy):
            dos_energy = e_arr
        for col_data, col_label in zip(col_arrays, col_labels):
            label_clean = col_label.strip()
            if label_clean.lower() == "total-dos":
                if dos_total is None:
                    dos_total = col_data.copy()
                continue
            # Match per-atom 'total' columns: '<atom_idx>:total'
            m = re.match(r'^(\d+):total$', label_clean)
            if m:
                aidx = int(m.group(1))
                ele = atom_to_element.get(aidx)
                if ele and ele in dos_per_element:
                    if dos_per_element[ele] is None:
                        dos_per_element[ele] = np.zeros_like(col_data)
                    n_min = min(len(dos_per_element[ele]), len(col_data))
                    dos_per_element[ele][:n_min] = dos_per_element[ele][:n_min] + col_data[:n_min]

    # ── Figure ───────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(11, 5.5))
    gs  = GridSpec(1, 2, width_ratios=[3, 1], wspace=0.04, figure=fig)
    ax_b = fig.add_subplot(gs[0])
    ax_d = fig.add_subplot(gs[1], sharey=ax_b)

    # Band panel
    if qtl_data:
        # For each band, compute fraction-of-element along k.
        # qtl k-grid may differ from band k-grid in length — use same indexing if equal,
        # else resample by linear interpolation in band index.
        for bidx in range(1, n_bands+1):
            E = bands[bidx-1]
            if bidx not in qtl_data:
                ax_b.plot(k_dist, E, color="#777777", lw=0.5, alpha=0.7)
                continue
            # Get atom-tot weights for this band
            atom_w = qtl_data[bidx]
            # Sum per element + interstitial
            element_w = {e: np.zeros(n_kpts) for e in elements}
            interstitial = np.zeros(n_kpts)
            for ele in elements:
                for a in atoms_of[ele]:
                    src = atom_w.get(a, np.zeros(n_kpts))
                    if len(src) != n_kpts:
                        # qtl may have different k count than spaghetti — resample
                        src = np.interp(np.linspace(0, 1, n_kpts),
                                        np.linspace(0, 1, max(len(src), 1)),
                                        src) if len(src) > 0 else np.zeros(n_kpts)
                    element_w[ele] = element_w[ele] + src
            # interstitial = atom n_atoms+1
            inter_src = atom_w.get(n_atoms+1, np.zeros(n_kpts))
            if len(inter_src) != n_kpts:
                inter_src = np.interp(np.linspace(0, 1, n_kpts),
                                      np.linspace(0, 1, max(len(inter_src), 1)),
                                      inter_src) if len(inter_src) > 0 else np.zeros(n_kpts)
            interstitial = inter_src
            # Total (including interstitial)
            total = sum(element_w[e] for e in elements) + interstitial
            total[total < 1e-9] = 1e-9
            fractions = {e: element_w[e] / total for e in elements}
            lc = colored_band_segments(k_dist, E, fractions, element_colors)
            ax_b.add_collection(lc)
    else:
        for E in bands:
            ax_b.plot(k_dist, E, color="#2C3E50", lw=0.5)

    ax_b.axhline(0, color="black", lw=0.6, ls=":", alpha=0.7)
    ax_b.set_xlim(k_dist[0], k_dist[-1])
    ax_b.set_ylim(PLOT_EMIN, PLOT_EMAX)
    ax_b.set_ylabel("E − E$_F$ (eV)")
    ax_b.tick_params(which="both", direction="in")
    ax_b.yaxis.set_minor_locator(AutoMinorLocator(2))

    hs_ticks = parse_klist_band(klist_path)
    if hs_ticks:
        positions = [k_dist[idx] for idx, _ in hs_ticks if idx < n_kpts]
        labels    = [lab for idx, lab in hs_ticks if idx < n_kpts]
        ax_b.set_xticks(positions)
        ax_b.set_xticklabels(labels, fontweight="bold")
        for p in positions:
            ax_b.axvline(p, color="gray", lw=0.4, alpha=0.4)

    # DOS panel
    dos_xmax = 0
    if dos_total is not None and dos_energy is not None:
        m = (dos_energy >= PLOT_EMIN) & (dos_energy <= PLOT_EMAX)
        ax_d.fill_betweenx(dos_energy[m], 0, dos_total[m],
                           color="#444444", alpha=0.25, label="Total")
        ax_d.plot(dos_total[m], dos_energy[m], color="#222222", lw=0.7)
        dos_xmax = max(dos_xmax, dos_total[m].max() if dos_total[m].size else 0)
    for ele in elements:
        if dos_per_element[ele] is not None:
            m = (dos_energy >= PLOT_EMIN) & (dos_energy <= PLOT_EMAX)
            color = element_colors[ele]
            ax_d.plot(dos_per_element[ele][m], dos_energy[m],
                      color=color, lw=1.1, label=ele)
            dos_xmax = max(dos_xmax, dos_per_element[ele][m].max()
                           if dos_per_element[ele][m].size else 0)

    ax_d.axhline(0, color="black", lw=0.6, ls=":", alpha=0.7)
    ax_d.set_xlim(0, dos_xmax * 1.05 if dos_xmax > 0 else 1)
    ax_d.tick_params(axis="y", labelleft=False)
    ax_d.set_xlabel("DOS (states/eV)")
    ax_d.tick_params(which="both", direction="in")
    ax_d.legend(loc="upper right", fontsize=8, framealpha=0.85)
    ax_d.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax_d.yaxis.set_minor_locator(AutoMinorLocator(2))

    # Title with element-color legend hint
    title_parts = [f"{CASE}/{LABEL}"]
    for ele in elements:
        title_parts.append(f"{ele}={element_colors[ele]}")
    fig.suptitle(f"{CASE} — {LABEL}: bands colored by element character + element-projected DOS",
                 fontsize=11, fontweight="bold", y=0.995)

    out_pdf = os.path.join(DIR, f"{CASE}_{LABEL}_element_band_dos.pdf")
    out_png = out_pdf.replace(".pdf", ".png")
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=300)
    plt.close(fig)
    print(f"\nSaved → {out_pdf}")
    print(f"Saved → {out_png}")


if __name__ == "__main__":
    main()
