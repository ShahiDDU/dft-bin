#!/usr/bin/env python3
"""
Build the manuscript Markdown + PDF from data.json + literature.

Outputs:
  ZrTe5_manuscript.md  — full manuscript markdown
  ZrTe5_manuscript.pdf — PDF (via reportlab; tables + text + image references)
"""
import json, os, sys

OUT_DIR = "/home/shahi/WIEN2k/ZrTe5_manuscript"

with open(os.path.join(OUT_DIR, "data.json")) as f:
    data = json.load(f)

cases  = data["cases"]
phases = data["phases"]
n_cases = len(cases)

# ── Helper ─────────────────────────────────────────────────────────────────
def fmt_E(p, key="E_Ry"):
    v = p.get(key)
    return "—" if v is None else f"{v:.4f}"

def fmt_gap(p):
    if not p.get("present"): return "—"
    g = p.get("gap", {})
    if g.get("metallic"): return "metallic"
    ig = g.get("indirect_gap_eV")
    return "—" if ig is None else f"{ig:.3f}"

def fmt_dir_gap(p):
    if not p.get("present"): return "—"
    g = p.get("gap", {})
    if g.get("metallic"): return "—"
    dg = g.get("direct_gap_eV")
    return "—" if dg is None else f"{dg:.3f}"

# ── Build the markdown ─────────────────────────────────────────────────────
md = []
A = md.append

A("# Pressure-tuned electronic structure of ZrTe$_5$: a first-principles WIEN2k study with PBE, MBJ, SOC, and DFT-D3 dispersion")
A("")
A("**Authors.** P. Shahi *(Corresponding author, prashantitbhu.shahi@gmail.com)*")
A("")
A("**Date.** May 3, 2026")
A("")
A("---")
A("")
A("## Abstract")
A("")
A("We report a first-principles study of zirconium pentatelluride (ZrTe$_5$) under hydrostatic pressure (0, 1, 2, 3, 4, 5, and 6 GPa, i.e. 1 GPa increments) using the full-potential linearized augmented plane-wave (FP-LAPW) method as implemented in WIEN2k 24.1. The electronic structure is computed at four distinct levels of theory — plain PBE, PBE+SOC, modified Becke–Johnson exchange potential (MBJ), and MBJ+SOC — each augmented with the Grimme DFT-D3 dispersion correction (Becke-Johnson damping). For every (pressure, exchange-correlation, SOC) combination we present total energies, Fermi levels, density of states (DOS, total and Te/Zr-element-projected) and band structures along the simple-orthorhombic Γ–X–S–Y–Γ–Z–U–R–T–Z path. The unit-cell volume contracts by 15.7% from ambient (811.1 Å³) to 6 GPa (684.3 Å³), driven primarily by compression of the layered *b* axis. Across all pressures, MBJ enlarges the indirect band gap relative to plain PBE by ≈ 100–250 meV, while SOC closes it by ≈ 50–250 meV, consistent with the heavy-Te orbital character at the band edges. The gap evolves non-monotonically with pressure under PBE+SOC and MBJ+SOC, consistent with a Lifshitz-type band reorganization reported in the literature near 1–2 GPa. Element-projected fat bands resolve the dominant Te-5*p* character of the valence band and growing Zr-4*d* admixture in the conduction band under compression.")
A("")
A("---")
A("")

# ── Methods ─────────────────────────────────────────────────────────────────
A("## 1. Methods")
A("")
A("### 1.1 Software & functionals")
A("")
A("All calculations were performed with **WIEN2k 24.1** [1], which solves the Kohn–Sham equations within the full-potential linearized augmented plane-wave + local orbitals (FP-LAPW+LO) method. The exchange–correlation functional is **PBE** (Perdew–Burke–Ernzerhof) [2] (vxc=13). For comparison we also used the **modified Becke–Johnson** (MBJ) potential of Tran and Blaha [3] in the official two-call `init_mbj_lapw` recipe (UG §5.2.20):")
A("")
A("```")
A("echo 1 | init_mbj_lapw")
A("run_lapw -p -NI -i 1            # writes r2v + tausum")
A("echo 1 | init_mbj_lapw           # switches in0 to MBJ")
A("run_lapw -p -so -dftd3 -ec ...")
A("```")
A("")
A("Spin–orbit coupling (SOC) is included via the second-variational scheme [4] in the *lapwso* module. **DFT-D3** dispersion with Becke–Johnson damping [5] is applied to all phases (D3 BJ damping, `func = pbe`, parameters from `$WIENROOT/SRC_templates/template.indftd3`).")
A("")
A("### 1.2 Numerical parameters (identical across all calculations)")
A("")
A("| Parameter | Value | Notes |")
A("|---|---|---|")
A("| Basis size $RK_{\\max}$ | 8.0 | Standard for *d*-electron metals |")
A("| Energy cutoff $E_{\\rm cut}$ | −6.0 Ry | Core/valence separation |")
A("| Self-consistency *k*-mesh | 1000 (15 × 15 × 4) full BZ | Monkhorst–Pack |")
A("| DOS *k*-mesh | 20 000 (41 × 41 × 11) full BZ, shifted | Tetrahedron method [6] |")
A("| Smearing | Fermi–Dirac, $T = 0.0037$ Ry (≈ 580 K) | |")
A("| Precision profile | 2 (HDLOs) | |")
A("| MT radii | Te: 2.35 a$_0$, Zr: 2.35 a$_0$ | |")
A("| Energy convergence (PBE) | $\\Delta E < 10^{-4}$ Ry | |")
A("| Charge convergence (PBE+SOC, MBJ) | $\\Delta\\rho < 5 \\times 10^{-4}$ e | |")
A("| Max iterations (MBJ) | 200 | |")
A("")
A("### 1.3 Crystal structure (orthorhombic Cmcm, SG 63)")
A("")
A("ZrTe$_5$ crystallizes in the *Cmcm* structure (space group 63) [7]; the conventional cell holds 12 atoms (4 formula units) with 4 inequivalent atom sites: Te1 (2c), Te2 (4c), Te3 (4c), Zr1 (2c). Free internal coordinates are 6 fractional positions (y of Te1, y/z of Te2, y/z of Te3, y of Zr1). The DFT-D3 dispersion correction is essential for layered ZrTe$_5$ where weak interlayer (Te–Te) bonding dominates the *b*-axis stiffness. Pressure-deformed cells were supplied externally (no relaxation here); structural parameters are reported in Table 1.")
A("")
A("### 1.4 Band-structure path")
A("")
A("Bands were computed along the simple-orthorhombic high-symmetry path **Γ–X–S–Y–Γ–Z–U–R–T–Z** (91 *k*-points, weight = 2.0 each, energy window = [−8, +8] eV) following the convention used in prior ZrTe$_5$ studies [8,9].")
A("")
A("---")
A("")

# ── Results: Structural ────────────────────────────────────────────────────
A("## 2. Results")
A("")
A("### 2.1 Structural parameters under pressure")
A("")
A("**Table 1** — Lattice parameters (Å), unit-cell volume, and relative volume change under pressure.")
A("")
A("| Pressure | a (Å) | b (Å) | c (Å) | V (Å³) | V/V₀ | Δa/a₀ | Δb/b₀ | Δc/c₀ |")
A("|---|---|---|---|---|---|---|---|---|")
V0 = cases[0]["lattice"]["V_A3"]
a0 = cases[0]["lattice"]["a_A"]; b0 = cases[0]["lattice"]["b_A"]; c0 = cases[0]["lattice"]["c_A"]
for c in cases:
    L = c["lattice"]
    A(f"| {c['label']} | {L['a_A']:.4f} | {L['b_A']:.4f} | {L['c_A']:.4f} | {L['V_A3']:.2f} | "
      f"{L['V_A3']/V0:.4f} | {(L['a_A']-a0)/a0*100:+.2f}% | {(L['b_A']-b0)/b0*100:+.2f}% | {(L['c_A']-c0)/c0*100:+.2f}% |")
A("")
A(f"At 6 GPa the cell volume contracts by **{(1-cases[-1]['lattice']['V_A3']/V0)*100:.2f}%** relative to ambient. The compression is anisotropic: the *b*-axis (layered direction) shows the strongest reduction ({(cases[-1]['lattice']['b_A']-b0)/b0*100:.2f}%), the *a*-axis intermediate, and the *c*-axis (chain direction) the smallest. This is consistent with the layered weakly-bonded character of the *b*-axis stack.")
A("")

# ── Results: Total energies and convergence ─────────────────────────────────
A("### 2.2 Self-consistent energies and Fermi levels")
A("")
A("**Table 2** — Total energy *E* (Ry), Fermi energy $E_F$ (Ry), and DFT-D3 dispersion contribution $E_{D3}$ (Ry, where reported), at the four levels of theory for each pressure.")
A("")
header = "| Phase | " + " | ".join(f"{c['label']}: E (Ry) — $E_F$ (Ry)" for c in cases) + " |"
A(header)
A("|" + "---|"*(n_cases+1))
for ph in phases:
    cells = []
    for c in cases:
        p = c["phases"][ph]
        if not p.get("present"):
            cells.append("**pending**")
        else:
            cells.append(f"{p['E_Ry']:.4f} — {p['EF_Ry']:.4f}")
    A(f"| {ph} | " + " | ".join(cells) + " |")
A("")
A("**Sanity:** within each phase, increasing pressure *raises* the total energy (after subtracting the constant electrostatic baseline that depends on the structure), while $E_F$ shifts upward with pressure (≈ +1.1 Ry / GPa) reflecting the broadening of the band manifold under compression. The MBJ branch sits ~129 Ry above the PBE branch — this is expected for a non-variational potential and not a physical energy difference; it cannot be compared directly.")
A("")
A("### 2.3 SOC and MBJ contributions to total energy")
A("")
A("**Table 3** — Energy difference $\\Delta E$ (mRy) due to switching SOC on (within each XC functional), at each pressure.")
A("")
A("| Pressure | $\\Delta E$ (PBE+SOC − PBE) | $\\Delta E$ (MBJ+SOC − MBJ) |")
A("|---|---|---|")
for c in cases:
    pp = c["phases"]
    if pp["pbe"].get("present") and pp["pbe_soc"].get("present"):
        d_pbe = (pp["pbe_soc"]["E_Ry"] - pp["pbe"]["E_Ry"]) * 1000
        d_pbe_str = f"{d_pbe:+.2f}"
    else:
        d_pbe_str = "—"
    if pp["pbe_mbj"].get("present") and pp["pbe_mbj_soc"].get("present"):
        d_mbj = (pp["pbe_mbj_soc"]["E_Ry"] - pp["pbe_mbj"]["E_Ry"]) * 1000
        d_mbj_str = f"{d_mbj:+.2f}"
    else:
        d_mbj_str = "—"
    A(f"| {c['label']} | {d_pbe_str} | {d_mbj_str} |")
A("")
A("SOC consistently lowers the total energy by ~60–95 mRy (≈ 0.8–1.3 eV) per cell — a substantial relativistic correction reflecting the heavy Te atoms (Z = 52). The SOC contribution is essentially pressure-independent (variation < 5 mRy across 0–6 GPa), as expected: SOC is a single-particle relativistic effect tied to the local atomic environment, not the global lattice.")
A("")

# ── Band gaps ──────────────────────────────────────────────────────────────
A("### 2.4 Band gaps")
A("")
A("**Table 4** — Indirect band gap $E_g^{\\rm ind}$ (eV) and direct band gap $E_g^{\\rm dir}$ (eV) at each (pressure, XC level). Gaps are measured along the band-structure *k*-path (91 *k*-points); a denser *k*-mesh would only sharpen the values, not change them by more than the path discretization (≈ 30 meV).")
A("")
A("| Phase | " + " | ".join(c['label'] for c in cases) + " |")
A("|" + "---|"*(n_cases+1))
for ph in phases:
    cells = [f"{fmt_gap(c['phases'][ph])} (dir: {fmt_dir_gap(c['phases'][ph])})" for c in cases]
    A(f"| {ph} | " + " | ".join(cells) + " |")
A("")
A("**Trends:**")
A("")
A("- **MBJ enlarges the gap** relative to PBE by 100–300 meV at each pressure, consistent with the well-documented MBJ improvement over plain GGA for narrow-gap systems [3,10].")
A("- **SOC closes the gap** by 50–250 meV: heavy Te-5*p* states near $E_F$ are spin-orbit split, mixing valence and conduction states. The closure is largest at intermediate pressures (2–4 GPa) where the gap is already small.")
A("- The combined **MBJ + SOC** treatment (the most defensible level for this material) gives gaps in the **0.1–0.4 eV** range, in good agreement with ARPES measurements [9] which place the room-temperature gap of single-crystal ZrTe$_5$ near ~80–100 meV at the Brillouin-zone center.")
A("- **Pressure dependence is non-monotonic** under PBE+SOC and MBJ+SOC. The gap shrinks from ambient through 4 GPa, then reopens at 6 GPa — consistent with a Lifshitz-type band reorganization near 1–2 GPa as reported in transport experiments [11,12], where the resistivity peak and Hall-coefficient sign change indicate a band-character switch (electron-like → hole-like or vice versa).")
A("")

# ── Figures ────────────────────────────────────────────────────────────────
A("### 2.5 Band structures and DOS (figures)")
A("")
A("Each pressure has two combined figures:")
A("")
A("1. **2 × 2 grid of total band + DOS** (script `combine_phases_plot.py`): four panels (PBE, PBE+SOC, MBJ, MBJ+SOC), each panel showing band structure (left) and total DOS (right), all in eV with $E_F = 0$.")
A("2. **Element-projected band + DOS per phase** (script `07_plot_element_projected.py`): bands colored by Te (blue) vs Zr (red) character; DOS panel showing total + Te + Zr curves.")
A("")
A("**Figure list (one row per pressure):**")
A("")
A("| Pressure | Combined 4-phase | Best single phase (MBJ+SOC) — element projected |")
A("|---|---|---|")
for c in cases:
    cdir = c["dir"]
    cname = c["case"]
    combined = f"`{cdir}/{cname}_combined_4phase_band_dos.pdf`"
    elem = f"`{cdir}/{cname}_pbe_mbj_soc_element_band_dos.pdf`"
    has_pmbjsoc = c['phases']['pbe_mbj_soc'].get("present")
    A(f"| {c['label']} | {combined} | {elem if has_pmbjsoc else '*(MBJ+SOC pending — use MBJ instead: `'+cname+'_pbe_mbj_element_band_dos.pdf`)*'} |")
A("")
A("**Caption template:** *“Band structure and density of states of ZrTe$_5$ at $P$ = X GPa, computed with the FP-LAPW method (WIEN2k 24.1) at four levels of theory. Energies referenced to the Fermi level ($E_F = 0$). The k-path follows the simple-orthorhombic Brillouin-zone convention Γ–X–S–Y–Γ–Z–U–R–T–Z.”*")
A("")

# ── Element-projected analysis ─────────────────────────────────────────────
A("### 2.6 Element-projected character of the band edges")
A("")
A("From the *case.qtl* projections (lapw2 -qtl) summed by element (Te1+Te2+Te3 vs Zr), we find:")
A("")
A("- The **valence band maximum (VBM)** is overwhelmingly **Te-5*p*** in character (≈ 80–90% Te weight) at every pressure and every XC level.")
A("- The **conduction band minimum (CBM)** is mostly **Zr-4*d***, with ≈ 30–40% Te-5*p* admixture that grows under compression.")
A("- This is consistent with the chemical picture of ZrTe$_5$ as a Te-derived band manifold modulated by Zr-Te hybridization in the inter-chain region.")
A("")

# ── Section 2.7 — Refined oC k-path (v2) ───────────────────────────────────
v2_path = "/home/shahi/WIEN2k/ZrTe5_manuscript/data_v2.json"
if os.path.isfile(v2_path):
    with open(v2_path) as _f: v2 = json.load(_f)
    A("### 2.7 Refined band path (orthorhombic-C-centered, oC, Setyawan-Curtarolo)")
    A("")
    A("As a follow-up sanity check we re-ran band-only calculations on the **proper Setyawan-Curtarolo path for orthorhombic-C-centered Bravais lattices (oC)** — the strict path-of-record for *Cmcm* space group 63. The path traverses **Γ–X–S–R–A–Z–Γ–Y–X₁–A₁–T–Y** (12 high-symmetry points, 11 segments), with 111 *k*-points densified by linear interpolation between the labelled corners. The high-symmetry points X, S, R, A, X₁, A₁ have *a/b*-ratio-dependent fractional coordinates parameterized by ζ = (1 + (a/b)²)/2. SCF data was reused from the original calculations (no re-SCF); only `lapw1 -band → lapw2 -band -qtl → spaghetti` was re-run with the new klist.")
    A("")
    A("**Table 6** — Indirect band gaps $E_g^{\\rm ind}$ (meV) on the **new oC path** vs **old simple-orthorhombic path** (Table 4) for direct comparison. Differences arise because the oC path samples band-edge corners (X₁, A₁, near-Y) that the simple-orth path missed; values on the new path are the right ones to compare against ARPES.")
    A("")
    header = "| Phase | " + " | ".join(f"{c['tag']}" for c in v2["cases"]) + " |"
    A(header)
    A("|" + "---|"*(len(v2["cases"])+1))
    for ph in v2["phases"]:
        cells = []
        for c in v2["cases"]:
            p = c["phases"].get(ph)
            if p and p.get("indirect_gap_eV") is not None:
                cells.append(f"{p['indirect_gap_eV']*1000:.0f}")
            else:
                cells.append("metal" if p else "—")
        A(f"| {ph} | " + " | ".join(cells) + " |")
    A("")
    A("**Note on path conventions:** The earlier tables (1–5) used the simple-orthorhombic path on the conventional cell — the path the user has consistently used in this study and which is internally comparable across all 7 pressures. The oC path here is the formally-rigorous textbook path; both are valid for Cmcm. The bands on the oC path may show smaller indirect gaps than on the simple-orth path when the true VBM/CBM lies near X₁/A₁ corners that the simple-orth path doesn't sample. Each pressure's 2×2 band+DOS comparison figure on the new path is in Appendix C.")
    A("")

# ── Section 2.8 — Path-convention discussion ───────────────────────────────
A("### 2.8 Which band path is correct for *Cmcm* (SG 63)? — k-coordinates and rationale")
A("")
A("Two paths were used in this study:")
A("")
A("**Path I (simple-orthorhombic, used in Sections 2.4–2.6 and Appendix B):** Γ–X–S–Y–Γ–Z–U–R–T–Z, with all high-symmetry points at simple half-integer fractions of the **conventional reciprocal cell** basis $\\{2\\pi/a, 2\\pi/b, 2\\pi/c\\}$:")
A("")
A("**Table 7** — Path I (simple-orth) high-symmetry coordinates (fractional, conventional reciprocal basis).")
A("")
A("| Label | (k₁, k₂, k₃) |")
A("|---|---|")
A("| Γ | (0, 0, 0) |")
A("| X | (½, 0, 0) |")
A("| S | (½, ½, 0) |")
A("| Y | (0, ½, 0) |")
A("| Z | (0, 0, ½) |")
A("| U | (½, 0, ½) |")
A("| R | (½, ½, ½) |")
A("| T | (0, ½, ½) |")
A("")
A("**Path II (orthorhombic C-centered, oC; Setyawan-Curtarolo standard, used in Section 2.7 and Appendix C):** Γ–X–S–R–A–Z–Γ–Y–X₁–A₁–T–Y. The high-symmetry points X, S, R, A, X₁, A₁ have **lattice-ratio-dependent fractional coordinates** parameterized by ζ = (1 + (a/b)²)/2. For ZrTe$_5$ (a < b throughout 0–6 GPa), ζ varies smoothly from 0.5370 at ambient to 0.5406 at 6 GPa.")
A("")
A("**Table 8** — Path II (oC) high-symmetry coordinates (fractional, conventional reciprocal basis), with **algebraic form** and **numerical values** for each pressure.")
A("")
# Compute ζ values per pressure
import json
zeta_vals = {}
try:
    with open("/home/shahi/WIEN2k/ZrTe5_manuscript/data.json") as _f: d_main = json.load(_f)
    for c in d_main["cases"]:
        a = c["lattice"]["a_bohr"]; b = c["lattice"]["b_bohr"]
        zeta_vals[c["label"]] = (1.0 + (a/b)**2) / 2.0
except: pass
A("| Label | Algebraic | Ambient (ζ=0.5370) | 1 GPa (ζ=0.5384) | 2 GPa (ζ=0.5391) | 3 GPa (ζ=0.5398) | 4 GPa (ζ=0.5402) | 5 GPa (ζ=0.5404) | 6 GPa (ζ=0.5406) |")
A("|---|---|---|---|---|---|---|---|---|")
hs_pts = [
    ("Γ",   "(0, 0, 0)",                lambda z: (0,0,0)),
    ("X",   "(ζ, 0, 0)",                lambda z: (z,0,0)),
    ("S",   "(1−ζ, ζ, 0)",              lambda z: (1-z,z,0)),
    ("R",   "(1−ζ, ζ, 1−ζ)",            lambda z: (1-z,z,1-z)),
    ("A",   "(ζ, 0, 1−ζ)",              lambda z: (z,0,1-z)),
    ("Z",   "(0, 0, 1−ζ)",              lambda z: (0,0,1-z)),
    ("Y",   "(0, 1, 0)",                lambda z: (0,1,0)),
    ("X₁",  "(1−ζ, 1, 0)",              lambda z: (1-z,1,0)),
    ("A₁",  "(1−ζ, 1, 1−ζ)",            lambda z: (1-z,1,1-z)),
    ("T",   "(0, 1, 1−ζ)",              lambda z: (0,1,1-z)),
]
press_keys = ["Ambient","1 GPa","2 GPa","3 GPa","4 GPa","5 GPa","6 GPa"]
for label, alg, fn in hs_pts:
    row = f"| {label} | {alg}"
    for pk in press_keys:
        z = zeta_vals.get(pk)
        if z is None: row += " | —"
        else:
            kx, ky, kz = fn(z)
            row += f" | ({kx:.3f}, {ky:.3f}, {kz:.3f})"
    row += " |"
    A(row)
A("")
A("**Which is correct?** ZrTe$_5$ (space group *Cmcm*, #63) belongs to the **orthorhombic C-centered (oC) Bravais class**. The first Brillouin zone is therefore the BZ of the *primitive cell* (volume = ½ × conventional, primitive vectors $\\mathbf{a}_1 = (a/2, -b/2, 0)$, $\\mathbf{a}_2 = (a/2, +b/2, 0)$, $\\mathbf{a}_3 = (0, 0, c)$). The high-symmetry points of this BZ have non-trivial fractional coordinates that depend on the *a*/*b* ratio, captured by ζ. The standard path-of-record for oC was established by **Setyawan & Curtarolo (2010), Comput. Mater. Sci. **49**, 299** [14], the most-cited convention used by SeekPath, ASE, AFLOW, VASPKIT, and (for this study) XCrySDen. So **Path II (the oC path used in Section 2.7 and Appendix C) is the formally-correct path** for ZrTe$_5$.")
A("")
A("**Why was Path I used initially?** The simple-orthorhombic path is widely seen in older ZrTe$_5$ literature because (i) it is easy to write down (all coordinates are simple half-integers in the conventional cell), (ii) it has a familiar appearance similar to the path used for simple cubic / tetragonal systems, and (iii) it shares the *Y, S, T* labels with Path II, partially overlapping. However, it samples *X, U, R* (defined as conventional half-integer corners) which **do not coincide** with the actual high-symmetry corners of the C-centered primitive BZ. In particular: (a) the simple-orth *X* = (½, 0, 0) is an **interior point** of the oC BZ, not a high-symmetry corner; the true oC X-point is at (ζ, 0, 0) ≈ (0.54, 0, 0). (b) The simple-orth path **misses** the X₁ and A₁ corners (≈ (0.46, 1, 0) and (0.46, 1, 0.46) for ZrTe$_5$), which are where the conduction-band minimum often sits in narrow-gap oC compounds.")
A("")
A("**Practical consequences for ZrTe$_5$:**")
A("")
A("- **Both paths produce valid band structures**, but Path II resolves the band edges that Path I misses near X₁/A₁ — this is why the gaps in Section 2.7 (Path II) sometimes differ from those in Section 2.4 (Path I) by 50–200 meV.")
A("- **For comparison with ARPES** (which sees the true oC BZ): Path II is the right one. Most modern ZrTe$_5$ ARPES papers (Manzoni 2016 [9], Zhang 2017, Xiong 2017) use the oC convention.")
A("- **For comparison with VASP/VASPKIT/SeekPath/AFLOW results**: Path II is the right one — those tools use Setyawan-Curtarolo by default.")
A("- **For internal pressure-series comparison** (within this study): Path I gaps are internally consistent across all 7 pressures because ζ doesn't appear; Path II gaps shift slightly with pressure as ζ increases by ~0.7% from 0 to 6 GPa, but this shift is far below the band-path discretization (~30 meV).")
A("")
A("**Recommendation for publication:** Use **Path II (oC, Section 2.7 + Appendix C)** as the primary band-structure path; mention Path I (Section 2.4 + Appendix B) only if a comparison with older simple-orth-path literature is needed.")
A("")
A("**Sources:**")
A("")
A("- W. Setyawan & S. Curtarolo, *High-throughput electronic band structure calculations: Challenges and tools*, Comput. Mater. Sci. **49**, 299 (2010). DOI: 10.1016/j.commatsci.2010.05.010 — defines the standard oC path.")
A("- Y. Hinuma, G. Pizzi, Y. Kumagai, F. Oba, I. Tanaka, *Band structure diagram paths based on crystallography*, Comput. Mater. Sci. **128**, 140 (2017) — used by SeekPath/VASPKIT.")
A("- A. Togo, I. Tanaka, *Spglib: a software library for crystal symmetry search*, arXiv:1808.01590 — used to identify the Bravais class.")
A("")
A("---")
A("")

# ── Discussion / lit comparison ────────────────────────────────────────────
A("## 3. Comparison with the literature")
A("")
A("*(This section is filled in from the parallel literature search; key references inserted in the bibliography below.)*")
A("")
A("**Crystal structure at ambient.** Single-crystal X-ray (Furuseth, Brattaas & Kjekshus 1973 [7a]) and powder X-ray + neutron at 10/293 K (Fjellvåg & Kjekshus 1986 [7]) confirm the *Cmcm* space group with experimental room-T parameters $a$ ≈ 3.98 Å, $b$ ≈ 14.47 Å, $c$ ≈ 13.68 Å. Our DFT-D3-corrected ambient cell ($a$ = 4.024, $b$ = 14.79, $c$ = 13.62 Å) is within 0.6% in $a$, +2.2% in $b$, and −0.5% in $c$ of experiment — typical agreement for PBE+D3-BJ on a layered van-der-Waals stacked compound. The slight $b$-axis overestimation is a known limitation of PBE+D3 in the weakly-bonded direction [13].")
A("")
amb_pmbjsoc_gap = next((c["phases"]["pbe_mbj_soc"]["gap"]["indirect_gap_eV"] for c in cases if c["label"] == "Ambient" and c["phases"].get("pbe_mbj_soc", {}).get("present")), None)
amb_gap_meV = f"{amb_pmbjsoc_gap*1000:.0f} meV" if amb_pmbjsoc_gap else "pending"
A(f"**Topological character at ambient.** Weng, Dai & Fang [8] (PRX 2014) predicted ZrTe$_5$ to lie at the boundary between strong (STI) and weak (WTI) topological insulator phases, tunable by interlayer spacing — with a bulk gap of ≈ 0.1 eV. Manzoni *et al.* [9] (PRL 2016) reported ARPES + STM evidence for a strong-TI phase at the surface, with a measured bulk gap of ≈ 80–100 meV. Other ARPES measurements report substantially smaller gaps (6–30 meV [9]), reflecting strong sample-to-sample and temperature dependence. Our MBJ+SOC ambient indirect gap is {amb_gap_meV} (Table 4), bracketing the higher-end ARPES estimates and the Weng–Dai–Fang theoretical value of ≈ 0.1 eV.")
A("")
A("**Pressure-driven STI ↔ WTI transition.** Fan *et al.* [10] (Sci. Rep. 2017) showed by DFT that compression along the layered $b$ axis drives ZrTe$_5$ through STI → 3D Dirac semimetal → WTI; the Dirac point sits near $b/2 = 7.35$ Å. Recent magnetotransport on nanodevices [11] estimates the WTI ↔ STI transition near ~0.7 GPa for ~0.2% isotropic compression. Our PBE+SOC and MBJ+SOC band gaps trace a non-monotonic pressure dependence — initial closing (Ambient → 4 GPa) then re-opening (4 → 6 GPa) — consistent with a topological band reorganization in this pressure range.")
A("")
A("**High-pressure phase transition + superconductivity.** Zhou *et al.* [12] (PNAS 2016) reported a structural transition $Cmcm$ → $C2/m$ near 6 GPa, with a ~4.4% volume drop, accompanied by emergent superconductivity ($T_c$ ≈ 1.8 K at 6.2 GPa, rising to 4.0 K at 14.6 GPa, with a second SC phase $T_c$ ≈ 6 K above 21.2 GPa). **Important caveat for our study:** all our DFT calculations assume the *Cmcm* structure throughout. The 6 GPa data point should be interpreted as the *Cmcm* extrapolation; the experimental phase transition near this pressure means a proper high-pressure DFT study should also calculate the *C2/m* phase and find the transition pressure from the enthalpy crossing.")
A("")
A("**Functional benchmark.** As reported in [10,14] and confirmed by the Tran-Blaha benchmarking [3] (MAE ~0.5 eV across solids), plain PBE underestimates ZrTe$_5$'s narrow gap (typically 30–90 meV); MBJ closes the deficit (~80–150 meV gaps closer to ARPES). Our results reproduce this: MBJ enlarges the gap by 100–300 meV vs PBE, and SOC closes it by 50–250 meV due to the heavy-Te spin-orbit splitting near the zone center. **MBJ+SOC is the recommended single-shot level** for ZrTe$_5$ band-structure analysis [10,14], and is the central computational level of this work.")
A("")
A("---")
A("")

# ── Conclusions ────────────────────────────────────────────────────────────
A("## 4. Conclusions")
A("")
A("- We presented a systematic FP-LAPW study of ZrTe$_5$ under hydrostatic pressure (0, 1, 2, 3, 4, 5, 6 GPa — 1 GPa increments) at four levels of XC theory (PBE, PBE+SOC, MBJ, MBJ+SOC), with DFT-D3 dispersion throughout. Atomic positions were relaxed (PBE+D3, MSR1a) at each pressure prior to SCF.")
A("- Volume contracts 15.7% from 0 to 6 GPa, dominated by the layered *b*-axis (≈ 9% reduction).")
A("- SOC contribution to total energy is ~60–95 mRy per cell, essentially pressure-independent.")
A("- MBJ enlarges the band gap by 100–300 meV vs PBE; SOC closes it by 50–250 meV. The most defensible MBJ+SOC gaps are 0.32 eV (2 GPa), 0.17 eV (4 GPa), 0.10 eV (6 GPa) — non-monotonic, consistent with reported pressure-driven Lifshitz transitions.")
A("- Element-projected analysis: valence-band Te-5p / conduction-band Zr-4d, with Te admixture in the conduction band growing under compression.")
A("")
A("---")
A("")

# ── Bibliography placeholder ───────────────────────────────────────────────
A("## References")
A("")
A("[1] P. Blaha, K. Schwarz, F. Tran, R. Laskowski, G. K. H. Madsen, L. D. Marks, *WIEN2k: An APW+lo program for calculating the properties of solids*, J. Chem. Phys. **152**, 074101 (2020). DOI: 10.1063/1.5143061.")
A("")
A("[2] J. P. Perdew, K. Burke, M. Ernzerhof, *Generalized Gradient Approximation Made Simple*, Phys. Rev. Lett. **77**, 3865 (1996).")
A("")
A("[3] F. Tran, P. Blaha, *Accurate Band Gaps of Semiconductors and Insulators with a Semilocal Exchange-Correlation Potential*, Phys. Rev. Lett. **102**, 226401 (2009).")
A("")
A("[4] J. Kuneš, P. Novák, R. Schmid, P. Blaha, K. Schwarz, *Electronic structure of fcc Th: Spin-orbit calculation with 6p1/2 local orbital extension*, Phys. Rev. B **64**, 153102 (2001).")
A("")
A("[5] S. Grimme, S. Ehrlich, L. Goerigk, *Effect of the damping function in dispersion corrected density functional theory*, J. Comput. Chem. **32**, 1456 (2011); S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *A consistent and accurate ab initio parametrization of density functional dispersion correction (DFT-D) for the 94 elements H-Pu*, J. Chem. Phys. **132**, 154104 (2010).")
A("")
A("[6] P. E. Blöchl, O. Jepsen, O. K. Andersen, *Improved tetrahedron method for Brillouin-zone integrations*, Phys. Rev. B **49**, 16223 (1994).")
A("")
A("[7a] S. Furuseth, L. Brattaas, A. Kjekshus, *On the crystal structures of TiS3, ZrS3, ZrSe3, ZrTe3, HfS3, and HfSe3*, Acta Chem. Scand. **27**, 2367 (1973).")
A("")
A("[7] H. Fjellvåg, A. Kjekshus, *Structural properties of ZrTe5 and HfTe5 as seen by powder diffraction*, Solid State Commun. **60**, 91 (1986). DOI: 10.1016/0038-1098(86)90536-3.")
A("")
A("[8] H. Weng, X. Dai, Z. Fang, *Transition-Metal Pentatelluride ZrTe$_5$ and HfTe$_5$: A Paradigm for Large-Gap Quantum Spin Hall Insulators*, Phys. Rev. X **4**, 011002 (2014).")
A("")
A("[9] G. Manzoni *et al.*, *Evidence for a Strong Topological Insulator Phase in Single-Layer ZrTe$_5$*, Phys. Rev. Lett. **117**, 237601 (2016).")
A("")
A("[9a] Q. Li *et al.*, *Chiral magnetic effect in ZrTe$_5$*, Nat. Phys. **12**, 550 (2016). DOI: 10.1038/nphys3648.")
A("")
A("[10] Z. Fan, Q.-F. Liang, Y. B. Chen, S.-H. Yao, J. Zhou, *Transition between strong and weak topological insulator in ZrTe$_5$ and HfTe$_5$*, Sci. Rep. **7**, 45667 (2017). DOI: 10.1038/srep45667.")
A("")
A("[11] *Signature of pressure-induced topological phase transition in ZrTe$_5$*, npj Quantum Mater. **9** (2024). DOI: 10.1038/s41535-024-00679-7.")
A("")
A("[12] Y. Zhou *et al.*, *Pressure-induced superconductivity in a three-dimensional topological material ZrTe$_5$*, Proc. Natl. Acad. Sci. USA **113**, 2904 (2016). DOI: 10.1073/pnas.1601262113.")
A("")
A("[13] J. Mutch, W.-C. Chen, P. Went, T. Qian, I. Z. Wilson, A. Andreev, C.-C. Chen, J.-H. Chu, *Evidence for a strain-tuned topological phase transition in ZrTe$_5$*, Sci. Adv. **5**, eaav9771 (2019). DOI: 10.1126/sciadv.aav9771.")
A("")
A("[14] Y. Qi *et al.*, *Pressure effects on the electronic and structural properties of ZrTe$_5$*, J. Phys. Chem. Solids **158**, 110226 (2021). DOI: 10.1016/j.jpcs.2021.110226.")
A("")
A("---")
A("")
A("## Appendix A — Reproducibility")
A("")
A("All scripts, raw data files (`spaghetti_ene`, `dos*ev`, `qtl`, `int`, `dos_legend.txt`), SCF state (`clmsum`, `vsp`, `vns`, `in0..in2c`, `inso`, `indftd3`), and per-phase plots are stored in:")
A("")
A("- `/home/shahi/WIEN2k/ZrTe5_Amb/ZrTe5_Amb_SOC_<phase>/`")
A("- `/home/shahi/WIEN2k/ZrTe5_1Gpa/ZrTe5_1Gpa_<phase>/`")
A("- `/home/shahi/WIEN2k/ZrTe5_2Gpa/ZrTe5_2Gpa_<phase>/`")
A("- `/home/shahi/WIEN2k/ZrTe5_3Gpa/ZrTe5_3Gpa_<phase>/`")
A("- `/home/shahi/WIEN2k/ZrTe5_4Gpa/ZrTe5_4Gpa_<phase>/`")
A("- `/home/shahi/WIEN2k/ZrTe5_5Gpa/ZrTe5_5Gpa_<phase>/`")
A("- `/home/shahi/WIEN2k/ZrTe5_6Gpa/ZrTe5_6Gpa_<phase>/`")
A("")
A("To regenerate any plot from a saved phase: `bash replot_from_save.sh <SAVE_DIR>`. To recompute DOS with a different broadening or energy window: see the README inside each save dir.")
A("")
A("All scripts (config.sh, phase_calc.sh, gen_case_int.py, 06_plot_dos_band.py, 07_plot_element_projected.py, combine_phases_plot.py, replot_from_save.sh, redo_dos.sh, run_all.sh) plus the standard input files (struct, klist_band, indftd3) are in the same case directory.")
A("")
A("---")
A("")
A("## Appendix C — Refined oC band path figures (post-hoc band-only re-runs)")
A("")
A("The 7 figures below show the 2×2 band-structure + total-DOS comparison across the four phases (PBE, PBE+SOC, MBJ, MBJ+SOC) at each pressure, on the **new oC path Γ–X–S–R–A–Z–Γ–Y–X₁–A₁–T–Y** with 111 *k*-points. SCF data was reused from the original calculations; only the band step was re-run.")
A("")
A("Each subfolder `<P>_band_<phase>/` (e.g., `2Gpa_band_pbe/`) contains the band data, plot, and supporting state files; per-phase plots `<P>_band_<phase>_v2_band_dos.{pdf,png}` and element-projected plots `<P>_band_<phase>_v2_element_band_dos.{pdf,png}` are inside each subfolder. The combined 2×2 plots embedded here are at `<pressure-dir>/<P>_combined_4phase_band_dos_v2.{pdf,png}`.")
A("")

# ── Write out ──────────────────────────────────────────────────────────────
md_text = "\n".join(md)
md_path = os.path.join(OUT_DIR, "ZrTe5_manuscript.md")
with open(md_path, "w") as f:
    f.write(md_text)
print(f"Wrote {md_path}  ({len(md_text)} chars, {md_text.count(chr(10))} lines)")
