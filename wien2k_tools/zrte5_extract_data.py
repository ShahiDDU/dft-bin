#!/usr/bin/env python3
"""
Extract all numerical results from the 4 ZrTe5 pressure cases for the manuscript.
Computes: lattice params, volumes, total energies, EF, band gaps, DFT-D3 contribution.
Outputs a JSON dataset that the manuscript builder reads.
"""
import os, re, json, glob
import numpy as np

CASES = [
    ("Ambient", "/home/shahi/WIEN2k/ZrTe5_Amb",     "ZrTe5_Amb_SOC", 0.0),
    ("1 GPa",   "/home/shahi/WIEN2k/ZrTe5_1Gpa",    "ZrTe5_1Gpa",     1.0),
    ("2 GPa",   "/home/shahi/WIEN2k/ZrTe5_2Gpa",    "ZrTe5_2Gpa",     2.0),
    ("3 GPa",   "/home/shahi/WIEN2k/ZrTe5_3Gpa",    "ZrTe5_3Gpa",     3.0),
    ("4 GPa",   "/home/shahi/WIEN2k/ZrTe5_4Gpa",    "ZrTe5_4Gpa",     4.0),
    ("5 GPa",   "/home/shahi/WIEN2k/ZrTe5_5Gpa",    "ZrTe5_5Gpa",     5.0),
    ("6 GPa",   "/home/shahi/WIEN2k/ZrTe5_6Gpa",    "ZrTe5_6Gpa",     6.0),
]

PHASES = ["pbe", "pbe_soc", "pbe_mbj", "pbe_mbj_soc"]

# Per-(case-label, phase) explicit overrides for legacy dir names.
# Empty now that Ambient pbe_soc and pbe_mbj_soc have been wired up via
# symlink dirs (ZrTe5_Amb_SOC_pbe_soc, ZrTe5_Amb_SOC_pbe_mbj_soc) pointing at
# the legacy folders ZrTe5_Amb_SOC_pbe_soc_mbj and ZrTe5_Amb_SOC_MBJ_pbe.
PHASE_OVERRIDES: dict = {}

RY_TO_EV = 13.6057
BOHR_TO_A = 0.5291772

def parse_lattice(struct_path):
    """Read line 4 of struct file: 'a b c alpha beta gamma' in Bohr."""
    with open(struct_path) as f:
        for i, line in enumerate(f, 1):
            if i == 4:
                v = line.split()
                a, b, c = float(v[0]), float(v[1]), float(v[2])
                return {"a_bohr": a, "b_bohr": b, "c_bohr": c,
                        "a_A": a*BOHR_TO_A, "b_A": b*BOHR_TO_A, "c_A": c*BOHR_TO_A,
                        "V_A3": a*b*c*BOHR_TO_A**3}
    return None

def parse_scf(scf_path):
    """Extract last :ENE, :FER, :EDFTD3, :GRR, :DIS from case.scf."""
    res = {"E_Ry": None, "EF_Ry": None, "EDFTD3_Ry": None, "GRR": None, "DIS": None}
    if not os.path.isfile(scf_path):
        return res
    with open(scf_path) as f:
        for line in f:
            if ":ENE" in line:
                m = re.search(r"=\s*(-?[\d.]+)", line)
                if m: res["E_Ry"] = float(m.group(1))
            elif ":FER" in line:
                m = re.search(r"=\s*(-?[\d.]+)", line)
                if m: res["EF_Ry"] = float(m.group(1))
            elif ":EDFTD3" in line:
                m = re.search(r":\s*(-?[\d.]+)", line)
                if m: res["EDFTD3_Ry"] = float(m.group(1))
            elif ":GRR" in line:
                m = re.search(r"=\s*(-?[\d.]+)", line)
                if m: res["GRR"] = float(m.group(1))
            elif ":DIS" in line:
                m = re.search(r"\)\s*(-?[\d.]+)", line)
                if m: res["DIS"] = float(m.group(1))
    return res

def parse_spaghetti_bands(spag_path):
    """Returns list of band arrays (energy in eV vs EF=0), one per band."""
    if not os.path.isfile(spag_path):
        return []
    bands, current = [], []
    with open(spag_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("bandindex"):
                if current:
                    bands.append(np.array(current))
                current = []
                continue
            if not line: continue
            v = line.split()
            if len(v) >= 5:
                current.append(float(v[4]))
    if current:
        bands.append(np.array(current))
    return bands

def compute_band_gap(bands):
    """Compute indirect & direct gap, and VBM/CBM positions in eV.
    Bands are arrays of energies along k-path, EF=0 by spaghetti convention."""
    if not bands:
        return {}
    # VBM = max over bands with all energies < 0; CBM = min over bands with all energies > 0
    vbm = -1e9; cbm = +1e9
    vbm_band = cbm_band = None
    crosses_ef = []
    for i, b in enumerate(bands, 1):
        if b.max() < 0:
            if b.max() > vbm:
                vbm = b.max()
                vbm_band = i
        elif b.min() > 0:
            if b.min() < cbm:
                cbm = b.min()
                cbm_band = i
        else:
            crosses_ef.append(i)
    if vbm_band is None or cbm_band is None:
        return {"vbm_eV": None, "cbm_eV": None, "indirect_gap_eV": None,
                "direct_gap_eV": None, "metallic": True,
                "bands_crossing_ef": crosses_ef}
    indirect = cbm - vbm
    # Direct gap: min over k of (lowest empty - highest occupied AT THAT k)
    n_kpts = len(bands[0])
    direct = None
    for k in range(n_kpts):
        kvbm = max((b[k] for b in bands if b[k] < 0), default=None)
        kcbm = min((b[k] for b in bands if b[k] > 0), default=None)
        if kvbm is not None and kcbm is not None:
            d = kcbm - kvbm
            if direct is None or d < direct:
                direct = d
    return {"vbm_eV": vbm, "cbm_eV": cbm, "indirect_gap_eV": indirect,
            "direct_gap_eV": direct, "metallic": False,
            "bands_crossing_ef": crosses_ef,
            "vbm_band": vbm_band, "cbm_band": cbm_band}

def main():
    out = {"cases": [], "phases": PHASES}
    for label, dirpath, case, P in CASES:
        struct_path = os.path.join(dirpath, f"{case}.struct")
        lat = parse_lattice(struct_path)
        cs = {"label": label, "dir": dirpath, "case": case, "P_GPa": P,
              "lattice": lat, "phases": {}}
        for ph in PHASES:
            override = PHASE_OVERRIDES.get((label, ph))
            if override is not None:
                sub, case_ov = override
                sd = os.path.join(dirpath, sub)
                case_in_dir = case_ov or case
            else:
                sd = os.path.join(dirpath, f"{case}_{ph}")
                case_in_dir = case
            if not os.path.isdir(sd):
                cs["phases"][ph] = {"present": False, "reason": "save dir missing"}
                continue
            scf = os.path.join(sd, f"{case_in_dir}.scf")
            spag = os.path.join(sd, f"{case_in_dir}.spaghetti_ene")
            phdat = {"present": True}
            phdat.update(parse_scf(scf))
            bands = parse_spaghetti_bands(spag)
            phdat["n_bands"] = len(bands)
            phdat["n_kpts"]  = len(bands[0]) if bands else 0
            gap = compute_band_gap(bands)
            phdat["gap"] = gap
            cs["phases"][ph] = phdat
        out["cases"].append(cs)
    return out

if __name__ == "__main__":
    data = main()
    with open("/home/shahi/WIEN2k/ZrTe5_manuscript/data.json", "w") as f:
        json.dump(data, f, indent=2)
    # Print summary
    print(f"Extracted data for {len(data['cases'])} pressure cases × {len(data['phases'])} phases\n")
    print(f"{'Case':<8} {'P':>5} {'a (Å)':>7} {'b (Å)':>8} {'c (Å)':>7} {'V (Å³)':>8}")
    for c in data["cases"]:
        l = c["lattice"]
        print(f"{c['label']:<8} {c['P_GPa']:>4.1f}  {l['a_A']:>7.4f} {l['b_A']:>8.4f} {l['c_A']:>7.4f} {l['V_A3']:>8.2f}")
    print()
    print(f"{'Phase':<14} | " + " | ".join(f"{c['label']:>22}" for c in data["cases"]))
    for ph in data["phases"]:
        cells = []
        for c in data["cases"]:
            p = c["phases"].get(ph, {})
            if not p.get("present"):
                cells.append(f"{'-- pending --':>22}")
            else:
                gap = p.get("gap", {})
                ig = gap.get("indirect_gap_eV")
                cells.append(f"E={p['E_Ry']:>10.4f} g={ig if ig is not None else 0.0:>5.3f}")
        print(f"{ph:<14} | " + " | ".join(cells))
