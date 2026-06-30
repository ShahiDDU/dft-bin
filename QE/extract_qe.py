#!/usr/bin/env python3
"""
Quantum ESPRESSO pw.x extractor (interactive)

This script is designed for *your* workflow naming convention:

- Optimisation: espresso.log.opt   (relax/vc-relax output)
- SCF:         espresso.log.scf
- NSCF (DOS):  espresso.log.nscf
- DOS data:    espresso.dos        (created by dos.x)
- Bands ticks:
    - labels from:   espresso.band.in     (bands.x input containing K_POINTS {tpiba_b})
    - x-coords from: espresso.log.plotband (plotband.x output)

It can also read QE XML (espresso.xml or data-file-schema.xml) when available
to avoid huge text parsing and to get eigenvalues for HOMO/LUMO + band gap.

Adds (requested):
- Highest occupied and lowest unoccupied energy (HOMO/LUMO) extraction shown for SCF and NSCF
- Optional EFermi from DOS data file (espresso.dos)
- Optional band-path tick extraction for plotting (labels + x coordinates)

Author: ChatGPT (GPT-5.2 Pro) — adapted to user requirements
"""

from __future__ import annotations

import gzip
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import xml.etree.ElementTree as ET


# ----------------------------
# Small helpers
# ----------------------------

def ask(prompt: str, default: Optional[str] = None) -> str:
    """Prompt with an optional default."""
    if default is None:
        s = input(prompt)
        return s.strip()
    s = input(f"{prompt} [{default}]: ")
    s = s.strip()
    return s if s else str(default)


def ask_bool(prompt: str, default: bool = False) -> bool:
    """Prompt yes/no with default."""
    d = "Y/n" if default else "y/N"
    s = input(f"{prompt} ({d}): ").strip().lower()
    if not s:
        return default
    return s in {"y", "yes", "1", "true", "t"}


def safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def fmt_float(x: Optional[float], nd: int = 6) -> str:
    if x is None:
        return "-"
    return f"{x:.{nd}f}"


def fmt_int(x: Any) -> str:
    try:
        if x is None:
            return "-"
        return str(int(x))
    except Exception:
        return "-"


def read_text(path: Optional[Path]) -> str:
    """Read text from a file safely. Returns '' if missing/unreadable."""
    if path is None:
        return ""
    try:
        if not Path(path).exists():
            return ""
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


# ----------------------------
# Parsing: pw.x text output
# ----------------------------

RE_TOTAL_ENERGY = re.compile(r"!\s+total energy\s+=\s+([-+0-9\.Ee]+)\s+Ry", re.I)
RE_FERMI = re.compile(r"the\s+Fermi\s+energy\s+is\s*([-+0-9\.Ee]+)\s*eV", re.I)
RE_NELECT = re.compile(r"number\s+of\s+electrons\s*=\s*([-+0-9\.Ee]+)", re.I)
RE_NBND = re.compile(r"number\s+of\s+Kohn-Sham\s+states\s*=\s*(\d+)", re.I)
RE_NKPTS = re.compile(r"number\s+of\s+k\s+points\s*=\s*(\d+)", re.I)

# Example line in pw.x output:
#   Reading input from /path/to/espresso.scf.in
RE_READING_INPUT = re.compile(r"^\s*Reading\s+input\s+from\s+(.+?)\s*$", re.I | re.M)

RE_CELL_ABC = re.compile(r"cell\s+parameters\s*\(alat=.*?\)\s*:\s*([-\d\.Ee+]+)\s+([-\d\.Ee+]+)\s+([-\d\.Ee+]+)", re.I)
RE_LATTICE_PARAM_A = re.compile(r"lattice\s+parameter\s+\(alat\)\s*=\s*([-\d\.Ee+]+)\s+a\.u\.", re.I)

# Pressure/stress in output (kbar)
RE_PRESSURE = re.compile(r"total\s+stress.*?P=\s*([-\d\.Ee+]+)\s*kbar", re.I | re.S)
RE_STRESS_BLOCK = re.compile(r"total\s+stress\s+\(kbar\)\s*:\s*\n(.*?)\n\s*\n", re.I | re.S)

# SCF convergence
RE_SCF_ITER = re.compile(r"iteration\s+#\s*(\d+)", re.I)
RE_EST_ACC = re.compile(r"estimated\s+scf\s+accuracy\s*<\s*([-\d\.Ee+]+)\s*Ry", re.I)

# HOMO/LUMO lines (QE variants)
# 1) "highest occupied, lowest unoccupied level (ev):   6.3266  6.3266"
RE_HOMO_LUMO_PAIR = re.compile(
    r"highest\s+occupied.*?lowest\s+unoccupied\s+level\s*\(\s*e?v\s*\)\s*:\s*([-+0-9\.Ee]+)\s+([-+0-9\.Ee]+)",
    re.I,
)
# 2) Separate:
#    "highest occupied level (ev):  6.3266"
#    "lowest unoccupied level (ev): 6.3266"
RE_HOMO = re.compile(r"highest\s+occupied\s+level.*?:\s*([-+0-9\.Ee]+)(?:\s*e?v)?", re.I)
RE_LUMO = re.compile(r"lowest\s+unoccupied\s+level.*?:\s*([-+0-9\.Ee]+)(?:\s*e?v)?", re.I)


def _parse_stress_block_kbar(block: str) -> Optional[List[List[float]]]:
    """
    Parse 3x3 stress tensor block in kbar.
    QE prints something like:
        -0.12   0.00   0.00
         0.00  -0.12   0.00
         0.00   0.00  -0.12
    """
    rows: List[List[float]] = []
    for line in block.strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        vals = [safe_float(parts[0]), safe_float(parts[1]), safe_float(parts[2])]
        if any(v is None for v in vals):
            continue
        rows.append([float(vals[0]), float(vals[1]), float(vals[2])])
    if len(rows) >= 3:
        return rows[:3]
    return None


def _stress_kbar_to_gpa(stress_kbar: List[List[float]]) -> List[List[float]]:
    # 1 kbar = 0.1 GPa
    return [[0.1 * v for v in row] for row in stress_kbar]


def parse_pw_output_text(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # Total energy (Ry)
    m = RE_TOTAL_ENERGY.search(text)
    if m:
        out["total_energy_ry"] = safe_float(m.group(1))
        if out["total_energy_ry"] is not None:
            out["total_energy_ev"] = out["total_energy_ry"] * 13.605693122994  # Ry->eV

    # Fermi energy (eV)
    m = RE_FERMI.search(text)
    if m:
        out["fermi_ev"] = safe_float(m.group(1))

    # NELECT, NKPTS, NBND
    m = RE_NELECT.search(text)
    if m:
        out["nelect"] = safe_float(m.group(1))
    m = RE_NKPTS.search(text)
    if m:
        out["nkpts"] = int(m.group(1))
    m = RE_NBND.search(text)
    if m:
        out["nbnd"] = int(m.group(1))

    # SCF iterations and final accuracy
    iters = [int(x) for x in RE_SCF_ITER.findall(text)]
    if iters:
        out["scf_iterations"] = max(iters)
    m = RE_EST_ACC.search(text)
    if m:
        out["scf_est_accuracy_ry"] = safe_float(m.group(1))
        if out["scf_est_accuracy_ry"] is not None:
            out["scf_est_accuracy_ev"] = out["scf_est_accuracy_ry"] * 13.605693122994

    # Pressure / stress
    m = RE_PRESSURE.search(text)
    if m:
        out["pressure_kbar"] = safe_float(m.group(1))
        if out["pressure_kbar"] is not None:
            out["pressure_gpa"] = 0.1 * out["pressure_kbar"]

    m = RE_STRESS_BLOCK.search(text)
    if m:
        st = _parse_stress_block_kbar(m.group(1))
        if st:
            out["stress_kbar"] = st
            out["stress_gpa"] = _stress_kbar_to_gpa(st)

    # HOMO/LUMO
    m = RE_HOMO_LUMO_PAIR.search(text)
    if m:
        out["homo_ev"] = safe_float(m.group(1))
        out["lumo_ev"] = safe_float(m.group(2))
    else:
        m = RE_HOMO.search(text)
        if m:
            out["homo_ev"] = safe_float(m.group(1))
        m = RE_LUMO.search(text)
        if m:
            out["lumo_ev"] = safe_float(m.group(1))

    # Gap estimate from text
    homo = safe_float(out.get("homo_ev"))
    lumo = safe_float(out.get("lumo_ev"))
    if homo is not None and lumo is not None:
        gap = lumo - homo
        if gap < 0:
            gap = 0.0
        out["band_gap_ev"] = gap
        out["metal_like"] = gap < 1e-6

    # Input file path (useful to read geometry and outdir/prefix for XML autodetect)
    m = RE_READING_INPUT.search(text)
    if m:
        out["input_file"] = m.group(1).strip().strip('"')

    return out


# ----------------------------
# Parsing: QE XML (espresso.xml / data-file-schema.xml)
# ----------------------------

def _open_xml(path: Path) -> ET.ElementTree:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rb") as f:
            data = f.read()
        return ET.ElementTree(ET.fromstring(data))
    return ET.parse(path)


def parse_qe_xml(xml_path: Path) -> Dict[str, Any]:
    """
    Tries to parse:
      - total energy
      - fermi energy
      - number of electrons, kpoints, bands (if present)
      - cell vectors
      - eigenvalues (if present) to compute HOMO/LUMO and band gap (rough)
    Works for both espresso.xml and data-file-schema.xml layouts as far as possible.
    """
    out: Dict[str, Any] = {}
    if not xml_path or not xml_path.exists():
        return out

    try:
        tree = _open_xml(xml_path)
        root = tree.getroot()
    except Exception:
        return out

    def find_text_any(paths: List[str]) -> Optional[str]:
        for p in paths:
            el = root.find(p)
            if el is not None and el.text and el.text.strip():
                return el.text.strip()
        return None

    # Total energy (Ry or Ha depending) — QE XML is not perfectly consistent.
    # We'll look for common tags; if unit attribute exists, use it.
    # Fallback: do nothing if not found.
    # NOTE: Many QE XML files store energy in Hartree. We can detect via 'units' or by tag name.
    # We'll attempt to find a numeric value and then use unit hints.
    energy_candidates = []
    for xpath in [
        ".//total_energy/etot",
        ".//output/total_energy/etot",
        ".//output/total_energy/total",
        ".//output/total_energy",
        ".//etot",
    ]:
        el = root.find(xpath)
        if el is not None and el.text:
            val = safe_float(el.text.strip())
            if val is not None:
                units = (el.attrib.get("units") or el.attrib.get("unit") or "").lower()
                energy_candidates.append((val, units))
    if energy_candidates:
        val, units = energy_candidates[0]
        # Convert to Ry if possible
        if "ry" in units:
            out["total_energy_ry"] = val
            out["total_energy_ev"] = val * 13.605693122994
        elif "ha" in units or "hartree" in units:
            # 1 Ha = 2 Ry
            out["total_energy_ry"] = 2.0 * val
            out["total_energy_ev"] = out["total_energy_ry"] * 13.605693122994
        else:
            # unknown; assume Ry (common for pw.x text), but mark as assumed
            out["total_energy_ry"] = val
            out["total_energy_ev"] = val * 13.605693122994
            out["total_energy_units_assumed"] = True

    # Fermi energy (eV)
    fermi_txt = find_text_any([
        ".//fermi_energy",
        ".//output/band_structure/fermi_energy",
        ".//output/band_structure/fermi_energy/value",
        ".//output/fermi_energy",
    ])
    if fermi_txt is not None:
        out["fermi_ev"] = safe_float(fermi_txt)

    # Number electrons / bands / kpoints
    nelect_txt = find_text_any([
        ".//number_of_electrons",
        ".//output/band_structure/number_of_electrons",
        ".//output/number_of_electrons",
    ])
    if nelect_txt is not None:
        out["nelect"] = safe_float(nelect_txt)

    nbnd_txt = find_text_any([
        ".//number_of_bands",
        ".//output/band_structure/number_of_bands",
        ".//output/number_of_bands",
    ])
    if nbnd_txt is not None:
        nbnd = safe_float(nbnd_txt)
        if nbnd is not None:
            out["nbnd"] = int(round(nbnd))

    nkpts_txt = find_text_any([
        ".//number_of_k_points",
        ".//output/band_structure/number_of_k_points",
        ".//output/number_of_k_points",
    ])
    if nkpts_txt is not None:
        nk = safe_float(nkpts_txt)
        if nk is not None:
            out["nkpts"] = int(round(nk))

    # Cell vectors: try common locations.
    # If present, store "cell_vectors_ang" as 3x3 in Å.
    # Many XML store in bohr; try attribute or tag hints.
    # We'll look for lattice vectors matrix.
    cell_vecs = []
    cell_units = ""
    for xpath in [
        ".//cell/a1",
        ".//output/atomic_structure/cell/a1",
        ".//atomic_structure/cell/a1",
    ]:
        el = root.find(xpath)
        if el is not None:
            # If a1 exists, assume a2/a3 are siblings
            base = "/".join(xpath.split("/")[:-1])
            a1 = root.find(base + "/a1")
            a2 = root.find(base + "/a2")
            a3 = root.find(base + "/a3")
            if a1 is not None and a2 is not None and a3 is not None:
                def parse_vec(e):
                    return [safe_float(x) for x in e.text.split()]
                v1 = parse_vec(a1)
                v2 = parse_vec(a2)
                v3 = parse_vec(a3)
                if all(v is not None for v in v1+v2+v3) and len(v1) == len(v2) == len(v3) == 3:
                    cell_vecs = [list(map(float, v1)), list(map(float, v2)), list(map(float, v3))]
                    cell_units = (a1.attrib.get("units") or "").lower()
                    break
    if cell_vecs:
        # Convert to Å. If units say bohr, convert. Otherwise assume bohr if values seem small? risky.
        BOHR_TO_ANG = 0.529177210903
        if "bohr" in cell_units or "a.u" in cell_units or "au" in cell_units:
            ang = [[BOHR_TO_ANG * v for v in row] for row in cell_vecs]
        else:
            # Some xml already in angstrom; keep as is
            ang = cell_vecs
        out["cell_vectors_ang"] = ang

        # Derive cell metrics
        a_vec, b_vec, c_vec = ang
        def norm(v): return math.sqrt(sum(x*x for x in v))
        a = norm(a_vec); b = norm(b_vec); c = norm(c_vec)
        out["cell_a_ang"] = a
        out["cell_b_ang"] = b
        out["cell_c_ang"] = c
        # Angles
        def dot(u, v): return sum(ui*vi for ui, vi in zip(u, v))
        def angle(u, v):
            nu = norm(u); nv = norm(v)
            if nu == 0 or nv == 0:
                return None
            cos = dot(u, v) / (nu * nv)
            cos = max(-1.0, min(1.0, cos))
            return math.degrees(math.acos(cos))
        out["cell_alpha_deg"] = angle(b_vec, c_vec)
        out["cell_beta_deg"] = angle(a_vec, c_vec)
        out["cell_gamma_deg"] = angle(a_vec, b_vec)
        # Volume = |a · (b × c)|
        bx, by, bz = b_vec
        cx, cy, cz = c_vec
        cross = [by*cz - bz*cy, bz*cx - bx*cz, bx*cy - by*cx]
        vol = abs(dot(a_vec, cross))
        out["cell_volume_ang3"] = vol

    # Eigenvalues -> HOMO/LUMO & band gap (rough, ignores smearing details)
    # QE XML eigenvalues can be large; we try a best-effort parse if present.
    eigs: List[float] = []
    for xpath in [
        ".//eigenvalues",
        ".//output/band_structure/eigenvalues",
        ".//output/band_structure/ks_energies/eigenvalues",
    ]:
        for el in root.findall(xpath):
            if el.text:
                parts = el.text.split()
                for p in parts:
                    v = safe_float(p)
                    if v is not None:
                        eigs.append(v)
        if eigs:
            break

    # Units: often in Ry in XML; sometimes in eV. Hard to know.
    # If there is a unit attribute on eigenvalues tags, use it.
    eig_units = ""
    el0 = root.find(".//output/band_structure/ks_energies/eigenvalues")
    if el0 is not None:
        eig_units = (el0.attrib.get("units") or "").lower()

    if eigs:
        # Convert to eV if needed
        if "ry" in eig_units:
            eigs_ev = [v * 13.605693122994 for v in eigs]
        elif "ha" in eig_units or "hartree" in eig_units:
            eigs_ev = [v * 27.211386245988 for v in eigs]
        else:
            # Many data-file-schema use Ry; but unknown -> assume eV if values look like a few eV
            # Heuristic: if median abs > 50 -> it's probably Ry/Ha; assume Ry
            sorted_abs = sorted(abs(v) for v in eigs)
            med = sorted_abs[len(sorted_abs)//2]
            if med > 50:
                eigs_ev = [v * 13.605693122994 for v in eigs]
                out["eigenvalues_units_assumed"] = "Ry"
            else:
                eigs_ev = eigs

        # Without occupations, a reliable HOMO/LUMO needs more info.
        # We'll provide a crude estimate around Fermi if Fermi known:
        fermi = safe_float(out.get("fermi_ev"))
        if fermi is not None:
            below = [e for e in eigs_ev if e <= fermi + 1e-6]
            above = [e for e in eigs_ev if e >= fermi - 1e-6]
            if below:
                out["homo_ev"] = max(below)
            if above:
                out["lumo_ev"] = min(above)
        # If still missing, do not guess.

        homo = safe_float(out.get("homo_ev"))
        lumo = safe_float(out.get("lumo_ev"))
        if homo is not None and lumo is not None:
            gap = lumo - homo
            if gap < 0:
                gap = 0.0
            out["band_gap_ev"] = gap
            out["metal_like"] = gap < 1e-6

    return out


def merge_info(text_info: Dict[str, Any], xml_info: Dict[str, Any], prefer_xml: bool) -> Dict[str, Any]:
    """
    Merge dictionaries, optionally preferring XML values for overlapping keys.
    """
    out = dict(text_info)
    for k, v in xml_info.items():
        if v is None:
            continue
        if prefer_xml or k not in out or out[k] is None:
            out[k] = v
    return out


# ----------------------------
# Parsing: DOS data file (espresso.dos)
# ----------------------------

RE_DOS_EFERMI = re.compile(r"EFermi\s*=\s*([-+0-9\.Ee]+)", re.I)

def parse_dos_data_file(dos_path: Optional[Path]) -> Dict[str, Any]:
    """
    Parse EFermi from espresso.dos (dos.x output data file).
    Typical header:
      # E (eV) dos(E) Int dos(E) EFermi = 6.327 eV
    """
    out: Dict[str, Any] = {}
    if dos_path is None:
        return out
    dos_path = Path(dos_path)
    if not dos_path.exists():
        return out

    try:
        with dos_path.open("r", encoding="utf-8", errors="replace") as f:
            # only need first few lines
            head = "".join([next(f) for _ in range(10)])
    except StopIteration:
        head = ""
    except Exception:
        head = ""

    m = RE_DOS_EFERMI.search(head)
    if m:
        out["dos_fermi_ev"] = safe_float(m.group(1))
    return out


# ----------------------------
# Band ticks extraction (espresso.band.in + espresso.log.plotband)
# ----------------------------

@dataclass
class BandTick:
    label: str
    x: float


def normalize_hs_label(lbl: str) -> str:
    """
    Normalize a high-symmetry label for plotting.
    - gG / GAMMA / Γ -> Γ
    - keep others as-is
    """
    s = (lbl or "").strip()
    if not s:
        return s
    u = s.upper().replace("\\", "").replace("$", "")
    if u in {"G", "GAMMA", "Γ", "GG"} or s in {"gG", "gΓ", "Γ"}:
        return "Γ"
    # Some generators use 'gG' for Gamma
    if s.lower() == "gg" or s.lower() == "ggamma" or s.lower() == "gamma":
        return "Γ"
    if s == "gG":
        return "Γ"
    return s


def parse_band_input_labels(band_in_text: str) -> List[str]:
    """
    Parse labels from a bands.x input file (espresso.band.in) containing:
      K_POINTS {tpiba_b}
      <N>
      <label> <npoints>
      ...
    Returns labels in order.
    """
    lines = band_in_text.splitlines()
    kidx = None
    for i, line in enumerate(lines):
        if "K_POINTS" in line and "tpiba_b" in line:
            kidx = i
            break
    if kidx is None:
        return []

    j = kidx + 1
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j >= len(lines):
        return []

    # first non-empty line after K_POINTS is N
    try:
        n = int(lines[j].strip().split()[0])
    except Exception:
        return []

    labels: List[str] = []
    for k in range(j + 1, min(len(lines), j + 1 + n)):
        parts = lines[k].split()
        if not parts:
            continue
        labels.append(normalize_hs_label(parts[0]))
    return labels


def parse_plotband_xcoords(plotband_log_text: str) -> List[float]:
    """
    Extract x coordinates of high-symmetry points from plotband.x output.
    Lines look like:
      high-symmetry point: 0.0000 0.0000 0.0000  x coordinate  0.0000
    """
    xs: List[float] = []
    # robust: capture last float on "x coordinate" line
    rx = re.compile(r"x\s+coordinate\s+([-+0-9\.Ee]+)", re.I)
    for line in plotband_log_text.splitlines():
        if "high-symmetry point" in line.lower() and "x coordinate" in line.lower():
            m = rx.search(line)
            if m:
                v = safe_float(m.group(1))
                if v is not None:
                    xs.append(float(v))
    return xs


def extract_band_ticks(band_in_path: Optional[Path], plotband_log_path: Optional[Path]) -> List[BandTick]:
    """
    Combine labels from espresso.band.in with xcoords from espresso.log.plotband.
    If counts mismatch, we match up to the shorter length and warn.
    """
    if band_in_path is None or plotband_log_path is None:
        return []

    band_in_text = read_text(Path(band_in_path))
    plotband_text = read_text(Path(plotband_log_path))
    if not band_in_text or not plotband_text:
        return []

    labels = parse_band_input_labels(band_in_text)
    xs = parse_plotband_xcoords(plotband_text)
    n = min(len(labels), len(xs))
    if n == 0:
        return []
    ticks = [BandTick(label=labels[i], x=xs[i]) for i in range(n)]
    return ticks


def format_band_ticks(ticks: List[BandTick]) -> List[str]:
    """
    Pretty formatting + gnuplot xtics suggestion.
    """
    if not ticks:
        return []
    lines: List[str] = []
    lines.append("Band-path ticks (from espresso.band.in + espresso.log.plotband):")
    lines.append("  Label      x")
    for t in ticks:
        lines.append(f"  {t.label:<6}  {t.x:10.4f}")

    # gnuplot xtics
    xtics = ", ".join([f"'{t.label}' {t.x:.4f}" for t in ticks])
    lines.append("")
    lines.append("Gnuplot tip:")
    lines.append(f"  set xtics ({xtics})")
    return lines


# ----------------------------
# Report formatters
# ----------------------------

def format_one_output_report(info: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("Quantum ESPRESSO pw.x summary")
    lines.append(f"Output source                 : {info.get('source', '-')}")
    lines.append("")
    if info.get("total_energy_ry") is not None:
        lines.append(f"Total energy                  : {info['total_energy_ry']:.10f} Ry ({info.get('total_energy_ev', 0.0):.10f} eV)")
    else:
        lines.append("Total energy                  : NOT FOUND")

    fermi = info.get("fermi_ev")
    lines.append(f"Fermi energy                  : {fmt_float(fermi, 10)} eV" if fermi is not None else "Fermi energy                  : NOT FOUND")

    lines.append(f"Number of electrons (NELECT)  : {fmt_float(info.get('nelect'), 1)}")
    lines.append(f"Number of k-points (NKPTS)    : {fmt_int(info.get('nkpts'))}")
    lines.append(f"Number of bands / states (NBND): {fmt_int(info.get('nbnd'))}")

    # Band edges / gap
    gap = info.get("band_gap_ev")
    homo = info.get("homo_ev")
    lumo = info.get("lumo_ev")
    if gap is not None:
        metal = info.get("metal_like")
        lines.append(f"Band gap estimate             : {gap:.6f} eV (metal-like: {'YES' if metal else 'NO'})")
    else:
        lines.append("Band gap estimate             : NOT FOUND (need HOMO/LUMO lines or eigenvalue XML)")
    if homo is not None and lumo is not None:
        lines.append(f"Highest occupied (HOMO)       : {homo:.6f} eV")
        lines.append(f"Lowest unoccupied (LUMO)      : {lumo:.6f} eV")

    # Cell metrics (if present)
    if info.get("cell_a_ang") is not None:
        lines.append("")
        lines.append("Cell metrics (Å, degrees):")
        lines.append(f"  a, b, c                  : {info['cell_a_ang']:.6f} {info['cell_b_ang']:.6f} {info['cell_c_ang']:.6f} Å")
        lines.append(f"  alpha, beta, gamma       : {info.get('cell_alpha_deg', 0.0):.3f} {info.get('cell_beta_deg', 0.0):.3f} {info.get('cell_gamma_deg', 0.0):.3f} deg")
        lines.append(f"  volume                   : {info.get('cell_volume_ang3', 0.0):.6f} Å^3")
        if info.get("cell_vectors_ang"):
            lines.append("  vectors (Å):")
            for row in info["cell_vectors_ang"]:
                lines.append(f"    {row[0]: .6f}  {row[1]: .6f}  {row[2]: .6f}")

    # Pressure / stress
    if info.get("pressure_kbar") is not None or info.get("stress_kbar") is not None:
        lines.append("")
        if info.get("pressure_kbar") is not None:
            lines.append(f"Pressure (from output)        : {info['pressure_kbar']:.6f} kbar ({info.get('pressure_gpa', 0.0):.6f} GPa)")
        else:
            lines.append("Pressure (from output)        : NOT FOUND")
        if info.get("stress_kbar") is not None:
            lines.append("Stress tensor (kbar):")
            for row in info["stress_kbar"]:
                lines.append(f"  {row[0]: .6f}  {row[1]: .6f}  {row[2]: .6f}")
        else:
            lines.append("Stress tensor                 : NOT FOUND")

    # SCF convergence
    if info.get("scf_iterations") is not None or info.get("scf_est_accuracy_ry") is not None:
        lines.append("")
        lines.append("SCF convergence:")
        if info.get("scf_iterations") is not None:
            lines.append(f"  iterations                 : {info['scf_iterations']}")
        if info.get("scf_est_accuracy_ry") is not None:
            lines.append(f"  est. accuracy              : {info['scf_est_accuracy_ry']:.3e} Ry ({info.get('scf_est_accuracy_ev', 0.0):.3e} eV)")

    # Geometry blocks (requested)
    input_geom = info.get("input_geom") or {}
    final_geom = info.get("final_geom") or {}
    if isinstance(input_geom, dict) and (
        input_geom.get("atomic_species_lines") or input_geom.get("cell_parameters_lines") or input_geom.get("atomic_positions_lines")
    ):
        lines.append("")
        inp_file = info.get("input_file")
        lines.append(f"Input geometry (from {inp_file}):" if inp_file else "Input geometry:")
        lines.extend(format_geometry_blocks(input_geom))
    if isinstance(final_geom, dict) and (final_geom.get("cell_parameters_lines") or final_geom.get("atomic_positions_lines")):
        lines.append("")
        lines.append("Final geometry (from output):")
        lines.extend(format_geometry_blocks(final_geom))

    return "\n".join(lines)


def format_workflow_report(wf: Dict[str, Any]) -> str:
    """
    wf keys:
      - opt / scf / nscf : dicts with extracted info
      - dos_fermi_ev (optional): float
      - dos_file (optional): str
      - band_ticks (optional): List[BandTick]
    """
    opt = wf.get("opt", {}) or {}
    scf = wf.get("scf", {}) or {}
    nscf = wf.get("nscf", {}) or {}

    dos_fermi = wf.get("dos_fermi_ev")
    band_ticks: List[BandTick] = wf.get("band_ticks") or []

    lines: List[str] = []
    lines.append("Quantum ESPRESSO workflow summary")
    lines.append("")

    # "Key values" table
    lines.append("Key values (final)")
    lines.append("-" * 90)
    lines.append(f"{'Source':<24}{'OPT':>20}{'SCF':>20}{'NSCF':>20}")
    lines.append("-" * 90)

    def col(v: str) -> str:
        return f"{v:>20}"

    # Fermi energies: show SCF, NSCF, and DOS file EFermi (if available)
    lines.append(f"{'Fermi energy (SCF)':<24}{col('-')}{col(fmt_float(scf.get('fermi_ev'), 10) + ' eV' if scf.get('fermi_ev') is not None else '-')}{col('-')}")
    lines.append(f"{'Fermi energy (NSCF)':<24}{col('-')}{col('-')}{col(fmt_float(nscf.get('fermi_ev'), 10) + ' eV' if nscf.get('fermi_ev') is not None else '-')}")
    lines.append(f"{'Fermi energy (DOS file)':<24}{col('-')}{col('-')}{col(fmt_float(dos_fermi, 10) + ' eV' if dos_fermi is not None else '-')}")

    # Energies & counts
    lines.append(f"{'Total energy (Ry)':<24}{col(fmt_float(opt.get('total_energy_ry'), 10) + ' Ry' if opt.get('total_energy_ry') is not None else '-')}{col(fmt_float(scf.get('total_energy_ry'), 10) + ' Ry' if scf.get('total_energy_ry') is not None else '-')}{col(fmt_float(nscf.get('total_energy_ry'), 10) + ' Ry' if nscf.get('total_energy_ry') is not None else '-')}")
    lines.append(f"{'NELECT':<24}{col(fmt_float(opt.get('nelect'), 1) if opt.get('nelect') is not None else '-')}{col(fmt_float(scf.get('nelect'), 1) if scf.get('nelect') is not None else '-')}{col(fmt_float(nscf.get('nelect'), 1) if nscf.get('nelect') is not None else '-')}")
    lines.append(f"{'NKPTS':<24}{col(fmt_int(opt.get('nkpts')))}{col(fmt_int(scf.get('nkpts')))}{col(fmt_int(nscf.get('nkpts')))}")
    lines.append(f"{'NBND':<24}{col(fmt_int(opt.get('nbnd')))}{col(fmt_int(scf.get('nbnd')))}{col(fmt_int(nscf.get('nbnd')))}")

    # HOMO/LUMO + gap (requested)
    lines.append(f"{'HOMO (eV)':<24}{col(fmt_float(opt.get('homo_ev'), 6) if opt.get('homo_ev') is not None else '-')}{col(fmt_float(scf.get('homo_ev'), 6) if scf.get('homo_ev') is not None else '-')}{col(fmt_float(nscf.get('homo_ev'), 6) if nscf.get('homo_ev') is not None else '-')}")
    lines.append(f"{'LUMO (eV)':<24}{col(fmt_float(opt.get('lumo_ev'), 6) if opt.get('lumo_ev') is not None else '-')}{col(fmt_float(scf.get('lumo_ev'), 6) if scf.get('lumo_ev') is not None else '-')}{col(fmt_float(nscf.get('lumo_ev'), 6) if nscf.get('lumo_ev') is not None else '-')}")
    lines.append(f"{'Band gap (eV)':<24}{col(fmt_float(opt.get('band_gap_ev'), 6) if opt.get('band_gap_ev') is not None else '-')}{col(fmt_float(scf.get('band_gap_ev'), 6) if scf.get('band_gap_ev') is not None else '-')}{col(fmt_float(nscf.get('band_gap_ev'), 6) if nscf.get('band_gap_ev') is not None else '-')}")

    # Optimized cell metrics (from opt)
    if opt.get("cell_a_ang") is not None:
        abc = f"{opt.get('cell_a_ang', 0.0):.4f},{opt.get('cell_b_ang', 0.0):.4f},{opt.get('cell_c_ang', 0.0):.4f}"
        ang = f"{opt.get('cell_alpha_deg', 0.0):.2f},{opt.get('cell_beta_deg', 0.0):.2f},{opt.get('cell_gamma_deg', 0.0):.2f}"
        vol = f"{opt.get('cell_volume_ang3', 0.0):.4f}"
        lines.append(f"{'Optimized cell a,b,c (Å)':<24}{col(abc)}{col('-')}{col('-')}")
        lines.append(f"{'Optimized cell angles (deg)':<24}{col(ang)}{col('-')}{col('-')}")
        lines.append(f"{'Optimized cell volume (Å^3)':<24}{col(vol)}{col('-')}{col('-')}")

    # Pressure from opt (vc-relax) is most meaningful
    if opt.get("pressure_kbar") is not None:
        press = f"{opt['pressure_kbar']:.6f} kbar ({opt.get('pressure_gpa', 0.0):.6f} GPa)"
        lines.append(f"{'Final pressure':<24}{col(press)}{col('-')}{col('-')}")

    lines.append("-" * 90)
    lines.append("")

    # Detailed optimized cell / stress
    if opt.get("cell_a_ang") is not None:
        lines.append(f"Optimized cell (from {opt.get('source','opt')}) metrics (Å, degrees):")
        lines.append(f"  a, b, c                 : {opt['cell_a_ang']:.6f} {opt['cell_b_ang']:.6f} {opt['cell_c_ang']:.6f} Å")
        lines.append(f"  alpha, beta, gamma      : {opt.get('cell_alpha_deg',0.0):.3f} {opt.get('cell_beta_deg',0.0):.3f} {opt.get('cell_gamma_deg',0.0):.3f} deg")
        lines.append(f"  volume                  : {opt.get('cell_volume_ang3',0.0):.6f} Å^3")
        if opt.get("cell_vectors_ang"):
            lines.append("  vectors (Å):")
            for row in opt["cell_vectors_ang"]:
                lines.append(f"    {row[0]: .6f}  {row[1]: .6f}  {row[2]: .6f}")
        lines.append("")

    if opt.get("pressure_kbar") is not None or opt.get("stress_kbar") is not None:
        lines.append(f"Final pressure/stress (from {opt.get('source','opt')})")
        if opt.get("pressure_kbar") is not None:
            lines.append(f"  Pressure: {opt['pressure_kbar']:.6f} kbar ({opt.get('pressure_gpa',0.0):.6f} GPa)")
        if opt.get("stress_kbar") is not None:
            lines.append("  Stress tensor (kbar):")
            for row in opt["stress_kbar"]:
                lines.append(f"    {row[0]: .6f}  {row[1]: .6f}  {row[2]: .6f}")
        lines.append("")

    # SCF convergence details
    if scf.get("scf_iterations") is not None or scf.get("scf_est_accuracy_ry") is not None:
        lines.append(f"SCF convergence (from {scf.get('source','scf')}):")
        if scf.get("scf_iterations") is not None:
            lines.append(f"  iterations    : {scf['scf_iterations']}")
        if scf.get("scf_est_accuracy_ry") is not None:
            lines.append(f"  est. accuracy : {scf['scf_est_accuracy_ry']:.3e} Ry ({scf.get('scf_est_accuracy_ev',0.0):.3e} eV)")
        lines.append("")

    # Band ticks section
    if band_ticks:
        lines.extend(format_band_ticks(band_ticks))
        lines.append("")

    # Geometry blocks (final optimized and SCF structure)
    # Optimized final geometry: combine ATOMIC_SPECIES from the OPT input (if available)
    opt_final_geom = opt.get("final_geom") if isinstance(opt, dict) else None
    opt_input_geom = opt.get("input_geom") if isinstance(opt, dict) else None
    if isinstance(opt_final_geom, dict) and (opt_final_geom.get("cell_parameters_lines") or opt_final_geom.get("atomic_positions_lines")):
        opt_geom = dict(opt_final_geom)
        if isinstance(opt_input_geom, dict) and opt_input_geom.get("atomic_species_lines"):
            opt_geom["atomic_species_header"] = opt_input_geom.get("atomic_species_header")
            opt_geom["atomic_species_lines"] = opt_input_geom.get("atomic_species_lines")
        lines.append("Optimized final structure (from OPT output):")
        if isinstance(opt, dict) and opt.get("source"):
            lines.append(f"  source: {opt['source']}")
        if isinstance(opt, dict) and opt.get("input_file"):
            lines.append(f"  input : {opt['input_file']}")
        lines.extend(format_geometry_blocks(opt_geom))
        lines.append("")

    # SCF structure: show geometry from the SCF input file (preferred)
    scf_geom = scf.get("input_geom") if isinstance(scf, dict) else None
    if not (isinstance(scf_geom, dict) and (scf_geom.get("cell_parameters_lines") or scf_geom.get("atomic_positions_lines") or scf_geom.get("atomic_species_lines"))):
        scf_geom = scf.get("final_geom") if isinstance(scf, dict) else None

    if isinstance(scf_geom, dict) and (scf_geom.get("cell_parameters_lines") or scf_geom.get("atomic_positions_lines") or scf_geom.get("atomic_species_lines")):
        lines.append("SCF structure (from SCF input used):")
        if isinstance(scf, dict) and scf.get("source"):
            lines.append(f"  source: {scf['source']}")
        if isinstance(scf, dict) and scf.get("input_file"):
            lines.append(f"  input : {scf['input_file']}")
        lines.extend(format_geometry_blocks(scf_geom))
        lines.append("")

    return "\n".join(lines)


# ----------------------------
# Workflow summarizer
# ----------------------------

def autodetect_xml(tmpdir: Optional[Path]) -> Optional[Path]:
    """
    Try to locate QE XML under tmpdir / <prefix>.save.
    We accept:
      - <prefix>.save/espresso.xml
      - <prefix>.save/data-file-schema.xml
      - directly tmpdir/espresso.xml etc
    """
    if tmpdir is None:
        return None
    tmpdir = Path(tmpdir)
    if not tmpdir.exists():
        return None

    candidates = []
    # direct
    for name in ["espresso.xml", "data-file-schema.xml", "data-file-schema.xml.gz", "espresso.xml.gz"]:
        p = tmpdir / name
        if p.exists():
            candidates.append(p)
    # search one level deep for *.save
    for save in tmpdir.glob("*.save"):
        for name in ["espresso.xml", "data-file-schema.xml", "data-file-schema.xml.gz", "espresso.xml.gz"]:
            p = save / name
            if p.exists():
                candidates.append(p)
    return candidates[0] if candidates else None


def parse_outdir_from_input(inp_text: str) -> Optional[Path]:
    """
    Extract outdir from a QE input file text, if present.
      outdir = "/path/to/tmp"
    """
    m = re.search(r"^\s*outdir\s*=\s*['\"]([^'\"]+)['\"]", inp_text, re.M | re.I)
    if m:
        return Path(m.group(1))
    return None



# ----------------------------
# Geometry helpers (QE input-style blocks)
# ----------------------------

_CARD_HEADERS = {
    "ATOMIC_SPECIES",
    "ATOMIC_POSITIONS",
    "CELL_PARAMETERS",
    "K_POINTS",
    "OCCUPATIONS",
    "CONSTRAINTS",
    "ATOMIC_VELOCITIES",
    "ATOMIC_FORCES",
    "HUBBARD",
    "HUBBARD_U",
    "HUBBARD_ALPHA",
    "SOLVENTS",
}


def _looks_like_card_header(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if s.startswith("&"):
        return True
    head = s.split()[0].upper()
    return head in _CARD_HEADERS


def _parse_float(token: str) -> Optional[float]:
    t = token.strip().replace("D", "E").replace("d", "E")
    try:
        return float(t)
    except Exception:
        return None


def _is_atomic_pos_line(line: str) -> bool:
    s = line.strip()
    if not s or s.startswith("!") or s.startswith("#"):
        return False
    if _looks_like_card_header(s):
        return False
    toks = s.split()
    if len(toks) < 4:
        return False
    return all(_parse_float(toks[i]) is not None for i in (1, 2, 3))


def _extract_atomic_species(lines: List[str]) -> Tuple[Optional[str], List[str]]:
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("ATOMIC_SPECIES"):
            header = line.rstrip()
            block: List[str] = []
            for j in range(i + 1, len(lines)):
                s = lines[j].strip()
                if not s:
                    if block:
                        break
                    continue
                if _looks_like_card_header(s):
                    break
                if s.startswith("&"):
                    break
                block.append(lines[j].rstrip())
            return header, block
    return None, []


def _extract_cell_parameters(lines: List[str], last: bool = True) -> Tuple[Optional[str], List[str]]:
    idxs = [i for i, line in enumerate(lines) if line.strip().upper().startswith("CELL_PARAMETERS")]
    if not idxs:
        return None, []
    i = idxs[-1] if last else idxs[0]
    header = lines[i].rstrip()
    block: List[str] = []
    for j in range(1, 4):
        if i + j < len(lines):
            block.append(lines[i + j].rstrip())
    return header, block


def _extract_atomic_positions(lines: List[str], last: bool = True) -> Tuple[Optional[str], List[str]]:
    idxs = [i for i, line in enumerate(lines) if line.strip().upper().startswith("ATOMIC_POSITIONS")]
    if not idxs:
        return None, []
    i = idxs[-1] if last else idxs[0]
    header = lines[i].rstrip()
    block: List[str] = []
    for j in range(i + 1, len(lines)):
        if _is_atomic_pos_line(lines[j]):
            block.append(lines[j].rstrip())
            continue
        # Stop once we started capturing and we hit blank/new-card/namelist
        if block and (not lines[j].strip() or _looks_like_card_header(lines[j]) or lines[j].lstrip().startswith("&")):
            break
        # Skip leading blank lines
        if not block and not lines[j].strip():
            continue
        # Otherwise stop (non-empty non-pos line)
        if block:
            break
    return header, block


def parse_qe_input_geometry_text(inp_text: str) -> Dict[str, Any]:
    """Extract ATOMIC_SPECIES / CELL_PARAMETERS / ATOMIC_POSITIONS blocks from a QE input."""
    lines = inp_text.splitlines()
    species_header, species_lines = _extract_atomic_species(lines)
    cell_header, cell_lines = _extract_cell_parameters(lines, last=False)
    pos_header, pos_lines = _extract_atomic_positions(lines, last=False)
    return {
        "atomic_species_header": species_header,
        "atomic_species_lines": species_lines,
        "cell_parameters_header": cell_header,
        "cell_parameters_lines": cell_lines,
        "atomic_positions_header": pos_header,
        "atomic_positions_lines": pos_lines,
    }


def parse_final_geometry_from_pw_output_text(out_text: str) -> Dict[str, Any]:
    """Extract final geometry from a relax/vc-relax pw.x output.

    Prefers the "Begin final coordinates" block if present; otherwise falls back to
    the last ATOMIC_POSITIONS/CELL_PARAMETERS-like blocks found.
    """
    lines = out_text.splitlines()

    # Prefer explicit final-coordinates block
    begin_idxs = [i for i, l in enumerate(lines) if "begin final coordinates" in l.lower()]
    if begin_idxs:
        i0 = begin_idxs[-1]
        j0 = None
        for j in range(i0 + 1, len(lines)):
            if "end final coordinates" in lines[j].lower():
                j0 = j
                break
        sub = lines[i0 + 1 : (j0 if j0 is not None else len(lines))]
        cell_header, cell_lines = _extract_cell_parameters(sub, last=True)
        pos_header, pos_lines = _extract_atomic_positions(sub, last=False)
        return {
            "cell_parameters_header": cell_header,
            "cell_parameters_lines": cell_lines,
            "atomic_positions_header": pos_header,
            "atomic_positions_lines": pos_lines,
        }

    # Fallback: last occurrences anywhere in output
    cell_header, cell_lines = _extract_cell_parameters(lines, last=True)
    pos_header, pos_lines = _extract_atomic_positions(lines, last=True)
    return {
        "cell_parameters_header": cell_header,
        "cell_parameters_lines": cell_lines,
        "atomic_positions_header": pos_header,
        "atomic_positions_lines": pos_lines,
    }


def format_geometry_blocks(geom: Dict[str, Any]) -> List[str]:
    """Format geometry blocks back to QE-style text."""
    out: List[str] = []

    sp_h = geom.get("atomic_species_header")
    sp = geom.get("atomic_species_lines") or []
    if sp_h and sp:
        out.append(sp_h)
        out.extend(sp)
        out.append("")

    cell_h = geom.get("cell_parameters_header")
    cell = geom.get("cell_parameters_lines") or []
    if cell_h and cell:
        out.append(cell_h)
        out.extend(cell)
        out.append("")

    pos_h = geom.get("atomic_positions_header")
    pos = geom.get("atomic_positions_lines") or []
    if pos_h and pos:
        out.append(pos_h)
        out.extend(pos)
        out.append("")

    return out


def resolve_input_file_path(raw: Optional[str], out_dir: Path) -> Optional[Path]:
    """Resolve the pw.x-reported input path against the output directory."""
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p
    # Sometimes QE prints only the filename; resolve relative to where the log is.
    cand = (out_dir / raw).resolve()
    if cand.exists():
        return cand
    # Last resort: try basename in out_dir
    cand2 = (out_dir / Path(raw).name).resolve()
    if cand2.exists():
        return cand2
    return None


def summarize_one_output(out_path: Path, prefer_xml: bool = False, xml_path: Optional[Path] = None) -> Dict[str, Any]:
    out_text = read_text(out_path)
    info_text = parse_pw_output_text(out_text)
    info_text["source"] = str(out_path)

    # Try to locate the QE input file used for this run (best source for geometry)
    inp_path: Optional[Path] = None
    raw_inp = info_text.get("input_file")
    if isinstance(raw_inp, str) and raw_inp.strip():
        inp_path = resolve_input_file_path(raw_inp, out_path.parent)
    if inp_path is None:
        # Legacy fallback: same stem but .in (often fails with names like espresso.log.scf)
        guess_inp = out_path.with_suffix(".in")
        if guess_inp.exists():
            inp_path = guess_inp

    input_geom: Optional[Dict[str, Any]] = None
    inp_text: Optional[str] = None
    if inp_path is not None and inp_path.exists():
        inp_text = read_text(inp_path)
        input_geom = parse_qe_input_geometry_text(inp_text)

    # Final geometry (for relax/vc-relax) from the pw.x output itself
    final_geom = parse_final_geometry_from_pw_output_text(out_text)

    xml_info: Dict[str, Any] = {}
    if prefer_xml:
        # If xml_path not given, try to auto-detect from outdir in the corresponding input
        if xml_path is not None and Path(xml_path).exists():
            xml_info = parse_qe_xml(Path(xml_path))
        else:
            if inp_text is not None:
                outdir = parse_outdir_from_input(inp_text)
                if outdir:
                    auto_xml = autodetect_xml(outdir)
                    if auto_xml:
                        xml_info = parse_qe_xml(auto_xml)

    merged = merge_info(info_text, xml_info, prefer_xml=prefer_xml)

    # Attach geometry blocks (for printing / saving into reports)
    if inp_path is not None:
        merged["input_file"] = str(inp_path)
    if input_geom is not None:
        merged["input_geom"] = input_geom
    if final_geom.get("atomic_positions_lines") or final_geom.get("cell_parameters_lines"):
        merged["final_geom"] = final_geom

    return merged


def summarize_workflow(
    opt_path: Optional[Path],
    scf_path: Optional[Path],
    nscf_path: Optional[Path],
    prefer_xml: bool,
    xml_path: Optional[Path],
    dos_data_path: Optional[Path],
    band_in_path: Optional[Path],
    plotband_log_path: Optional[Path],
) -> Dict[str, Any]:
    wf: Dict[str, Any] = {}

    if opt_path and Path(opt_path).exists():
        wf["opt"] = summarize_one_output(Path(opt_path), prefer_xml=prefer_xml, xml_path=xml_path)
    else:
        wf["opt"] = {}

    if scf_path and Path(scf_path).exists():
        wf["scf"] = summarize_one_output(Path(scf_path), prefer_xml=prefer_xml, xml_path=xml_path)
    else:
        wf["scf"] = {}

    if nscf_path and Path(nscf_path).exists():
        wf["nscf"] = summarize_one_output(Path(nscf_path), prefer_xml=False, xml_path=None)
        # NOTE: typically NSCF outputs may not have XML in the same place; keep text-only by default
    else:
        wf["nscf"] = {}

    # DOS file EFermi
    dos_info = parse_dos_data_file(dos_data_path)
    if "dos_fermi_ev" in dos_info:
        wf["dos_fermi_ev"] = dos_info["dos_fermi_ev"]
        wf["dos_file"] = str(dos_data_path) if dos_data_path else None

    # Band ticks
    ticks = extract_band_ticks(band_in_path, plotband_log_path)
    if ticks:
        wf["band_ticks"] = ticks

    return wf


# ----------------------------
# Interactive main
# ----------------------------

def interactive_band_ticks_only() -> str:
    band_in = ask("Band input file (bands.x) [espresso.band.in]", "espresso.band.in")
    plotband_log = ask("plotband.x output log [espresso.log.plotband]", "espresso.log.plotband")
    ticks = extract_band_ticks(Path(band_in), Path(plotband_log))
    if not ticks:
        print("No band ticks found (check file names / contents).")
        return ""
    report = "\n".join(format_band_ticks(ticks))
    print(report)
    return report


def interactive_main() -> None:
    print("=" * 74)
    print("Quantum ESPRESSO extractor (interactive)")
    print("=" * 74)
    print("1) Single-output summary (one pw.x output)")
    print("2) Workflow summary (opt + scf + nscf + optional band ticks)")
    print("3) Band ticks only (espresso.band.in + espresso.log.plotband)")
    print("q) Quit")
    sel = ask("Select [1/2/3/q]", "2").lower()
    if sel in {"q", "quit", "exit"}:
        return

    if sel == "1":
        out_path = ask("pw.x output file", "espresso.log.scf")
        prefer_xml = ask_bool("Prefer QE XML for values when available?", default=True)
        xml_path_s = ask("QE XML path (espresso.xml or data-file-schema.xml), blank to auto-detect", "")
        xml_path = Path(xml_path_s) if xml_path_s.strip() else None
        info = summarize_one_output(Path(out_path), prefer_xml=prefer_xml, xml_path=xml_path)
        report = format_one_output_report(info)
        print(report)
        if ask_bool("Write report to text file?", default=True):
            out_file = ask("Output file", "qe_summary.txt")
            Path(out_file).write_text(report, encoding="utf-8")
            print(f"Wrote: {Path(out_file).resolve()}")
        return

    if sel == "3":
        report = interactive_band_ticks_only()
        if report and ask_bool("Write ticks to text file?", default=True):
            out_file = ask("Output file", "band_ticks.txt")
            Path(out_file).write_text(report, encoding="utf-8")
            print(f"Wrote: {Path(out_file).resolve()}")
        return

    # Workflow summary
    opt_path_s = ask("Optimisation output (relax/vc-relax)", "espresso.log.opt")
    scf_path_s = ask("SCF output", "espresso.log.scf")
    nscf_path_s = ask("NSCF (DOS) output", "espresso.log.nscf")

    prefer_xml = ask_bool("Prefer QE XML for values when available (for SCF)?", default=True)
    xml_path_s = ask("QE XML path (blank to auto-detect)", "")
    xml_path = Path(xml_path_s) if xml_path_s.strip() else None

    # DOS data file for EFermi
    dos_data_s = ask("DOS data file (for EFermi) [espresso.dos]", "espresso.dos")
    dos_data = Path(dos_data_s) if dos_data_s.strip() else None

    # Optional band ticks extraction
    do_ticks = ask_bool("Also extract band-path ticks from plotband.x?", default=True)
    band_in = None
    plotband_log = None
    if do_ticks:
        band_in_s = ask("Band input file (bands.x) [espresso.band.in]", "espresso.band.in")
        plotband_s = ask("plotband.x output log [espresso.log.plotband]", "espresso.log.plotband")
        band_in = Path(band_in_s) if band_in_s.strip() else None
        plotband_log = Path(plotband_s) if plotband_s.strip() else None

    wf = summarize_workflow(
        opt_path=Path(opt_path_s) if opt_path_s.strip() else None,
        scf_path=Path(scf_path_s) if scf_path_s.strip() else None,
        nscf_path=Path(nscf_path_s) if nscf_path_s.strip() else None,
        prefer_xml=prefer_xml,
        xml_path=xml_path,
        dos_data_path=dos_data,
        band_in_path=band_in,
        plotband_log_path=plotband_log,
    )

    report = format_workflow_report(wf)
    print(report)

    if ask_bool("Write report to text file?", default=True):
        out_file = ask("Output file", "qe_summary.txt")
        try:
            Path(out_file).write_text(report, encoding="utf-8")
            print(f"\nWrote: {Path(out_file).resolve()}")
        except Exception as e:
            print(f"ERROR: could not write report: {e}")


def main() -> None:
    try:
        interactive_main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()

