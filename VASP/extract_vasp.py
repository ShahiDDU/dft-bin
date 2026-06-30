#!/usr/bin/env python3
"""vasp_scf_extract.py

Extract key information from a VASP SCF run and print it in plain text.

Supports (auto-detected):
  - OUTCAR      (stream parsed; good for NELECT/NKPTS/NBANDS/E-fermi/TOTEN)
  - OSZICAR     (tiny; good fallback for total energy)
  - vasprun.xml (optional; useful when OUTCAR is huge; can estimate band gap)

Typical usage
-------------
Interactive wizard:
  python3 vasp_scf_extract.py

Non-interactive (run directory):
  python3 vasp_scf_extract.py --dir /path/to/run

Force using vasprun.xml when present:
  python3 vasp_scf_extract.py --prefer-xml

Write to a text file:
  python3 vasp_scf_extract.py --out scf_summary.txt

Notes on band gap
-----------------
This script reports a *band-gap estimate* from eigenvalues + occupations.
For metals / smeared occupations, the estimate will usually be ~0 eV.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import textwrap
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from math import inf
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# -------------------------
# Data model
# -------------------------


@dataclass
class ScfSummary:
    # Provenance
    run_dir: Path
    used_outcar: Optional[Path] = None
    used_oszicar: Optional[Path] = None
    used_vasprun: Optional[Path] = None
    parse_notes: List[str] = field(default_factory=list)

    # Extracted quantities
    total_energy_ev: Optional[float] = None
    total_energy_source: Optional[str] = None

    fermi_energy_ev: Optional[float] = None
    nelect: Optional[float] = None
    nkpts: Optional[int] = None
    nbands: Optional[int] = None

    # Band-gap estimate
    gap_ev: Optional[float] = None
    vbm_ev: Optional[float] = None
    cbm_ev: Optional[float] = None
    gap_method: Optional[str] = None


# -------------------------
# Helpers
# -------------------------


_float_re = r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?"

_re_toten = re.compile(r"free\s+energy\s+TOTEN\s*=\s*(%s)" % _float_re)
_re_efermi = re.compile(r"E-fermi\s*:\s*(%s)" % _float_re)
_re_nelect = re.compile(r"\bNELECT\b\s*=\s*(%s)" % _float_re)
_re_nkpts = re.compile(r"\bNKPTS\b\s*=\s*(\d+)")
_re_nbands = re.compile(r"\bNBANDS\b\s*=\s*(\d+)")

# OUTCAR eigenvalues table rows:
#   band_index   energy   occupation
_re_eig_row = re.compile(r"^\s*\d+\s+(%s)\s+(%s)\s*$" % (_float_re, _float_re))

# OSZICAR final step (varies with VASP versions)
_re_osz_e0 = re.compile(r"\bE0=\s*(%s)" % _float_re)
_re_osz_f = re.compile(r"\bF=\s*(%s)" % _float_re)


def _human_size(nbytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(nbytes)
    for u in units:
        if x < 1024.0:
            return f"{x:.1f}{u}"
        x /= 1024.0
    return f"{x:.1f}PB"


def _safe_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except Exception:
        return None


def _safe_int(s: str) -> Optional[int]:
    try:
        return int(s)
    except Exception:
        return None


def _pick_file(run_dir: Path, candidates: Sequence[str]) -> Optional[Path]:
    for name in candidates:
        p = run_dir / name
        if p.exists() and p.is_file():
            return p
    return None


# -------------------------
# Parsers
# -------------------------


def parse_oszicar(path: Path) -> Tuple[Optional[float], Optional[str]]:
    """Return (energy_eV, source_label) from OSZICAR."""
    energy_e0: Optional[float] = None
    energy_f: Optional[float] = None

    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m0 = _re_osz_e0.search(line)
                if m0:
                    v = _safe_float(m0.group(1))
                    if v is not None:
                        energy_e0 = v
                mf = _re_osz_f.search(line)
                if mf:
                    v = _safe_float(mf.group(1))
                    if v is not None:
                        energy_f = v
    except Exception:
        return None, None

    # Prefer E0 (0K energy) when present; else fall back to F
    if energy_e0 is not None:
        return energy_e0, "OSZICAR (E0)"
    if energy_f is not None:
        return energy_f, "OSZICAR (F)"
    return None, None


def parse_outcar_stream(
    path: Path,
    want_gap: bool = True,
    gap_tol_ev: float = 1e-4,
) -> Dict[str, object]:
    """Stream-parse OUTCAR and return dict with keys:

      toten, efermi, nelect, nkpts, nbands, gap, vbm, cbm

    Gap algorithm (estimate):
      After each 'E-fermi:' line, reset VBM/CBM.
      While reading the following eigenvalue tables, update:
        VBM = max(E <= Efermi + tol)
        CBM = min(E >= Efermi - tol)
      At EOF, use the *last* (final) VBM/CBM to compute gap = max(0, CBM-VBM).

    This is only an *estimate* (especially for smeared metals).
    """

    toten: Optional[float] = None
    efermi: Optional[float] = None
    nelect: Optional[float] = None
    nkpts: Optional[int] = None
    nbands: Optional[int] = None

    # Gap tracking
    vbm = -inf
    cbm = inf
    in_eig_table = False

    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                # Scalar values
                mt = _re_toten.search(line)
                if mt:
                    v = _safe_float(mt.group(1))
                    if v is not None:
                        toten = v

                mf = _re_efermi.search(line)
                if mf:
                    v = _safe_float(mf.group(1))
                    if v is not None:
                        efermi = v
                        # Reset gap trackers at each iteration; we keep the last
                        vbm = -inf
                        cbm = inf
                        in_eig_table = False

                me = _re_nelect.search(line)
                if me:
                    v = _safe_float(me.group(1))
                    if v is not None:
                        nelect = v

                mk = _re_nkpts.search(line)
                if mk:
                    v = _safe_int(mk.group(1))
                    if v is not None:
                        nkpts = v

                mb = _re_nbands.search(line)
                if mb:
                    v = _safe_int(mb.group(1))
                    if v is not None:
                        nbands = v

                if not want_gap:
                    continue

                # Detect eigenvalue table start
                # Typical header:
                #   band No.  band energies     occupation
                if "band energies" in line and "occupation" in line and "band" in line.lower():
                    in_eig_table = True
                    continue

                if not in_eig_table:
                    continue

                # Parse eigenvalue rows
                mrow = _re_eig_row.match(line)
                if mrow and efermi is not None:
                    e = _safe_float(mrow.group(1))
                    if e is None:
                        continue
                    # Occupation exists but we don't need it for this gap method
                    if e <= efermi + gap_tol_ev:
                        if e > vbm:
                            vbm = e
                    if e >= efermi - gap_tol_ev:
                        if e < cbm:
                            cbm = e
                    continue

                # End of table on first non-row line (blank / new header)
                if line.strip() == "" or line.lstrip().startswith("k-point") or line.lower().startswith("spin"):
                    in_eig_table = False

    except Exception as exc:
        raise RuntimeError(f"Failed reading OUTCAR: {path}: {exc}")

    gap: Optional[float] = None
    if want_gap and efermi is not None and vbm > -inf and cbm < inf:
        gap = max(0.0, cbm - vbm)

    return {
        "toten": toten,
        "efermi": efermi,
        "nelect": nelect,
        "nkpts": nkpts,
        "nbands": nbands,
        "gap": gap,
        "vbm": None if vbm == -inf else vbm,
        "cbm": None if cbm == inf else cbm,
    }


def parse_vasprun_xml_stream(
    path: Path,
    occ_eps: float = 1e-3,
) -> Dict[str, object]:
    """Stream-parse vasprun.xml.

    Extracts (when present):
      - NELECT, NKPTS, NBANDS
      - efermi
      - final energies (e_fr_energy, e_0_energy)
      - band-gap estimate from eigenvalues + occupations

    Gap method (occupation-based):
      VBM = max energy where occ > occ_eps
      CBM = min energy where occ < occ_eps
      gap = max(0, CBM - VBM)

    This is only an estimate, but works well for typical insulators/semiconductors.
    """

    nelect: Optional[float] = None
    nkpts: Optional[int] = None
    nbands: Optional[int] = None
    efermi: Optional[float] = None

    # Energies (optional)
    e_fr_energy: Optional[float] = None
    e_0_energy: Optional[float] = None

    # Gap from eigenvalues/occupations
    vbm = -inf
    cbm = inf
    in_eigenvalues = False

    # We use iterparse with start/end so we can track when we are inside eigenvalues
    try:
        for event, elem in ET.iterparse(path, events=("start", "end")):
            if event == "start" and elem.tag == "eigenvalues":
                in_eigenvalues = True

            if event != "end":
                continue

            if elem.tag == "i":
                name = (elem.attrib.get("name") or "").strip().lower()
                text = (elem.text or "").strip()
                if not text:
                    elem.clear()
                    continue

                if name == "nelect":
                    v = _safe_float(text)
                    if v is not None:
                        nelect = v
                elif name == "nkpts":
                    v = _safe_int(text)
                    if v is not None:
                        nkpts = v
                elif name == "nbands":
                    v = _safe_int(text)
                    if v is not None:
                        nbands = v
                elif name == "efermi":
                    v = _safe_float(text)
                    if v is not None:
                        efermi = v
                elif name == "e_fr_energy":
                    v = _safe_float(text)
                    if v is not None:
                        e_fr_energy = v
                elif name == "e_0_energy":
                    v = _safe_float(text)
                    if v is not None:
                        e_0_energy = v

            elif in_eigenvalues and elem.tag == "r":
                # eigenvalues rows are usually: "energy occupation" (2 floats)
                t = (elem.text or "").strip()
                if t:
                    parts = t.split()
                    if len(parts) >= 2:
                        e = _safe_float(parts[0])
                        occ = _safe_float(parts[1])
                        if e is not None and occ is not None:
                            if occ > occ_eps:
                                if e > vbm:
                                    vbm = e
                            if occ < occ_eps:
                                if e < cbm:
                                    cbm = e

            elif elem.tag == "eigenvalues":
                in_eigenvalues = False

            elem.clear()

    except ET.ParseError as exc:
        raise RuntimeError(f"Failed parsing vasprun.xml (ParseError): {path}: {exc}")
    except Exception as exc:
        raise RuntimeError(f"Failed parsing vasprun.xml: {path}: {exc}")

    gap: Optional[float] = None
    if vbm > -inf and cbm < inf:
        gap = max(0.0, cbm - vbm)

    return {
        "nelect": nelect,
        "nkpts": nkpts,
        "nbands": nbands,
        "efermi": efermi,
        "e_fr_energy": e_fr_energy,
        "e_0_energy": e_0_energy,
        "gap": gap,
        "vbm": None if vbm == -inf else vbm,
        "cbm": None if cbm == inf else cbm,
    }


# -------------------------
# Core logic
# -------------------------


def build_summary(
    run_dir: Path,
    prefer_xml: bool,
    outcar_size_mb_threshold: float,
    want_gap: bool,
    gap_tol_ev: float,
    xml_occ_eps: float,
) -> ScfSummary:
    run_dir = run_dir.expanduser().resolve()
    s = ScfSummary(run_dir=run_dir)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    outcar = _pick_file(run_dir, ["OUTCAR", "outcar", "OUTCAR.gz"])  # gz not handled, but kept for message
    oszicar = _pick_file(run_dir, ["OSZICAR", "oszicar"]) 
    vasprun = _pick_file(run_dir, ["vasprun.xml", "VASPRUN.XML"]) 

    # Decide parser strategy
    outcar_size_mb: Optional[float] = None
    if outcar and outcar.exists() and outcar.is_file() and outcar.suffix != ".gz":
        outcar_size_mb = outcar.stat().st_size / (1024.0 * 1024.0)

    use_xml = False
    if prefer_xml and vasprun is not None:
        use_xml = True
        s.parse_notes.append("prefer-xml: using vasprun.xml")
    elif outcar_size_mb is not None and outcar_size_mb >= outcar_size_mb_threshold and vasprun is not None:
        use_xml = True
        s.parse_notes.append(
            f"OUTCAR is large ({outcar_size_mb:.1f} MB >= {outcar_size_mb_threshold:.1f} MB): using vasprun.xml"
        )

    # 1) Always try OUTCAR for scalars unless it's missing / gz
    if outcar is not None and outcar.exists() and outcar.suffix != ".gz" and not use_xml:
        s.used_outcar = outcar
        d = parse_outcar_stream(outcar, want_gap=want_gap, gap_tol_ev=gap_tol_ev)
        s.total_energy_ev = d.get("toten")  # type: ignore
        if s.total_energy_ev is not None:
            s.total_energy_source = "OUTCAR (TOTEN)"
        s.fermi_energy_ev = d.get("efermi")  # type: ignore
        s.nelect = d.get("nelect")  # type: ignore
        s.nkpts = d.get("nkpts")  # type: ignore
        s.nbands = d.get("nbands")  # type: ignore
        if want_gap:
            s.gap_ev = d.get("gap")  # type: ignore
            s.vbm_ev = d.get("vbm")  # type: ignore
            s.cbm_ev = d.get("cbm")  # type: ignore
            if s.gap_ev is not None:
                s.gap_method = f"OUTCAR eigenvalues vs E-fermi (tol={gap_tol_ev:g} eV)"

    # 2) If using XML, parse it for scalars/gap (and possibly energies)
    if use_xml:
        if vasprun is None:
            s.parse_notes.append("prefer-xml requested but vasprun.xml not found; falling back")
        else:
            s.used_vasprun = vasprun
            xd = parse_vasprun_xml_stream(vasprun, occ_eps=xml_occ_eps)

            # Prefer XML values when OUTCAR not used
            if s.nelect is None:
                s.nelect = xd.get("nelect")  # type: ignore
            if s.nkpts is None:
                s.nkpts = xd.get("nkpts")  # type: ignore
            if s.nbands is None:
                s.nbands = xd.get("nbands")  # type: ignore
            if s.fermi_energy_ev is None:
                s.fermi_energy_ev = xd.get("efermi")  # type: ignore

            # Total energy: try to take e_fr_energy first
            if s.total_energy_ev is None:
                e_fr = xd.get("e_fr_energy")
                e0 = xd.get("e_0_energy")
                if isinstance(e_fr, float):
                    s.total_energy_ev = e_fr
                    s.total_energy_source = "vasprun.xml (e_fr_energy)"
                elif isinstance(e0, float):
                    s.total_energy_ev = e0
                    s.total_energy_source = "vasprun.xml (e_0_energy)"

            if want_gap:
                gap = xd.get("gap")
                vbm = xd.get("vbm")
                cbm = xd.get("cbm")
                if isinstance(gap, float):
                    s.gap_ev = gap
                    s.vbm_ev = vbm if isinstance(vbm, float) else None
                    s.cbm_ev = cbm if isinstance(cbm, float) else None
                    s.gap_method = f"vasprun.xml eigenvalues+occ (occ_eps={xml_occ_eps:g})"

    # 3) OSZICAR as fallback for energy
    if oszicar is not None:
        s.used_oszicar = oszicar
        if s.total_energy_ev is None:
            e, src = parse_oszicar(oszicar)
            if e is not None:
                s.total_energy_ev = e
                s.total_energy_source = src

    # 4) If OUTCAR was skipped because it's large but we didn't use XML, still parse scalars quickly
    if s.used_outcar is None and outcar is not None and outcar.exists() and outcar.suffix != ".gz" and not use_xml:
        s.used_outcar = outcar
        d = parse_outcar_stream(outcar, want_gap=False)
        if s.total_energy_ev is None and d.get("toten") is not None:
            s.total_energy_ev = d.get("toten")  # type: ignore
            s.total_energy_source = "OUTCAR (TOTEN)"
        if s.fermi_energy_ev is None:
            s.fermi_energy_ev = d.get("efermi")  # type: ignore
        if s.nelect is None:
            s.nelect = d.get("nelect")  # type: ignore
        if s.nkpts is None:
            s.nkpts = d.get("nkpts")  # type: ignore
        if s.nbands is None:
            s.nbands = d.get("nbands")  # type: ignore

    # Warn about gz
    if outcar is not None and outcar.suffix == ".gz":
        s.parse_notes.append("OUTCAR.gz detected but gzip reading is not implemented; use gunzip or rely on vasprun.xml")

    return s


def format_summary(summary: ScfSummary, fields: Sequence[str]) -> str:
    """Format the summary in plain text."""

    # Normalize requested fields
    wanted = {f.lower() for f in fields}

    lines: List[str] = []
    lines.append(f"Run directory : {summary.run_dir}")

    if summary.used_outcar:
        try:
            sz = summary.used_outcar.stat().st_size
            lines.append(f"OUTCAR        : {summary.used_outcar.name} ({_human_size(sz)})")
        except Exception:
            lines.append(f"OUTCAR        : {summary.used_outcar.name}")
    else:
        lines.append("OUTCAR        : (not used / not found)")

    if summary.used_vasprun:
        try:
            sz = summary.used_vasprun.stat().st_size
            lines.append(f"vasprun.xml   : {summary.used_vasprun.name} ({_human_size(sz)})")
        except Exception:
            lines.append(f"vasprun.xml   : {summary.used_vasprun.name}")
    else:
        lines.append("vasprun.xml   : (not used / not found)")

    if summary.used_oszicar:
        lines.append(f"OSZICAR       : {summary.used_oszicar.name}")
    else:
        lines.append("OSZICAR       : (not found)")

    if summary.parse_notes:
        lines.append("Notes         :")
        for n in summary.parse_notes:
            lines.append(f"  - {n}")

    lines.append("")

    def add(key: str, value: str) -> None:
        lines.append(f"{key:<18} {value}")

    if "energy" in wanted or "all" in wanted:
        if summary.total_energy_ev is None:
            add("Total energy", "(not found)")
        else:
            src = f"  [{summary.total_energy_source}]" if summary.total_energy_source else ""
            add("Total energy", f"{summary.total_energy_ev:.10f} eV{src}")

    if "fermi" in wanted or "all" in wanted:
        if summary.fermi_energy_ev is None:
            add("Fermi energy", "(not found)")
        else:
            add("Fermi energy", f"{summary.fermi_energy_ev:.6f} eV")

    if "nelect" in wanted or "all" in wanted:
        if summary.nelect is None:
            add("NELECT", "(not found)")
        else:
            add("NELECT", f"{summary.nelect:.6f}")

    if "nkpts" in wanted or "all" in wanted:
        if summary.nkpts is None:
            add("NKPTS", "(not found)")
        else:
            add("NKPTS", str(summary.nkpts))

    if "nbands" in wanted or "all" in wanted:
        if summary.nbands is None:
            add("NBANDS", "(not found)")
        else:
            add("NBANDS", str(summary.nbands))

    if "gap" in wanted or "all" in wanted:
        if summary.gap_ev is None:
            add("Band gap", "(not found)")
        else:
            method = f"  [{summary.gap_method}]" if summary.gap_method else ""
            add("Band gap", f"{summary.gap_ev:.6f} eV{method}")
            if summary.vbm_ev is not None:
                add("  VBM", f"{summary.vbm_ev:.6f} eV")
            if summary.cbm_ev is not None:
                add("  CBM", f"{summary.cbm_ev:.6f} eV")

    return "\n".join(lines) + "\n"


# -------------------------
# Interactive wizard
# -------------------------


def _ask(prompt: str, default: Optional[str] = None) -> str:
    if default:
        p = f"{prompt} [{default}]: "
    else:
        p = f"{prompt}: "
    ans = input(p).strip()
    return ans if ans else (default or "")


def _ask_yesno(prompt: str, default: bool = True) -> bool:
    yn = "Y/n" if default else "y/N"
    ans = input(f"{prompt} ({yn}): ").strip().lower()
    if not ans:
        return default
    return ans in {"y", "yes", "1", "true", "t"}


def _interactive_fields() -> List[str]:
    print("\nSelect fields to extract:")
    print("  1) Total energy")
    print("  2) Fermi energy")
    print("  3) NELECT")
    print("  4) NKPTS")
    print("  5) NBANDS")
    print("  6) Band gap estimate")
    print("  A) All")
    raw = _ask("Enter choices (comma-separated)", "A")
    raw = raw.replace(" ", "")
    if not raw or raw.upper() == "A":
        return ["all"]

    mapping = {
        "1": "energy",
        "2": "fermi",
        "3": "nelect",
        "4": "nkpts",
        "5": "nbands",
        "6": "gap",
    }
    out: List[str] = []
    for token in raw.split(","):
        if token.upper() == "A":
            return ["all"]
        if token in mapping:
            out.append(mapping[token])
    return out or ["all"]


# -------------------------
# CLI
# -------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )

    p.add_argument("--dir", default=".", help="VASP run directory (default: current directory)")
    p.add_argument("--prefer-xml", action="store_true", help="Prefer vasprun.xml when present")
    p.add_argument(
        "--outcar-threshold-mb",
        type=float,
        default=200.0,
        help="If OUTCAR is larger than this, prefer vasprun.xml when available (default: 200 MB)",
    )

    p.add_argument("--no-gap", action="store_true", help="Skip band-gap estimation")
    p.add_argument("--gap-tol", type=float, default=1e-4, help="OUTCAR gap tolerance around E-fermi (default: 1e-4 eV)")
    p.add_argument(
        "--xml-occ-eps",
        type=float,
        default=1e-3,
        help="Occupation threshold for vasprun.xml gap estimate (default: 1e-3)",
    )

    p.add_argument(
        "--fields",
        default="all",
        help="Comma-separated fields: energy,fermi,nelect,nkpts,nbands,gap,all (default: all)",
    )
    p.add_argument("--out", default=None, help="Write output text to this file")
    p.add_argument("--interactive", action="store_true", help="Launch interactive wizard")

    args = p.parse_args(argv)

    if args.interactive or (argv is None and len(sys.argv) == 1):
        run_dir = Path(_ask("Run directory", args.dir or ".")).expanduser().resolve()
        prefer_xml = _ask_yesno("Prefer vasprun.xml when present?", args.prefer_xml)
        want_gap = _ask_yesno("Estimate band gap?", not args.no_gap)
        fields = _interactive_fields()
        out_path_str = _ask("Write output to a file? (leave blank to print only)", "")
        out_path = Path(out_path_str).expanduser().resolve() if out_path_str else None

        summary = build_summary(
            run_dir=run_dir,
            prefer_xml=prefer_xml,
            outcar_size_mb_threshold=args.outcar_threshold_mb,
            want_gap=want_gap,
            gap_tol_ev=args.gap_tol,
            xml_occ_eps=args.xml_occ_eps,
        )

        text = format_summary(summary, fields)
        print("\n" + text)
        if out_path:
            out_path.write_text(text, encoding="utf-8")
            print(f"Wrote: {out_path}")
        return 0

    fields = [f.strip().lower() for f in args.fields.split(",") if f.strip()]
    if not fields:
        fields = ["all"]

    summary = build_summary(
        run_dir=Path(args.dir),
        prefer_xml=args.prefer_xml,
        outcar_size_mb_threshold=args.outcar_threshold_mb,
        want_gap=not args.no_gap,
        gap_tol_ev=args.gap_tol,
        xml_occ_eps=args.xml_occ_eps,
    )

    text = format_summary(summary, fields)
    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.write_text(text, encoding="utf-8")
    else:
        print(text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

