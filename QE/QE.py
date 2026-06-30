#!/usr/bin/env python3
"""
qe_input_workflow_wizard.py

Interactive Quantum ESPRESSO (QE) input builder + workflow generator.

Goal (similar spirit to the VASP INCAR wizard you built earlier):
- Read a base geometry file (e.g. espresso.geom.in with &CONTROL/&SYSTEM + ATOMIC_* cards)
- Interactively choose common DFT settings (bulk or slab, relax/vc-relax, SOC+magnetism,
  DFT-D2/D3/TS/MBD/XDM, external pressure for vc-relax, etc.)
- Generate a ready-to-run set of QE input files for:
    * pw.x: relax / vc-relax
    * pw.x: scf
    * pw.x: nscf for DOS
    * dos.x: total DOS
    * projwfc.x: PDOS
    * pw.x: bands (k-path)
    * bands.x: bands post-processing

Extras:
- "QE Doc Explorer": search QE official input-data pages and show default + allowed values
  (cached locally). Uses only Python stdlib.

No third-party Python dependencies required for online/local HTML docs.
Optional: pdfplumber (recommended) or PyPDF2 to parse offline PDF docs (e.g., All_input.pdf).
Optional: seekpath (if installed) to auto-generate a band k-path.

====================================================
AUTH / AI NOTES (optional, not required for wizard)
====================================================
This script does NOT embed a "ChatGPT account". That is not possible/safe.
If you want an AI helper later, add OpenAI API integration using an API key
(keep it in environment variables, never hardcode).

====================================================
Usage
====================================================
  python qe_input_workflow_wizard.py
  python qe_input_workflow_wizard.py --geom espresso.geom.in --out qe_run
  python qe_input_workflow_wizard.py --auto           # accept defaults everywhere
  python qe_input_workflow_wizard.py --offline        # don't download QE docs

Generated directory layout (default):
  qe_run/
    00_relax/pw.relax.in
    01_scf/pw.scf.in
    02_nscf_dos/pw.nscf_dos.in
    03_dos/dos.in
    04_projwfc/projwfc.in
    05_bands/pw.bands.in
    06_bands_post/bands.in
    run_all.sh
    README.txt
"""

from __future__ import annotations

QE_WIZARD_VERSION = "50.0"

import argparse
import json
import math
import os
import re
import sys
import time
import subprocess
import shutil
import textwrap
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple





def ensure_dir(path: Path) -> Path:
    """Create directory (parents ok) and return Path."""
    path.mkdir(parents=True, exist_ok=True)
    return path

def _write_text(path: Path, text: str) -> None:
    """Write UTF-8 text (ensure parent directory exists)."""
    try:
        ensure_dir(path.parent)
        if text and not text.endswith("\n"):
            text += "\n"
        path.write_text(text, encoding="utf-8")
    except Exception:
        # non-fatal
        pass


# -----------------------------
# Launcher configuration (offline docs paths, options DB path)
# -----------------------------

# This small JSON config is used ONLY for the interactive launcher mode (when you run: QE / python QE.py).
# It stores where your offline docs live (PDF / local INPUT_* files) and where qe_options_db.json is.
QE_LAUNCHER_CONFIG_PATH_DEFAULT = Path.home() / ".qe_wizard_config.json"

def _safe_read_json(path: Path) -> Dict[str, Any]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}

def _safe_write_json(path: Path, data: Dict[str, Any]) -> None:
    try:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass

def load_qe_launcher_config(path: Path = QE_LAUNCHER_CONFIG_PATH_DEFAULT) -> Dict[str, Any]:
    cfg = _safe_read_json(path)
    if not isinstance(cfg, dict):
        return {}
    return cfg

def save_qe_launcher_config(cfg: Dict[str, Any], path: Path = QE_LAUNCHER_CONFIG_PATH_DEFAULT) -> None:
    if not isinstance(cfg, dict):
        return
    _safe_write_json(path, cfg)

def _normalize_paths_list(val: Any) -> List[str]:
    out: List[str] = []
    if isinstance(val, (list, tuple)):
        for x in val:
            if x is None:
                continue
            s = str(x).strip()
            if not s:
                continue
            out.append(s)
    elif isinstance(val, str) and val.strip():
        out = [val.strip()]
    return out

def qe_configure_launcher_interactive(cfg: Optional[Dict[str, Any]] = None, *, auto: bool = False) -> Dict[str, Any]:
    """
    Interactive configuration wizard for offline docs + options DB paths.

    Stores:
      - doc_pdf_path: path to All_input.pdf (merged QE docs) [optional]
      - local_docs_dirs: list of directories containing INPUT_*.html or INPUT_*.txt [optional]
      - options_db_path: path to qe_options_db.json (exported options DB) [optional]
      - offline: bool (avoid downloading docs)
      - presets_file: optional presets file (.txt/.pdf) to import selectable presets
    """
    cfg = dict(cfg or {})

    print(hr("="))
    print("QE launcher configuration")
    print("This is used to find your offline documentation and qe_options_db.json.")
    print("You can always change this later from the launcher menu.")

    # Offline mode toggle
    offline_default = bool(cfg.get("offline", False))
    cfg["offline"] = ask_yes_no("Default to OFFLINE mode (no internet downloads)?", default=offline_default, auto=auto)

    # Merged PDF doc (All_input.pdf)
    prev_pdf = str(cfg.get("doc_pdf_path", "") or "").strip()
    pdf_path = ask("Path to merged QE docs PDF (e.g., All_input.pdf). Leave blank to skip", prev_pdf or "", auto=auto).strip()
    if pdf_path:
        cfg["doc_pdf_path"] = str(Path(pdf_path).expanduser().resolve())
    else:
        cfg.pop("doc_pdf_path", None)

    # Local docs directories
    prev_dirs = _normalize_paths_list(cfg.get("local_docs_dirs", []))
    prev_dirs_str = ", ".join(prev_dirs)
    dirs_str = ask(
        "Local docs directories (comma-separated) containing INPUT_*.html/INPUT_*.txt. Leave blank to skip",
        prev_dirs_str,
        auto=auto,
    ).strip()
    if dirs_str:
        dirs = [str(Path(p.strip()).expanduser().resolve()) for p in dirs_str.split(",") if p.strip()]
        cfg["local_docs_dirs"] = dirs
    else:
        cfg.pop("local_docs_dirs", None)

    # Options DB JSON
    prev_db = str(cfg.get("options_db_path", "") or "").strip()
    db_path = ask("Path to qe_options_db.json (offline options DB). Leave blank to use default", prev_db or "", auto=auto).strip()
    if db_path:
        cfg["options_db_path"] = str(Path(db_path).expanduser().resolve())
    else:
        cfg.pop("options_db_path", None)

    # Presets file (optional)
    prev_pf = str(cfg.get("presets_file", "") or "").strip()
    pf_path = ask("Optional presets file (.txt/.pdf). Leave blank to skip", prev_pf or "", auto=auto).strip()
    if pf_path:
        cfg["presets_file"] = str(Path(pf_path).expanduser().resolve())
    else:
        cfg.pop("presets_file", None)

    print(hr("-"))
    print("Saved settings:")
    print(f"  offline        = {cfg.get('offline', False)}")
    print(f"  doc_pdf_path   = {cfg.get('doc_pdf_path', '') or '(not set)'}")
    print(f"  local_docs_dirs= {', '.join(_normalize_paths_list(cfg.get('local_docs_dirs', []))) or '(not set)'}")
    print(f"  options_db_path= {cfg.get('options_db_path', '') or '(default search)'}")
    print(f"  presets_file   = {cfg.get('presets_file', '') or '(not set)'}")
    print(hr("="))

    return cfg

def _qe_build_runtime_from_cfg(cfg: Dict[str, Any]) -> Tuple['QEDocs', Dict[str, Any], List['QEPreset']]:
    """Create (docs, options_db, presets) objects from launcher config."""
    offline = bool(cfg.get("offline", False))
    doc_pdf = str(cfg.get("doc_pdf_path", "") or "").strip() or None
    if not doc_pdf:
        for c in [Path.cwd() / "All_input.pdf", Path(__file__).resolve().parent / "All_input.pdf"]:
            if c.exists():
                doc_pdf = str(c.resolve())
                break

    local_dirs = _normalize_paths_list(cfg.get("local_docs_dirs", [])) or None

    docs = QEDocs(offline=offline, refresh=False, local_docs_dirs=local_dirs, doc_pdf_path=doc_pdf)

    # Options DB path: config -> default -> cwd/script fallback
    db_path = str(cfg.get("options_db_path", "") or "").strip()
    options_db_path = Path(db_path).expanduser() if db_path else QE_OPTIONS_DB_PATH_DEFAULT

    if not options_db_path.exists():
        for cand in [Path.cwd() / "qe_options_db.json", Path(__file__).resolve().parent / "qe_options_db.json"]:
            if cand.exists():
                options_db_path = cand
                break

    options_db = load_qe_options_db(options_db_path.resolve())

    # Presets (optional)
    presets: List[QEPreset] = []
    pf = str(cfg.get("presets_file", "") or "").strip()
    if pf:
        try:
            presets = load_qe_presets_from_file(Path(pf).expanduser().resolve())
        except Exception as e:
            eprint(f"[presets] failed to load presets: {e}")
            presets = []

    return docs, options_db, presets


# -----------------------------
# QE docs config + cache
# -----------------------------

# QE documentation is mirrored across two domains.
# Some INPUT_* pages exist only on quantumespresso.org, others on quantum-espresso.org.
# We keep quantum-espresso.org as the index base, but the fetcher will fall back.
QE_BASE = "https://www.quantum-espresso.org"
QE_BASE_ALTS = [
    "https://quantumespresso.org",
    "https://www.quantumespresso.org",
    "https://quantum-espresso.org",
]
QE_DOC_INDEX = QE_BASE.rstrip("/") + "/documentation/input-data-description/"

# Where to cache downloaded docs + parsed variable database
CACHE_HTML_PATH_DEFAULT = Path.home() / ".qe_input_docs_cache.json"
CACHE_DB_PATH_DEFAULT = Path.home() / ".qe_input_vars_db.json"
QE_OPTIONS_DB_PATH_DEFAULT = Path.home() / ".qe_options_db.json"
CACHE_MAX_AGE_DAYS = 30

USER_AGENT = "qe_input_workflow_wizard/1.0 (interactive QE input wizard; contact: none)"

# bump this when changing the QE doc parser (forces re-parse of cached DB)
DOC_PARSER_VERSION = 2


# -----------------------------
# Terminal helpers
# -----------------------------


# Fallback option meanings (used if docs cannot be loaded).
# Source: QE INPUT_PW documentation for cell_dofree (vc-relax).
CELL_DOFREE_FALLBACK: Dict[str, str] = {
    'all': 'all axis and angles are moved',
    'ibrav': 'all axis and angles are moved, but the lattice remains consistent with the initial ibrav choice (use "ibrav+option" to combine)',
    'a': 'the x component of axis 1 (v1_x) is fixed',
    'b': 'the y component of axis 2 (v2_y) is fixed',
    'c': 'the z component of axis 3 (v3_z) is fixed',
    'fixa': 'axis 1 (v1_x,v1_y,v1_z) is fixed',
    'fixb': 'axis 2 (v2_x,v2_y,v2_z) is fixed',
    'fixc': 'axis 3 (v3_x,v3_y,v3_z) is fixed',
    'x': 'only the x component of axis 1 (v1_x) is moved',
    'y': 'only the y component of axis 2 (v2_y) is moved',
    'z': 'only the z component of axis 3 (v3_z) is moved',
    'xy': 'only v1_x and v2_y are moved',
    'xz': 'only v1_x and v3_z are moved',
    'yz': 'only v2_y and v3_z are moved',
    'xyz': 'only v1_x, v2_y, v3_z are moved',
    'shape': 'all axis and angles, keeping the volume fixed',
    'volume': 'the volume changes, keeping all angles fixed (i.e. only celldm(1) changes)',
    '2Dxy': 'only x and y components are allowed to change',
    '2Dshape': 'as above, keeping the area in xy plane fixed',
    'epitaxial_ab': 'fix axis 1 and 2 while allowing axis 3 to move',
    'epitaxial_ac': 'fix axis 1 and 3 while allowing axis 2 to move',
    'epitaxial_bc': 'fix axis 2 and 3 while allowing axis 1 to move',
}

def hr(char: str = "-", n: int = 80) -> str:
    return char * n


def indent(text: str, prefix: str = "  ") -> str:
    return "\n".join(prefix + ln for ln in text.splitlines())


def eprint(*args: Any, **kwargs: Any) -> None:
    print(*args, file=sys.stderr, **kwargs)


def ask(prompt: str, default: Optional[str] = None, auto: bool = False) -> str:
    if auto:
        return default if default is not None else ""
    if default is not None:
        s = input(f"{prompt} [{default}]: ").strip()
        return s if s != "" else default
    return input(f"{prompt}: ").strip()


def ask_yes_no(prompt: str, default: bool = True, auto: bool = False) -> bool:
    if auto:
        return default
    d = "Y/n" if default else "y/N"
    while True:
        s = input(f"{prompt} ({d}): ").strip().lower()
        if s == "":
            return default
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        print("Please answer y or n.")


def ask_int(prompt: str, default: Optional[int] = None, minv: Optional[int] = None, maxv: Optional[int] = None, auto: bool = False) -> int:
    while True:
        s = ask(prompt, str(default) if default is not None else None, auto=auto)
        try:
            v = int(s)
        except ValueError:
            print("Please enter an integer.")
            if auto:
                return int(default or 0)
            continue
        if minv is not None and v < minv:
            print(f"Value must be >= {minv}.")
            if auto:
                return minv
            continue
        if maxv is not None and v > maxv:
            print(f"Value must be <= {maxv}.")
            if auto:
                return maxv
            continue
        return v


def ask_float(prompt: str, default: Optional[float] = None, minv: Optional[float] = None, maxv: Optional[float] = None, auto: bool = False) -> float:
    while True:
        s = ask(prompt, str(default) if default is not None else None, auto=auto)
        try:
            v = float(s)
        except ValueError:
            print("Please enter a number.")
            if auto:
                return float(default or 0.0)
            continue
        if minv is not None and v < minv:
            print(f"Value must be >= {minv}.")
            if auto:
                return minv
            continue
        if maxv is not None and v > maxv:
            print(f"Value must be <= {maxv}.")
            if auto:
                return maxv
            continue
        return v


def choose(prompt: str, options: Sequence[str], default_index: int = 0, auto: bool = False, descriptions: Optional[Sequence[str]] = None) -> str:
    """
    Present a numbered menu. Returns chosen option string.
    """
    if not options:
        raise ValueError("No options provided to choose().")
    if default_index < 0 or default_index >= len(options):
        default_index = 0
    if auto:
        return options[default_index]

    print(prompt)
    for i, opt in enumerate(options, 1):
        if descriptions and i - 1 < len(descriptions) and descriptions[i - 1]:
            print(f"  {i}) {opt} — {descriptions[i - 1]}")
        else:
            print(f"  {i}) {opt}")
    while True:
        s = input(f"Select 1-{len(options)} [{default_index + 1}]: ").strip()
        if s == "":
            return options[default_index]
        try:
            idx = int(s)
        except ValueError:
            print("Enter a number.")
            continue
        if 1 <= idx <= len(options):
            return options[idx - 1]
        print("Out of range.")


# -----------------------------
# QE value formatting helpers
# -----------------------------

def qe_bool(x: bool) -> str:
    return ".TRUE." if x else ".FALSE."


def qe_str(x: str) -> str:
    # Use double-quotes (QE accepts both)
    if x.startswith('"') and x.endswith('"'):
        return x
    if x.startswith("'") and x.endswith("'"):
        return x
    return f'"{x}"'


def qe_num(x: float | int) -> str:
    # Keep simple; QE accepts standard float/int representations
    if isinstance(x, bool):
        return qe_bool(bool(x))
    if isinstance(x, int):
        return str(x)
    # avoid scientific notation for simple numbers
    s = f"{x:.12g}"
    return s


# -----------------------------
# QE input parsing + rendering
# -----------------------------

@dataclass
class CardBlock:
    header: str                 # e.g. "ATOMIC_POSITIONS {crystal}"
    lines: List[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.header.split()[0].strip()


@dataclass
class QEGeometry:
    namelists: Dict[str, Dict[str, str]] = field(default_factory=dict)
    cards: List[CardBlock] = field(default_factory=list)

    def get_card(self, card_name: str) -> Optional[CardBlock]:
        for c in self.cards:
            if c.name.upper() == card_name.upper():
                return c
        return None

    def atomic_species(self) -> List[Tuple[str, float, str]]:
        c = self.get_card("ATOMIC_SPECIES")
        if not c:
            return []
        out = []
        for line in c.lines:
            if not line.strip() or line.strip().startswith(("!", "#")):
                continue
            parts = line.split()
            if len(parts) >= 3:
                sym = parts[0]
                try:
                    mass = float(parts[1])
                except ValueError:
                    mass = 0.0
                pseudo = parts[2]
                out.append((sym, mass, pseudo))
        return out

    def atomic_positions_lines(self) -> List[str]:
        c = self.get_card("ATOMIC_POSITIONS")
        return c.lines[:] if c else []

    def nat(self) -> int:
        # Prefer SYSTEM nat if present
        sysnl = self.namelists.get("SYSTEM", {})
        if "nat" in sysnl:
            try:
                return int(float(strip_quotes(sysnl["nat"])))
            except Exception:
                pass
        # else count positions
        return sum(1 for l in self.atomic_positions_lines() if l.strip() and not l.strip().startswith(("!", "#")))

    def ntyp(self) -> int:
        sysnl = self.namelists.get("SYSTEM", {})
        if "ntyp" in sysnl:
            try:
                return int(float(strip_quotes(sysnl["ntyp"])))
            except Exception:
                pass
        return len(self.atomic_species())


CARD_KEYWORDS = {
    "ATOMIC_SPECIES",
    "ATOMIC_POSITIONS",
    "K_POINTS",
    "CELL_PARAMETERS",
    "CONSTRAINTS",
    "OCCUPATIONS",
    "ATOMIC_VELOCITIES",
    "ATOMIC_FORCES",
    "ADDITIONAL_K_POINTS",
    "SOLVENTS",
    "HUBBARD",
    "CLIMBING_IMAGES",
    "BEGIN",
    "END",
    "BEGIN_PATH_INPUT",
    "END_PATH_INPUT",
    "BEGIN_ENGINE_INPUT",
    "END_ENGINE_INPUT",
    "BEGIN_POSITIONS",
    "END_POSITIONS",
    "FIRST_IMAGE",
    "INTERMEDIATE_IMAGE",
    "LAST_IMAGE",
    "TOTAL_CHARGE",
}


def strip_comments(line: str) -> str:
    # QE allows "!" as comment in namelists; in cards "!" or "#" in first position
    # We'll do a conservative strip for namelist parsing: remove everything after "!" if present.
    if "!" in line:
        return line.split("!", 1)[0]
    return line


def strip_quotes(s: str) -> str:
    s = s.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s


def parse_qe_input(path: Path) -> QEGeometry:
    text = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    geom = QEGeometry()
    i = 0

    # helper to look ahead for card headers
    def is_card_header(line: str) -> bool:
        if not line.strip():
            return False
        token = line.strip().split()[0].upper()
        return token in CARD_KEYWORDS

    while i < len(text):
        raw = text[i].rstrip("\n")
        line = raw.strip()
        if not line:
            i += 1
            continue

        # Namelist
        if line.startswith("&"):
            nl_name = line[1:].strip().upper()
            params: Dict[str, str] = geom.namelists.setdefault(nl_name, {})
            i += 1
            while i < len(text):
                raw2 = text[i].rstrip("\n")
                l2 = strip_comments(raw2).strip()
                if not l2:
                    i += 1
                    continue
                if l2.startswith("/"):
                    i += 1
                    break
                # Split possibly multiple assignments separated by commas.
                # e.g.: a=1.0, b=2.0
                chunk = l2
                # allow trailing commas
                parts = [p.strip() for p in chunk.split(",") if p.strip()]
                for p in parts:
                    if "=" not in p:
                        continue
                    k, v = p.split("=", 1)
                    params[k.strip()] = v.strip()
                i += 1
            continue

        # Card
        if is_card_header(line):
            header = raw.strip()
            card = CardBlock(header=header, lines=[])
            i += 1
            while i < len(text):
                nxt = text[i].rstrip("\n")
                if nxt.strip().startswith("&"):
                    break
                if is_card_header(nxt):
                    break
                # stop at an END supercard line? Actually END itself is a card header handled above.
                if nxt.strip() == "":
                    # keep blank lines? (usually separate blocks) - skip
                    i += 1
                    continue
                card.lines.append(nxt.strip())
                i += 1
            geom.cards.append(card)
            continue

        # Unknown line => skip
        i += 1

    return geom


# -----------------------------
# Structure input helpers (QE input OR CIF)
# -----------------------------

def parse_structure_file(path: Path) -> QEGeometry:
    """Parse either a QE input geometry (.in/.inp/...) OR a CIF (.cif) into a QEGeometry."""
    ext = path.suffix.lower()
    if ext == ".cif":
        return parse_cif_as_qe_geometry(path)
    return parse_qe_input(path)


def _wrap01(x: float) -> float:
    # wrap into [0, 1)
    y = x % 1.0
    # guard against 1.0 due to floating error
    if abs(y - 1.0) < 1e-12:
        y = 0.0
    return y


def parse_cif_as_qe_geometry(path: Path) -> QEGeometry:
    """Convert a CIF structure to a minimal QEGeometry.

    We generate:
      - &SYSTEM ibrav=0 (cell read from CELL_PARAMETERS)
      - ATOMIC_SPECIES (masses from gemmi; pseudo names are placeholders)
      - ATOMIC_POSITIONS {crystal} (fractional)
      - CELL_PARAMETERS {angstrom}

    Notes:
      - This is intended as a *starting point* for the wizard.
      - You will still be asked to select pseudopotentials from pseudo_dir.
      - If your CIF contains partial occupancies or disorder, you should fix it
        before running DFT.
    """
    try:
        import gemmi  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "CIF input requested but Python package 'gemmi' is missing.\n"
            "Install it with:  pip install gemmi"
        ) from e

    # Read CIF as SmallStructure (crystal) when possible
    try:
        ss = gemmi.read_small_structure(str(path))
    except Exception:
        # Fallback: parse CIF block explicitly
        doc = gemmi.cif.read_file(str(path))
        block = doc.sole_block()
        ss = gemmi.make_small_structure_from_block(block)

    # Expand symmetry to get all sites in the unit cell
    try:
        sites = list(ss.get_all_unit_cell_sites())
    except Exception:
        sites = list(ss.sites)

    # Lattice vectors (angstrom): columns of orthogonalization matrix
    cell = ss.cell
    m = cell.orth.mat
    v1 = m.column_copy(0)
    v2 = m.column_copy(1)
    v3 = m.column_copy(2)

    cell_card = CardBlock(
        header="CELL_PARAMETERS {angstrom}",
        lines=[
            f"{v1.x:.10f} {v1.y:.10f} {v1.z:.10f}",
            f"{v2.x:.10f} {v2.y:.10f} {v2.z:.10f}",
            f"{v3.x:.10f} {v3.y:.10f} {v3.z:.10f}",
        ],
    )

    # ATOMIC_POSITIONS {crystal}
    pos_lines: List[str] = []
    elems: List[str] = []
    for s in sites:
        elem_raw = str(s.element)
        elem = elem_raw.strip()
        if not elem:
            continue
        # Normalize capitalization: Bi, Te, O, ...
        elem = elem[0].upper() + (elem[1:].lower() if len(elem) > 1 else "")
        f = s.fract
        x, y, z = _wrap01(float(f.x)), _wrap01(float(f.y)), _wrap01(float(f.z))
        pos_lines.append(f"{elem:<3s}  {x:.10f}  {y:.10f}  {z:.10f}")
        elems.append(elem)

    if not pos_lines:
        raise RuntimeError(f"No atomic sites found in CIF: {path}")

    pos_card = CardBlock(header="ATOMIC_POSITIONS {crystal}", lines=pos_lines)

    # ATOMIC_SPECIES with mass + placeholder pseudo
    uniq = sorted(set(elems), key=lambda e: int(getattr(gemmi.Element(e), 'atomic_number', 999)))
    spec_lines: List[str] = []
    for e in uniq:
        try:
            mass = float(gemmi.Element(e).weight)
        except Exception:
            mass = 0.0
        spec_lines.append(f"{e:<3s}  {mass:10.5f}  {e}.UPF")

    spec_card = CardBlock(header="ATOMIC_SPECIES", lines=spec_lines)

    geom = QEGeometry(
        namelists={
            "CONTROL": {},
            "SYSTEM": {"ibrav": "0", "nat": str(len(pos_lines)), "ntyp": str(len(uniq))},
            "ELECTRONS": {},
            "IONS": {},
            "CELL": {},
        },
        cards=[spec_card, pos_card, cell_card],
    )
    return geom


def render_namelist(name: str, params: Dict[str, str], comment_map: Optional[Dict[str, str]] = None) -> str:
    lines = [f"&{name}"]
    # Stable ordering: keep insertion order if possible, else sort keys
    for k in params.keys():
        if comment_map and k in comment_map and comment_map[k].strip():
            # comment line above the parameter
            for c_line in wrap_comment(comment_map[k].strip(), width=78):
                lines.append(f"! {c_line}")
        lines.append(f"  {k:24s} = {params[k]}")
    lines.append("/")
    return "\n".join(lines) + "\n"


def wrap_comment(s: str, width: int = 78) -> List[str]:
    # simple word wrap
    words = s.split()
    out: List[str] = []
    cur: List[str] = []
    n = 0
    for w in words:
        if n + len(w) + (1 if cur else 0) > width:
            out.append(" ".join(cur))
            cur = [w]
            n = len(w)
        else:
            if cur:
                n += 1 + len(w)
            else:
                n += len(w)
            cur.append(w)
    if cur:
        out.append(" ".join(cur))
    return out


def render_cards(cards: List[CardBlock]) -> str:
    out_lines: List[str] = []
    for c in cards:
        out_lines.append(c.header)
        out_lines.extend(c.lines)
        out_lines.append("")  # blank line after card
    return "\n".join(out_lines).rstrip() + "\n"


def write_qe_input(
    path: Path,
    namelists_in_order: List[Tuple[str, Dict[str, str]]],
    cards: List[CardBlock],
    annotate: bool = False,
    comments: Optional[Dict[Tuple[str, str], str]] = None,
) -> None:
    """
    comments: optional mapping (namelist, key) -> comment
    """
    if not annotate:
        comments = None

    buf: List[str] = []
    for nl_name, nl_params in namelists_in_order:
        if not nl_params:
            continue
        c_map = None
        if comments:
            c_map = {k: v for (n, k), v in comments.items() if n.upper() == nl_name.upper()}
        buf.append(render_namelist(nl_name, nl_params, comment_map=c_map))
    buf.append(render_cards(cards))
    path.write_text("\n".join(buf).rstrip() + "\n", encoding="utf-8")


# -----------------------------
# QE docs scraping (stdlib)
# -----------------------------

class _HTMLTextExtractor(HTMLParser):
    """
    Minimal HTML -> text extractor with line breaks.
    """
    def __init__(self) -> None:
        super().__init__()
        self._chunks: List[str] = []
        self._last_was_nl = False

    def handle_data(self, data: str) -> None:
        if not data:
            return
        self._chunks.append(data)
        self._last_was_nl = False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag in ("br",):
            self._chunks.append("\n")
            self._last_was_nl = True
        if tag in ("p", "div", "tr", "li", "h1", "h2", "h3", "h4", "pre"):
            if not self._last_was_nl:
                self._chunks.append("\n")
                self._last_was_nl = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("p", "div", "tr", "li", "h1", "h2", "h3", "h4", "pre"):
            if not self._last_was_nl:
                self._chunks.append("\n")
                self._last_was_nl = True

    def get_text(self) -> str:
        text = "".join(self._chunks)
        # normalize newlines
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # collapse repeated blank lines a bit
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text


@dataclass
class DocVar:
    program: str
    namelist: str
    name: str
    vtype: str
    default: str = ""
    description: str = ""
    options: Dict[str, str] = field(default_factory=dict)



# -----------------------------
# QE docs parsing from a merged PDF (offline)
# -----------------------------

# If your QE docs are saved into one PDF (e.g., All_input.pdf), we can parse it
# to build an offline options DB (variable default + value->meaning maps).
# This avoids broken/changed URLs and works on clusters without internet.
DOCFILE_ID_TO_PROGRAM: Dict[str, str] = {
    'PW': 'pw.x',
    'CP': 'cp.x',
    'BANDS': 'bands.x',
    'BAND': 'bands.x',
    'DOS': 'dos.x',
    'PROJWFC': 'projwfc.x',
    'PP': 'pp.x',
    'PH': 'ph.x',
    'NEB': 'neb.x',
    'GIPAW': 'gipaw.x',
    'XSPECTRA': 'xspectra.x',
}


def _extract_text_from_pdf(pdf_path: Path) -> str:
    """Best-effort PDF text extraction.

    Tries pdfplumber first (better layout control), otherwise falls back to PyPDF2.
    """
    # pdfplumber is optional but recommended
    try:
        import pdfplumber  # type: ignore

        def _page_to_text(page: Any) -> str:
            """Reconstruct lines from word positions to improve reading order."""
            try:
                words = page.extract_words()  # list[dict] with x0/top/text
                if not words:
                    return page.extract_text() or ''
                # Sort words top-to-bottom, then left-to-right
                words = sorted(words, key=lambda w: (float(w.get('top', 0.0)), float(w.get('x0', 0.0))))
                y_tol = 2.0  # tolerance in PDF points for grouping words into a line
                out_lines: List[str] = []
                cur_words: List[Dict[str, Any]] = []
                cur_top: Optional[float] = None
                for w in words:
                    top = float(w.get('top', 0.0))
                    if cur_top is None:
                        cur_top = top
                        cur_words = [w]
                        continue
                    if abs(top - cur_top) <= y_tol:
                        cur_words.append(w)
                    else:
                        cur_sorted = sorted(cur_words, key=lambda ww: float(ww.get('x0', 0.0)))
                        line = ' '.join([str(ww.get('text', '')).strip() for ww in cur_sorted]).strip()
                        if line:
                            out_lines.append(line)
                        cur_top = top
                        cur_words = [w]
                if cur_words:
                    cur_sorted = sorted(cur_words, key=lambda ww: float(ww.get('x0', 0.0)))
                    line = ' '.join([str(ww.get('text', '')).strip() for ww in cur_sorted]).strip()
                    if line:
                        out_lines.append(line)
                return '\n'.join(out_lines)
            except Exception:
                return page.extract_text() or ''

        out: List[str] = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for p in pdf.pages:
                out.append(_page_to_text(p))
        return '\n'.join(out)
    except ModuleNotFoundError:
        pass
    except Exception:
        # fallback to PyPDF2 below
        pass

    try:
        from PyPDF2 import PdfReader  # type: ignore
        reader = PdfReader(str(pdf_path))
        out: List[str] = []
        for p in reader.pages:
            out.append(p.extract_text() or '')
        return '\n'.join(out)
    except Exception as e:
        raise RuntimeError(f'Failed to extract text from PDF {pdf_path}: {e}')

def parse_qe_pdf_docvars(pdf_path: Path) -> Dict[str, List[DocVar]]:
    """Parse a merged QE docs PDF into {program -> [DocVar,...]}"""
    text = _extract_text_from_pdf(pdf_path)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    raw_lines = text.splitlines()

    cur_prog = 'unknown'
    cur_namelist = ''

    cur_name: Optional[str] = None
    cur_type: str = ''
    default_lines: List[str] = []
    desc_lines: List[str] = []
    var_prog: str = cur_prog
    var_namelist: str = cur_namelist
    in_default = False
    in_desc = False

    out: Dict[str, List[DocVar]] = {}

    def finalize() -> None:
        nonlocal cur_name, cur_type, default_lines, desc_lines, var_prog, var_namelist, in_default, in_desc
        if not cur_name:
            return
        default = ' '.join([x.strip() for x in default_lines if x.strip()]).strip()
        desc = '\n'.join([x.rstrip() for x in desc_lines]).strip()
        try:
            opts = extract_value_meaning_map(cur_name, desc_lines)
        except Exception:
            opts = {}
        dv = DocVar(
            program=var_prog or 'unknown',
            namelist=var_namelist or '',
            name=cur_name,
            vtype=cur_type,
            default=default,
            description=desc,
            options=opts,
        )
        if dv.program and dv.program != 'unknown':
            out.setdefault(dv.program, []).append(dv)
        cur_name = None
        cur_type = ''
        default_lines = []
        desc_lines = []
        var_prog = cur_prog
        var_namelist = cur_namelist
        in_default = False
        in_desc = False

    for raw in raw_lines:
        s = (raw or '').strip()
        if not s:
            continue

        # Infer program from doc filename headers like INPUT_PW.txt
        mdoc = re.search(r"\bINPUT_([A-Za-z0-9_]+)\.(?:txt|html|htm)\b", s, flags=re.I)
        if mdoc:
            docid = mdoc.group(1).upper()
            if docid in DOCFILE_ID_TO_PROGRAM:
                cur_prog = DOCFILE_ID_TO_PROGRAM[docid]

        mprog = re.match(r"^Program:\s*([A-Za-z0-9_]+\.x)\b", s)
        if mprog:
            finalize()
            cur_prog = mprog.group(1).strip()
            continue

        mnl = re.match(r"^NAMELIST:\s*&?([A-Za-z0-9_]+)\b", s, flags=re.I)
        if mnl:
            finalize()
            cur_namelist = mnl.group(1).strip().upper()
            continue

        mvar = re.match(r"^Variable:\s*(.+?)\s*$", s, flags=re.I)
        if mvar:
            finalize()
            cur_name = mvar.group(1).strip().rstrip(':')
            var_prog = cur_prog
            var_namelist = cur_namelist
            cur_type = ''
            default_lines = []
            desc_lines = []
            in_default = False
            in_desc = False
            continue

        if not cur_name:
            continue

        low = s.lower()
        if low.startswith('type:'):
            cur_type = s.split(':', 1)[1].strip()
            continue
        if low.startswith('default:'):
            default_lines = [s.split(':', 1)[1].strip()]
            in_default = True
            in_desc = False
            continue
        if low.startswith('description:'):
            tail = s.split(':', 1)[1].strip()
            if tail:
                desc_lines.append(tail)
            in_desc = True
            in_default = False
            continue

        # Skip separator lines
        if re.match(r'^[=+\-]{3,}\s*$', s):
            continue

        if in_default and not in_desc:
            default_lines.append(s)
        else:
            desc_lines.append(s)
            in_desc = True

    finalize()
    return out

class QEDocs:
    def __init__(self, offline: bool = False, refresh: bool = False,
                 cache_html_path: Path = CACHE_HTML_PATH_DEFAULT,
                 cache_db_path: Path = CACHE_DB_PATH_DEFAULT,
                 local_docs_dirs: Optional[Sequence[str]] = None,
                 doc_pdf_path: Optional[str] = None) -> None:
        self.offline = offline
        self.refresh = refresh
        self.cache_html_path = cache_html_path
        self.cache_db_path = cache_db_path
        # Optional: point to a local QE documentation directory (offline-friendly).
        # You can pass multiple directories; the wizard will scan for INPUT_*.html files.
        self.local_docs_dirs: List[Path] = [
            Path(p).expanduser().resolve()
            for p in (local_docs_dirs or [])
            if str(p).strip()
        ]


        # Optional: parse QE docs from a single merged PDF (offline-friendly).
        # Example: All_input.pdf containing INPUT_PW/INPUT_CP/INPUT_BANDS etc.
        self.doc_pdf_path: Optional[Path] = None
        if doc_pdf_path and str(doc_pdf_path).strip():
            try:
                self.doc_pdf_path = Path(doc_pdf_path).expanduser().resolve()
            except Exception:
                self.doc_pdf_path = None

        self._html_cache: Dict[str, Dict[str, Any]] = {}  # url -> {ts:int, html:str}
        self._db: Dict[str, Dict[str, Any]] = {}          # program -> {vars:[...], idx:{name:[...]}}
        self._index: Dict[str, str] = {}                  # program -> doc url

        # Map original doc URLs to a working mirror URL (used to avoid 404 issues across QE mirrors)
        self._resolved_url: Dict[str, str] = {}

        self._load_caches()

    def _load_caches(self) -> None:
        if self.cache_html_path.exists():
            try:
                self._html_cache = json.loads(self.cache_html_path.read_text(encoding="utf-8"))
            except Exception:
                self._html_cache = {}
        if self.cache_db_path.exists():
            try:
                self._db = json.loads(self.cache_db_path.read_text(encoding="utf-8"))
            except Exception:
                self._db = {}

    def _save_caches(self) -> None:
        try:
            self.cache_html_path.write_text(json.dumps(self._html_cache, indent=2), encoding="utf-8")
        except Exception:
            pass
        try:
            self.cache_db_path.write_text(json.dumps(self._db, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _cache_is_fresh(self, ts: int) -> bool:
        age_days = (time.time() - ts) / 86400.0
        return age_days <= CACHE_MAX_AGE_DAYS

    def fetch(self, url: str) -> str:
        """Fetch a QE documentation page.

        Supports:
          * https://... (download + cache)
          * file:///... or plain local paths (read from disk)

        Local docs are useful on clusters without internet access.
        """
        url = str(url)

        # --- Local file support ---
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme in ("", "file"):
            path = Path(parsed.path if parsed.scheme == "file" else url).expanduser()
            if path.exists():
                try:
                    return path.read_text(encoding="utf-8", errors="ignore")
                except Exception as e:
                    raise RuntimeError(f"Failed to read local doc file: {path}: {e}") from e

        # --- Cached copy (online URLs only) ---
        if not self.refresh and url in self._html_cache:
            entry = self._html_cache[url]
            try:
                ts = int(entry.get("ts", 0))
                html = str(entry.get("html", ""))
                if html and self._cache_is_fresh(ts):
                    return html
            except Exception:
                pass

        if self.offline:
            raise RuntimeError(f"Offline mode: no cached copy for {url}")

        orig_url = url

        def _download(u: str) -> str:
            req = urllib.request.Request(u, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read().decode("utf-8", errors="ignore")

        def _candidate_urls(u: str) -> List[str]:
            """Generate alternative mirror URLs for QE docs.

            QE input docs are mirrored across two domains (and sometimes with/without .html).
            This function tries to keep the wizard robust to 404s that happen on one mirror.
            """
            out: List[str] = [u]

            parsed = urllib.parse.urlparse(u)
            host = (parsed.netloc or "").lower()

            def _swap_netloc(new_netloc: str) -> str:
                return urllib.parse.urlunparse((parsed.scheme or "https", new_netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))

            # Domain swaps: quantum-espresso.org <-> quantumespresso.org
            if "quantum-espresso.org" in host:
                out.append(_swap_netloc("quantumespresso.org"))
                out.append(_swap_netloc("www.quantumespresso.org"))
                out.append(_swap_netloc("quantum-espresso.org"))
            elif "quantumespresso.org" in host:
                out.append(_swap_netloc("www.quantum-espresso.org"))
                out.append(_swap_netloc("quantum-espresso.org"))
                out.append(_swap_netloc("www.quantumespresso.org"))

            # Try with/without .html extension
            if parsed.path.endswith(".html"):
                out.append(u[:-5])  # drop ".html"
            else:
                out.append(u + ".html")

            # Add global alternates as a last resort (preserve path/query)
            for base in QE_BASE_ALTS:
                try:
                    b = urllib.parse.urlparse(base)
                    if b.netloc and b.netloc.lower() != host:
                        out.append(_swap_netloc(b.netloc))
                except Exception:
                    continue

            # Deduplicate preserving order
            seen: set[str] = set()
            out2: List[str] = []
            for x in out:
                if x and x not in seen:
                    seen.add(x)
                    out2.append(x)
            return out2

        # If we've resolved this URL before in this session, try the resolved one first
        resolved = self._resolved_url.get(orig_url)

        last_err: Optional[Exception] = None
        for u in ([resolved] if resolved else []) + _candidate_urls(orig_url):
            if not u:
                continue
            try:
                html = _download(u)
                ts = int(time.time())
                # Cache under both the working URL and the original URL
                self._html_cache[u] = {"ts": ts, "html": html}
                self._html_cache[orig_url] = {"ts": ts, "html": html}
                if u != orig_url:
                    self._resolved_url[orig_url] = u
                self._save_caches()
                return html
            except urllib.error.HTTPError as e:
                last_err = e
                # For missing pages, try mirrors; for other HTTP errors, fail fast
                if e.code not in (404, 410):
                    break
                continue
            except urllib.error.URLError as e:
                last_err = e
                continue
            except Exception as e:
                last_err = e
                continue

        if isinstance(last_err, urllib.error.HTTPError):
            raise RuntimeError(f"Failed to download {orig_url}: HTTP {last_err.code} {last_err.reason}") from last_err
        raise RuntimeError(f"Failed to download {orig_url}: {last_err}") from last_err

    def build_index(self) -> Dict[str, str]:
        """Return a mapping {program -> doc_url_or_local_path}.

        Strategy (merged sources):
          0) If a merged docs PDF was provided, parse it (offline-friendly).
          1) If local docs dirs were provided, scan them for INPUT_* files.
          2) If not offline, try the online QE doc index (https://www.quantum-espresso.org/Doc/).
          3) Fallback to a minimal hard-coded set if needed.

        Note: We do NOT hard-fail if some programs are missing docs.
        """
        # If we already built an index in this run and not refreshing, reuse it.
        # Exception: if a doc PDF was supplied and isn't represented, rebuild.
        if self._index and not self.refresh:
            if self.doc_pdf_path and self.doc_pdf_path.exists():
                if any(str(self.doc_pdf_path) == str(v) for v in self._index.values()):
                    return self._index
            else:
                return self._index

        # Start with any cached DB entries (helps offline use even without index).
        program_map: Dict[str, str] = {}
        for p, pdata in dict(self._db).items():
            try:
                url = str(pdata.get('url', '')).strip()
            except Exception:
                url = ''
            if url:
                program_map.setdefault(p, url)

        # --- 0) PDF docs (offline-friendly) ---
        if self.doc_pdf_path and self.doc_pdf_path.exists():
            try:
                pdf_vars = parse_qe_pdf_docvars(self.doc_pdf_path)
                for prog, vars_ in pdf_vars.items():
                    if not vars_:
                        continue
                    serial = [dataclass_to_dict(v) for v in vars_]
                    name_index: Dict[str, List[int]] = {}
                    for i, v in enumerate(vars_):
                        key = v.name.lower()
                        name_index.setdefault(key, []).append(i)
                    self._db[prog] = {
                        'vars': serial,
                        'name_index': name_index,
                        'url': str(self.doc_pdf_path),
                        'parser_version': DOC_PARSER_VERSION,
                    }
                    program_map.setdefault(prog, str(self.doc_pdf_path))
                self._save_caches()
            except Exception as e:
                eprint(f"WARNING: failed to parse QE doc PDF '{self.doc_pdf_path}': {e}")

        # --- 1) Local docs scan (offline-friendly) ---
        if self.local_docs_dirs:
            for d in self.local_docs_dirs:
                if not d.exists():
                    continue
                for path in d.rglob('INPUT_*'):
                    if path.is_dir():
                        continue
                    if path.suffix.lower() not in ('', '.html', '.htm', '.txt'):
                        continue
                    try:
                        head = path.read_text(encoding='utf-8', errors='ignore')[:30000]
                    except Exception:
                        continue
                    mprog = re.search(r"Program:\s*([A-Za-z0-9_]+\.x)\b", head)
                    if mprog:
                        prog = mprog.group(1).strip()
                        program_map.setdefault(prog, str(path.resolve()))

        # If offline mode, do not attempt network calls.
        if self.offline:
            self._index = program_map
            return self._index

        # --- 2) Online index parse ---
        try:
            html = self.fetch(QE_BASE + '/Doc/')
            links = parse_anchor_links(html, base=QE_BASE + '/Doc/')
            for text, url in links:
                t = (text or '').strip()
                if re.fullmatch(r"[A-Za-z0-9_]+\.x", t):
                    program_map.setdefault(t, url)
        except Exception as e:
            eprint(f"WARNING: could not parse online QE docs index: {e}")

        # --- 3) Fallback minimal set ---
        if not program_map:
            program_map = {
                'pw.x': QE_BASE + '/Doc/INPUT_PW.html',
                'dos.x': QE_BASE + '/Doc/INPUT_DOS.html',
                'projwfc.x': QE_BASE + '/Doc/INPUT_PROJWFC.html',
                'bands.x': QE_BASE + '/Doc/INPUT_BANDS.html',
                'pp.x': QE_BASE + '/Doc/INPUT_PP.html',
                'ph.x': QE_BASE + '/Doc/INPUT_PH.html',
                'neb.x': QE_BASE + '/Doc/INPUT_NEB.html',
            }

        self._index = program_map
        return self._index

    def ensure_program_db(self, program: str) -> None:
        program = program.strip()
        if program in self._db and not self.refresh:
            try:
                if int(self._db.get(program, {}).get("parser_version", 0)) == DOC_PARSER_VERSION:
                    return
            except Exception:
                pass
        idx = self.build_index()
        url = idx.get(program)
        if not url:
            raise RuntimeError(f"Unknown program '{program}'.")
        html = self.fetch(url)
        # If the docs were fetched from a mirror URL, remember the working URL
        url = self._resolved_url.get(url, url)
        vars_ = parse_qe_doc_vars(program, html)
        # store compactly as json-serializable
        serial = [dataclass_to_dict(v) for v in vars_]
        # build name index (case-insensitive contains search)
        name_index: Dict[str, List[int]] = {}
        for i, v in enumerate(vars_):
            key = v.name.lower()
            name_index.setdefault(key, []).append(i)
        self._db[program] = {"vars": serial, "name_index": name_index, "url": url, "parser_version": DOC_PARSER_VERSION}
        self._save_caches()

    def list_vars(self, program: str) -> List[str]:
        self.ensure_program_db(program)
        return sorted({v["name"] for v in self._db[program]["vars"]})


    def list_docvars(self, program: str) -> List[DocVar]:
        """Return all documented variables for a program as DocVar objects."""
        self.ensure_program_db(program)
        return [dict_to_docvar(v) for v in self._db[program]["vars"]]

    def find_vars(self, keyword: str, programs: Optional[List[str]] = None) -> List[DocVar]:
        """Search variables by keyword.

        Searches in:
          - variable name
          - description text
          - option values / option meanings (if parsed)

        Tip: pass programs=["pw.x"] to restrict.
        """
        keyword = keyword.strip().lower()
        if not keyword:
            return []

        if programs is None:
            # Common programs (fast). Only keep those that exist in the index.
            common = ["pw.x", "dos.x", "projwfc.x", "bands.x", "pp.x", "ph.x", "neb.x"]
            idx = self.build_index()
            programs = [p for p in common if p in idx] or sorted(idx.keys())

        out: List[DocVar] = []
        for p in programs:
            try:
                self.ensure_program_db(p)
            except Exception:
                continue
            for vdict in self._db[p]["vars"]:
                name = str(vdict.get("name", ""))
                desc = str(vdict.get("description", ""))
                opts = vdict.get("options", {}) or {}

                hit = False
                if keyword in name.lower():
                    hit = True
                elif keyword in desc.lower():
                    hit = True
                else:
                    for ok, ov in dict(opts).items():
                        if keyword in str(ok).lower() or keyword in str(ov).lower():
                            hit = True
                            break

                if hit:
                    out.append(dict_to_docvar(vdict))

        return out

    def get_var(self, program: str, var_name: str) -> Optional[DocVar]:
        self.ensure_program_db(program)
        target = var_name.strip().lower()
        for vdict in self._db[program]["vars"]:
            if str(vdict.get("name", "")).strip().lower() == target:
                return dict_to_docvar(vdict)
        # try loose: match base name before "("
        base = target.split("(", 1)[0]
        for vdict in self._db[program]["vars"]:
            nm = str(vdict.get("name", "")).strip().lower()
            if nm.split("(", 1)[0] == base:
                return dict_to_docvar(vdict)
        return None

    def get_options(self, program: str, var_name: str) -> Dict[str, str]:
        v = self.get_var(program, var_name)
        return v.options if v else {}

    def get_description(self, program: str, var_name: str) -> str:
        v = self.get_var(program, var_name)
        if not v:
            return ""
        # short description: first ~2 sentences / 300 chars
        desc = v.description.strip()
        if len(desc) > 500:
            desc = desc[:500].rsplit(" ", 1)[0] + "..."
        return desc


def dataclass_to_dict(v: DocVar) -> Dict[str, Any]:
    return {
        "program": v.program,
        "namelist": v.namelist,
        "name": v.name,
        "vtype": v.vtype,
        "default": v.default,
        "description": v.description,
        "options": v.options,
    }


def dict_to_docvar(d: Dict[str, Any]) -> DocVar:
    return DocVar(
        program=str(d.get("program", "")),
        namelist=str(d.get("namelist", "")),
        name=str(d.get("name", "")),
        vtype=str(d.get("vtype", "")),
        default=str(d.get("default", "")),
        description=str(d.get("description", "")),
        options=dict(d.get("options", {}) or {}),
    )



def parse_qe_doc_vars(program: str, html: str) -> List[DocVar]:
    """Parse a QE INPUT_*.html doc page into a list of DocVar.

    The QE input pages typically present each variable in a small table.
    When HTML is converted to text, the variable name and its TYPE often end up
    on *separate lines* (e.g. "calculation" then "CHARACTER").

    This parser handles both header layouts:
        name TYPE
    and:
        name
        TYPE
    """
    parser = _HTMLTextExtractor()
    parser.feed(html)
    text = parser.get_text()

    lines = [ln.rstrip() for ln in text.splitlines()]
    current_namelist = ""
    vars_out: List[DocVar] = []

    TYPES = {"CHARACTER", "LOGICAL", "INTEGER", "REAL"}
    one_line_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_(),]*)\s+(CHARACTER|LOGICAL|INTEGER|REAL)\b", re.IGNORECASE)
    name_only_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_(),]*$")

    def peek_nonempty(start: int) -> Optional[Tuple[int, str]]:
        j = start
        while j < len(lines):
            s = lines[j].strip()
            if s:
                return j, s
            j += 1
        return None

    def is_header_at(i: int) -> Optional[Tuple[str, str, int]]:
        s = lines[i].strip()
        if not s:
            return None
        if re.search(r"Namelist:\s*&", s):
            return None
        if s.startswith("[Back to Top]"):
            return None

        # One-line header: name + type
        m = one_line_re.match(s)
        if m:
            return m.group(1).strip(), m.group(2).upper(), i

        # Two-line header: name, then type on next non-empty line
        if not name_only_re.match(s):
            return None
        nxt = peek_nonempty(i + 1)
        if not nxt:
            return None
        j, t = nxt
        t_u = t.strip().upper()
        if t_u in TYPES:
            return s, t_u, j
        return None

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue

        mnl = re.search(r"Namelist:\s*&([A-Za-z0-9_]+)", s)
        if mnl:
            current_namelist = mnl.group(1).upper()
            i += 1
            continue

        hdr = is_header_at(i)
        if hdr:
            name, vtype, type_line = hdr
            i = type_line + 1

            default = ""
            desc_lines: List[str] = []

            while i < len(lines):
                s2 = lines[i].strip()
                if not s2:
                    i += 1
                    continue

                # stop conditions
                if re.search(r"Namelist:\s*&", s2):
                    break
                if is_header_at(i):
                    break
                if s2.startswith("[Back to Top]") or s2.lower().startswith("back to top"):
                    i += 1
                    break

                # Default can appear as:
                #   Default:
                #     'scf'
                # or:
                #   Default: 'scf'
                if s2.lower().startswith("default"):
                    parts = s2.split(":", 1)
                    rhs = parts[1].strip() if len(parts) == 2 else ""
                    if rhs:
                        default = rhs
                        i += 1
                        continue
                    nxt = peek_nonempty(i + 1)
                    if nxt:
                        j, val = nxt
                        default = val
                        i = j + 1
                        continue
                    i += 1
                    continue

                if s2.lower().startswith("table of contents"):
                    i += 1
                    continue

                desc_lines.append(s2)
                i += 1

            description = "\n".join(desc_lines).strip()
            options = extract_value_meaning_map(name, desc_lines)

            vars_out.append(DocVar(
                program=program,
                namelist=current_namelist or "",
                name=name,
                vtype=vtype,
                default=default,
                description=description,
                options=options,
            ))
            continue

        i += 1

    return vars_out


def extract_value_meaning_map(varname: str, desc_lines: List[str]) -> Dict[str, str]:
    """
    Best-effort extractor for "Value -> Meaning" from QE docs lines.

    Supports patterns like:
      'grimme-d3', 'DFT-D3' :
         Semiempirical Grimme's DFT-D3...
      dftd3_version = 3 :
         Grimme-D3 (zero damping)
      0 ... Simple Gaussian (default)
    """
    opts: Dict[str, str] = {}
    if not desc_lines:
        return opts

    # normalize varname for numeric patterns
    base = varname.split("(", 1)[0].strip()

    def finalize(values: List[str], meaning_lines: List[str]) -> None:
        meaning = " ".join([x.strip() for x in meaning_lines if x.strip()]).strip()
        meaning = re.sub(r"\s+", " ", meaning)
        if not meaning:
            return
        for v in values:
            if v and v not in opts:
                opts[v] = meaning

    current_vals: Optional[List[str]] = None
    current_meaning: List[str] = []

    # helper: parse a line into option values + tail meaning
    def parse_option_line(line: str) -> Optional[Tuple[List[str], str]]:
        s = line.strip()

        # Pattern: "0 ... Simple Gaussian"
        m = re.match(r"^([+-]?\d+)\s*\.\.\.\s*(.+)$", s)
        if m:
            return [m.group(1)], m.group(2).strip()

        # Pattern: "=  0  Simple Gaussian"
        m = re.match(r"^=\s*([+-]?\d+)\s+(.+)$", s)
        if m:
            return [m.group(1)], m.group(2).strip()

        # Pattern: "'a', 'b', 'c' :"
        if "'" in s:
            # capture all quoted values before optional ":" and optional trailing text
            # e.g.  'grimme-d2', 'Grimme-D2', 'DFT-D', 'dft-d' :
            vals = re.findall(r"'([^']+)'", s)
            if vals:
                tail = ""
                # if there is text after ":" on same line, use it
                if ":" in s:
                    tail = s.split(":", 1)[1].strip()
                return vals, tail

        # Pattern: "dftd3_version = 3 :" or "cell_dofree = '2Dxy' :"
        m = re.match(rf"^{re.escape(base)}\s*=\s*([^:]+?)\s*:\s*(.*)$", s, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip()
            tail = m.group(2).strip()
            return [strip_quotes(val)], tail

        # Pattern: "dftd3_version = 3" (no colon) - ignore (too ambiguous)
        return None

    for line in desc_lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("[Back to Top]"):
            continue

        parsed = parse_option_line(s)
        if parsed:
            # finalize previous
            if current_vals is not None:
                finalize(current_vals, current_meaning)
            current_vals, tail = parsed
            current_meaning = []
            if tail:
                current_meaning.append(tail)
            continue

        if current_vals is not None:
            current_meaning.append(s)

    if current_vals is not None:
        finalize(current_vals, current_meaning)

    return opts


# -----------------------------
# Workflow builder
# -----------------------------


# -----------------------------
# Presets (import from text/PDF)
# -----------------------------

@dataclass
class QEPreset:
    """
    A preset is a named collection of raw namelist variable assignments.

    Structure:
      steps[step_key][NAMELIST][var] = "raw QE value"
    where step_key can be:
      "*" / "global" : apply to all pw.x steps
      "relax", "scf", "nscf_dos", "bands" : pw.x steps
      "dos", "projwfc", "bands_post" : post-processing steps (dos.x/projwfc.x/bands.x)
    """
    name: str
    steps: Dict[str, Dict[str, Dict[str, str]]]
    source: str = ""
    notes: str = ""


_PRESET_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(?:PRESET|Preset)\s*[:\-]\s*(.+?)\s*$")
_PRESET_RE2 = re.compile(r"^\s*\[\s*PRESET\s*[:\-]?\s*(.+?)\s*\]\s*$", re.IGNORECASE)
_STEP_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(?:STEP|Step)\s*[:\-]\s*(.+?)\s*$")
_STEP_RE2 = re.compile(r"^\s*\[\s*STEP\s+(.+?)\s*\]\s*$", re.IGNORECASE)


def _normalize_preset_step(step: str) -> str:
    t = (step or "").strip().lower().replace("-", "_").replace(" ", "_")
    if t in ("", "*", "global", "all", "any"):
        return "*"
    if t in ("relax", "vc_relax", "vc-relax", "ion_relax", "ions"):
        return "relax"
    if t in ("scf", "pw_scf"):
        return "scf"
    if t in ("nscf", "nscf_dos", "dos_nscf", "nscf-dos", "nscf_dos_soc"):
        return "nscf_dos"
    if t in ("bands", "pw_bands", "band"):
        return "bands"
    if t in ("dos", "dosx", "dos_x", "dos.x", "post_dos"):
        return "dos"
    if t in ("projwfc", "projwfc_x", "projwfc.x", "pdos"):
        return "projwfc"
    if t in ("bands_post", "bandsx", "bands_x", "bands.x", "post_bands"):
        return "bands_post"
    return t


def _parse_qe_namelists_from_text(text: str) -> Dict[str, Dict[str, str]]:
    """
    Parse QE-style namelist blocks from free text and return:
      NAMELIST -> {var -> raw_value_string}
    Variables are lower-cased for consistency with the rest of this script.
    """
    nls: Dict[str, Dict[str, str]] = {}
    current: Optional[str] = None

    for raw in (text or "").splitlines():
        line = _strip_inline_comment_qe(raw).strip()
        if not line:
            continue

        if line.startswith("&"):
            # &CONTROL / &SYSTEM / ...
            name = line[1:].strip().split()[0].upper()
            current = name
            nls.setdefault(current, {})
            continue

        if current and line.startswith("/"):
            current = None
            continue

        if current:
            for a in _split_fortran_assignments(line):
                if "=" not in a:
                    continue
                k, v = a.split("=", 1)
                nls[current][k.strip().lower()] = v.strip().rstrip(",")

    return nls


def load_qe_presets_from_file(path: Path) -> List[QEPreset]:
    """
    Load presets from a .txt/.md/.pdf file.

    Minimal supported format:

      PRESET: My preset name
      STEP: relax
      &CONTROL
        ...
      /
      &SYSTEM
        ...
      /

      STEP: scf
      &SYSTEM
        ...
      /

    You can also use markdown headings like:
      # PRESET: ...
      ## STEP: ...

    If no STEP is given, the whole block is treated as global ("*").
    """
    try:
        path = Path(path).expanduser().resolve()
    except Exception:
        path = Path(path)

    if not path.exists():
        return []

    if path.suffix.lower() == ".pdf":
        txt = _extract_text_from_pdf(path)
    else:
        txt = path.read_text(encoding="utf-8", errors="ignore")

    lines = txt.splitlines()

    presets_raw: List[Tuple[str, Dict[str, List[str]]]] = []  # (name, step->lines)
    cur_name: Optional[str] = None
    cur_steps: Dict[str, List[str]] = {}
    cur_step: str = "*"

    def _flush() -> None:
        nonlocal cur_name, cur_steps, cur_step
        if cur_name:
            presets_raw.append((cur_name.strip(), cur_steps))
        cur_name = None
        cur_steps = {}
        cur_step = "*"

    for ln in lines:
        m = _PRESET_RE.match(ln) or _PRESET_RE2.match(ln)
        if m:
            _flush()
            cur_name = m.group(1).strip()
            cur_steps = {}
            cur_step = "*"
            continue

        m2 = _STEP_RE.match(ln) or _STEP_RE2.match(ln)
        if m2 and cur_name:
            cur_step = _normalize_preset_step(m2.group(1))
            cur_steps.setdefault(cur_step, [])
            continue

        if cur_name:
            cur_steps.setdefault(cur_step, []).append(ln)

    _flush()

    presets: List[QEPreset] = []
    for name, step_lines in presets_raw:
        steps_out: Dict[str, Dict[str, Dict[str, str]]] = {}
        for step, ls in step_lines.items():
            blob = "\n".join(ls).strip()
            if not blob:
                continue
            steps_out[step] = _parse_qe_namelists_from_text(blob)
        if steps_out:
            presets.append(QEPreset(name=name, steps=steps_out, source=str(path)))
    return presets


def _raw_to_bool(val: str) -> Optional[bool]:
    t = (val or "").strip().strip(",").lower()
    if t in (".true.", "true", "t", ".t."):
        return True
    if t in (".false.", "false", "f", ".f."):
        return False
    return None


def _raw_to_float(val: str) -> Optional[float]:
    t = (val or "").strip().strip(",")
    if not t:
        return None
    t = t.replace("D", "e").replace("d", "e")
    try:
        return float(t)
    except Exception:
        return None


def _raw_to_int(val: str) -> Optional[int]:
    f = _raw_to_float(val)
    if f is None:
        return None
    try:
        return int(round(f))
    except Exception:
        return None


def _raw_to_str(val: str) -> str:
    return strip_quotes((val or "").strip().strip(","))


def apply_qe_preset(cfg: "WorkflowConfig", preset: QEPreset, auto: bool = False) -> None:
    """
    Apply a preset to the current workflow config:

    1) Store raw overrides for final input writing (pw_overrides_* / post_overrides_*)
    2) Also map a *subset* of common variables into cfg fields so the wizard
       defaults become sensible immediately.
    """
    print(hr("="))
    print(f"Applying preset: {preset.name}")
    if preset.source:
        print(f"  source: {preset.source}")

    pw_steps = {"relax", "scf", "nscf_dos", "bands"}
    post_steps = {"dos", "projwfc", "bands_post", "ph", "neb"}

    # 1) Store raw overrides
    for step_raw, nls in preset.steps.items():
        step = _normalize_preset_step(step_raw)
        if step == "*":
            for nl, vars_map in nls.items():
                cfg.pw_overrides_global.setdefault(nl, {}).update(vars_map)
        elif step in pw_steps:
            cfg.pw_overrides_by_step.setdefault(step, {})
            for nl, vars_map in nls.items():
                cfg.pw_overrides_by_step[step].setdefault(nl, {}).update(vars_map)
        else:
            # treat as post step
            cfg.post_overrides_by_step.setdefault(step, {})
            for nl, vars_map in nls.items():
                cfg.post_overrides_by_step[step].setdefault(nl, {}).update(vars_map)

    # 2) Best-effort mapping to cfg fields (use global + relax as hints)
    merged_nls: Dict[str, Dict[str, str]] = {}
    for step_try in ("*", "relax"):
        nls = preset.steps.get(step_try)
        if not nls:
            continue
        for nl, vmap in nls.items():
            merged_nls.setdefault(nl, {}).update(vmap)

    def _set_from(nl: str, var: str, kind: str, field: str) -> None:
        if nl not in merged_nls:
            return
        if var not in merged_nls[nl]:
            return
        raw = merged_nls[nl][var]
        if kind == "bool":
            b = _raw_to_bool(raw)
            if b is None:
                return
            setattr(cfg, field, b)
        elif kind == "float":
            f = _raw_to_float(raw)
            if f is None:
                return
            setattr(cfg, field, f)
        elif kind == "int":
            i = _raw_to_int(raw)
            if i is None:
                return
            setattr(cfg, field, i)
        else:
            setattr(cfg, field, _raw_to_str(raw))

    # CONTROL
    _set_from("CONTROL", "prefix", "str", "prefix")
    _set_from("CONTROL", "outdir", "str", "outdir")
    _set_from("CONTROL", "pseudo_dir", "str", "pseudo_dir")
    _set_from("CONTROL", "verbosity", "str", "verbosity")

    # SYSTEM
    _set_from("SYSTEM", "ecutwfc", "float", "ecutwfc")
    _set_from("SYSTEM", "ecutrho", "float", "ecutrho")
    _set_from("SYSTEM", "input_dft", "str", "input_dft")
    _set_from("SYSTEM", "vdw_corr", "str", "vdw_corr")
    _set_from("SYSTEM", "dftd3_version", "int", "dftd3_version")
    _set_from("SYSTEM", "dftd3_threebody", "bool", "dftd3_threebody")
    _set_from("SYSTEM", "assume_isolated", "str", "assume_isolated")
    _set_from("SYSTEM", "occupations", "str", "occupations")
    _set_from("SYSTEM", "smearing", "str", "smearing")
    _set_from("SYSTEM", "degauss", "float", "degauss_ry")
    _set_from("SYSTEM", "nosym", "bool", "nosym")
    _set_from("SYSTEM", "noinv", "bool", "noinv")

    # ELECTRONS
    _set_from("ELECTRONS", "conv_thr", "float", "conv_thr")
    _set_from("ELECTRONS", "electron_maxstep", "int", "electron_maxstep")
    _set_from("ELECTRONS", "diagonalization", "str", "diagonalization")
    _set_from("ELECTRONS", "mixing_mode", "str", "mixing_mode")
    _set_from("ELECTRONS", "mixing_beta", "float", "mixing_beta")

    # IONS / CELL
    _set_from("IONS", "ion_dynamics", "str", "ion_dynamics")
    _set_from("CELL", "cell_dynamics", "str", "cell_dynamics")
    _set_from("CELL", "press", "float", "press_kbar")
    _set_from("CELL", "press_conv_thr", "float", "press_conv_thr")
    _set_from("CELL", "cell_dofree", "str", "cell_dofree")

    print("Preset applied. (Raw overrides will be applied as FINAL overrides when writing inputs.)")
    print(hr("="))


@dataclass
class WorkflowConfig:
    # Paths and labels
    prefix: str = "qe_run"
    file_base: str = "espresso"
    outdir: str = "./tmp/"
    pseudo_dir: str = "./"

    # System type
    system_kind: str = "bulk"  # bulk or slab

    # -----------------------------
    # Workflow selection (what to generate)
    # -----------------------------
    do_relax: bool = True
    do_scf: bool = True
    do_dos: bool = True          # NSCF + dos.x + projwfc.x
    do_bands: bool = True        # bands + bands.x postproc

    # Optional / advanced workflows
    do_phonon_gamma: bool = False
    do_phonon_disp: bool = False
    do_tddft: bool = False       # turboTDDFT (turbo_lanczos/turbo_spectrum templates)
    do_xspectra: bool = False    # xspectra (XANES/EXAFS) template
    do_gipaw: bool = False       # gipaw (NMR/EFG/...) template
    do_neb: bool = False         # NEB template
    do_md: bool = False          # molecular dynamics template

    # -----------------------------
    # Physics settings (shared)
    # -----------------------------
    # Magnetism / SOC
    magnetism: str = "nonmag"  # nonmag, collinear, noncolin
    soc: bool = False
    starting_magnetization: Dict[str, float] = field(default_factory=dict)  # element -> starting magnetization

    # XC / vdW
    input_dft: str = "PBE"
    vdw_corr: str = "none"
    dftd3_version: Optional[int] = None
    dftd3_threebody: Optional[bool] = None

    # DFT+U (classic Hubbard_U(ityp))
    use_dftu: bool = False
    lda_plus_u_kind: int = 1
    hubbard_u: Dict[str, float] = field(default_factory=dict)   # element -> Hubbard_U (units per QE docs)
    hubbard_j0: Dict[str, float] = field(default_factory=dict)  # element -> Hubbard_J0 (optional)

    # Slab / 2D isolation + external field helpers
    assume_isolated: str = "none"  # 'none', '2D', 'esm', 'martyna-tuckerman', ...
    tefield: bool = False          # apply sawtooth electric field
    dipfield: bool = False         # dipole correction for tefield
    edir: int = 3                  # field direction (1=x,2=y,3=z)
    eamp: Optional[float] = None   # field amplitude (a.u.)
    eopreg: Optional[float] = None # length of empty region (a.u.)

    # Cutoffs
    ecutwfc: float = 60.0
    ecutrho: float = 480.0
    ecutfock: Optional[float] = None  # for hybrids
    nqx: Optional[Tuple[int, int, int]] = None

    # Bands / occupations
    nbnd: Optional[int] = None
    occupations: str = "smearing"  # fixed/smearing/tetrahedra
    smearing: str = "mv"           # gaussian/mp/mv/fd
    degauss_ry: float = 0.01

    # Electronic SCF
    conv_thr: float = 1e-8
    electron_maxstep: int = 100
    diagonalization: str = "rmm"
    mixing_mode: str = "plain"
    mixing_beta: float = 0.4
    real_space: Optional[bool] = None
    tqr: Optional[bool] = None

    # Symmetry
    nosym: bool = False
    noinv: bool = False

    # Relaxation
    relax_kind: str = "vc-relax"   # relax or vc-relax
    ion_dynamics: str = "bfgs"
    cell_dynamics: str = "bfgs"
    forc_conv_thr: float = 1e-3     # Ry/Bohr
    press_kbar: float = 0.0
    press_conv_thr: float = 0.5     # kbar
    cell_dofree: Optional[str] = "all"
    nstep: int = 100
    max_seconds: float = 86400.0
    restart_mode: str = "from_scratch"

    # MD template
    md_dt: float = 20.0
    md_nstep: int = 1000
    md_ion_dynamics: str = "verlet"

    # K-point meshes
    k_relax: Tuple[int, int, int] = (6, 6, 1)
    k_scf: Tuple[int, int, int] = (10, 10, 1)
    k_dos: Tuple[int, int, int] = (12, 12, 1)

    # Shifts for K_POINTS {automatic}: (s1 s2 s3), each 0 or 1 in QE.
    #  - Gamma-centered mesh: 0 0 0
    #  - Monkhorst-Pack (shifted) mesh: 1 1 1 (commonly used for bulk)
    # You can keep different shifts per workflow step if you want.
    k_shift_relax: Tuple[int, int, int] = (0, 0, 0)
    k_shift_scf: Tuple[int, int, int] = (0, 0, 0)
    k_shift_dos: Tuple[int, int, int] = (0, 0, 0)

    # DOS energy window (eV)
    dos_emin: float = -10.0
    dos_emax: float = 10.0
    dos_deltae: float = 0.01
    # PDOS energy window (eV)
    pdos_emin: float = -10.0
    pdos_emax: float = 10.0
    pdos_deltae: float = 0.01
    # DOS broadening (dos.x / projwfc.x): degauss is in Ry
    dos_degauss_ry: Optional[float] = None
    dos_ngauss: int = 0

    # Band path
    use_seekpath: bool = False
    band_points_per_segment: int = 20
    # If manual kpath: list of tuples (kx,ky,kz, npoints, label)
    band_kpath: List[Tuple[float, float, float, int, str]] = field(default_factory=list)

    # -----------------------------
    # Phonons (ph.x / q2r.x / matdyn.x)
    # -----------------------------
    ph_tr2_ph: float = 1e-12
    ph_epsil: bool = True
    ph_zeu: bool = True
    ph_asr: str = "crystal"
    ph_q: Tuple[float, float, float] = (0.0, 0.0, 0.0)      # q-point for gamma phonon
    ph_nq: Tuple[int, int, int] = (3, 3, 1)                 # nq grid for dispersion (ldisp=.true.)
    q2r_zasr: str = "crystal"
    matdyn_nk: Tuple[int, int, int] = (7, 7, 1)

    # -----------------------------
    # turboTDDFT (templates)
    # -----------------------------
    tddft_ipol: int = 4
    tddft_q: Tuple[float, float, float] = (0.0, 0.0, 0.1)
    tddft_itermax: int = 1000
    tddft_restart_step: int = 100
    tddft_start_ev: float = 0.0
    tddft_end_ev: float = 100.0
    tddft_epsil: float = 0.02
    tddft_increment_ev: float = 0.01

    # -----------------------------
    # XSpectra (template)
    # -----------------------------
    xs_edge: str = "K"
    xs_iatom: int = 1
    xs_na: int = 2
    xs_nb: int = 2
    xs_nc: int = 1
    xs_time_limit: float = 86400.0
    xs_xepsilon: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    xs_xniter: int = 2000
    xs_xerror: float = 0.001

    # -----------------------------
    # GIPAW (template)
    # -----------------------------
    gipaw_job: str = "nmr"
    gipaw_conv_threshold: float = 1e-14
    gipaw_q_gipaw: float = 0.01

    # -----------------------------
    # NEB (template)
    # -----------------------------
    neb_num_images: int = 5
    neb_nstep_path: int = 200
    neb_path_thr: float = 0.1
    neb_ci_scheme: str = "auto"
    neb_opt_scheme: str = "broyden"

    # -----------------------------
    # Advanced overrides (from presets / power-user tweaks)
    # Stored as raw QE-formatted values (strings) and applied as FINAL overrides
    # when writing input files.
    # Structure:
    #   pw_overrides_global[NAMELIST][var] = "value"
    #   pw_overrides_by_step[step][NAMELIST][var] = "value"
    # Steps: relax, scf, nscf_dos, bands
    #   post_overrides_by_step[step][NAMELIST][var] = "value"
    # Steps: dos, projwfc, bands_post, ph, neb, ...
    pw_overrides_global: Dict[str, Dict[str, str]] = field(default_factory=dict)
    pw_overrides_by_step: Dict[str, Dict[str, Dict[str, str]]] = field(default_factory=dict)
    post_overrides_by_step: Dict[str, Dict[str, Dict[str, str]]] = field(default_factory=dict)

def build_default_config_from_geom(geom: QEGeometry) -> WorkflowConfig:
    """
    Build a reasonable set of *defaults* from an existing QE input/geometry.

    Notes on slab detection:
    - We avoid a too-aggressive c/a heuristic because many layered BULK materials
      (e.g. Bi2Te3/Bi2Se3 in hex setting) naturally have large c.
    - We only *suggest* slab defaults when there are extra hints (assume_isolated,
      or an explicit 2D k-mesh with kz=1 plus a quite large c/a).

    The wizard will still ask you explicitly (bulk vs slab), and will update
    defaults accordingly.
    """
    cfg = WorkflowConfig()
    ctrl = geom.namelists.get("CONTROL", {})
    sysnl = geom.namelists.get("SYSTEM", {})

    # Carry over common paths/labels if present
    if "prefix" in ctrl:
        cfg.prefix = strip_quotes(ctrl["prefix"])
    if "outdir" in ctrl:
        cfg.outdir = strip_quotes(ctrl["outdir"])
    if "pseudo_dir" in ctrl:
        cfg.pseudo_dir = strip_quotes(ctrl["pseudo_dir"])

    # assume_isolated from geom if present
    assume = sysnl.get("assume_isolated")
    if assume:
        cfg.assume_isolated = strip_quotes(assume)

    # Try to infer k-mesh if K_POINTS {automatic} exists
    k_auto: Optional[Tuple[int, int, int]] = None
    for card in geom.cards:
        h = (card.header or "").strip().upper()
        if h.startswith("K_POINTS"):
            for ln in card.lines:
                s = ln.strip()
                if not s or s.startswith("#") or s.startswith("!"):
                    continue
                parts = s.split()
                if len(parts) >= 3:
                    try:
                        k_auto = (int(parts[0]), int(parts[1]), int(parts[2]))
                    except Exception:
                        k_auto = None
                break

    # c/a heuristic only as a weak hint, and only when kz==1
    ratio_ca: Optional[float] = None
    try:
        c = float(strip_quotes(sysnl.get("c", "0")))
        a = float(strip_quotes(sysnl.get("a", "0")))
        if a > 1e-12 and c > 1e-12:
            ratio_ca = c / a
    except Exception:
        ratio_ca = None

    # Detect slab-like hints
    slab_hint = False
    if cfg.assume_isolated and cfg.assume_isolated.lower() in ("2d", "esm", "martyna-tuckerman"):
        slab_hint = True
    if k_auto and k_auto[2] == 1 and ratio_ca is not None and ratio_ca > 8.0:
        slab_hint = True

    if slab_hint:
        cfg.system_kind = "slab"
        cfg.k_relax = (6, 6, 1)
        cfg.k_scf = (10, 10, 1)
        cfg.k_dos = (16, 16, 1)
        cfg.cell_dofree = "2Dxy"
    else:
        cfg.system_kind = "bulk"
        cfg.k_relax = (6, 6, 6)
        cfg.k_scf = (10, 10, 10)
        cfg.k_dos = (12, 12, 12)
        cfg.cell_dofree = "all"

    return cfg


def make_pw_input(geom: QEGeometry, cfg: WorkflowConfig, calculation: str, kmesh: Tuple[int, int, int],
                  kshift: Tuple[int, int, int], extra_system: Optional[Dict[str, str]] = None,
                  extra_control: Optional[Dict[str, str]] = None,
                  extra_electrons: Optional[Dict[str, str]] = None,
                  extra_ions: Optional[Dict[str, str]] = None,
                  extra_cell: Optional[Dict[str, str]] = None,
                  kpoints_block: Optional[CardBlock] = None) -> Tuple[List[Tuple[str, Dict[str, str]]], List[CardBlock], Dict[Tuple[str, str], str]]:
    """
    Create a pw.x input file based on geometry + config.
    Returns (namelists_in_order, cards, comments_map)
    """
    comments: Dict[Tuple[str, str], str] = {}

    # CONTROL
    ctrl: Dict[str, str] = {}
    ctrl.update(geom.namelists.get("CONTROL", {}))
    ctrl["calculation"] = qe_str(calculation)
    ctrl["prefix"] = qe_str(cfg.prefix)
    ctrl["outdir"] = qe_str(cfg.outdir)
    ctrl["pseudo_dir"] = qe_str(cfg.pseudo_dir)
    ctrl["tstress"] = qe_bool(True)
    ctrl["tprnfor"] = qe_bool(True)
    ctrl["max_seconds"] = qe_num(cfg.max_seconds)
    ctrl["restart_mode"] = qe_str(cfg.restart_mode)
    ctrl["verbosity"] = qe_str("low")
    if extra_control:
        ctrl.update(extra_control)

    # SYSTEM
    sysnl: Dict[str, str] = {}
    sysnl.update(geom.namelists.get("SYSTEM", {}))

    # Set nat/ntyp robustly
    sysnl["nat"] = qe_num(geom.nat())
    sysnl["ntyp"] = qe_num(geom.ntyp())

    # Basic DFT settings
    sysnl["ecutwfc"] = qe_num(cfg.ecutwfc)
    sysnl["ecutrho"] = qe_num(cfg.ecutrho)
    sysnl["input_dft"] = qe_str(cfg.input_dft)

    # vdW correction
    if cfg.vdw_corr and cfg.vdw_corr.lower() != "none":
        sysnl["vdw_corr"] = qe_str(cfg.vdw_corr)
        if cfg.vdw_corr.lower() in ("grimme-d3", "dft-d3", "grimme-d2", "dft-d"):
            # dftd3_version meaningful for D3; but QE doc uses it under vdw_corr section
            if cfg.dftd3_version is not None:
                sysnl["dftd3_version"] = qe_num(cfg.dftd3_version)
            if cfg.dftd3_threebody is not None:
                sysnl["dftd3_threebody"] = qe_bool(cfg.dftd3_threebody)

    # Slab isolation / assume_isolated helper
    if cfg.assume_isolated:
        sysnl["assume_isolated"] = qe_str(cfg.assume_isolated)

    # DFT+U (classic Hubbard_U(ityp))
    if cfg.use_dftu:
        sysnl["lda_plus_u"] = qe_bool(True)
        sysnl["lda_plus_u_kind"] = qe_num(cfg.lda_plus_u_kind)
        for it, (sym, _, _) in enumerate(geom.atomic_species(), 1):
            if sym in cfg.hubbard_u:
                sysnl[f"Hubbard_U({it})"] = qe_num(cfg.hubbard_u[sym])
            if sym in cfg.hubbard_j0:
                sysnl[f"Hubbard_J0({it})"] = qe_num(cfg.hubbard_j0[sym])

    # External electric field (sawtooth) + dipole correction (mainly for slabs)
    if cfg.tefield:
        sysnl["tefield"] = qe_bool(True)
        sysnl["dipfield"] = qe_bool(bool(cfg.dipfield))
        sysnl["edir"] = qe_num(int(cfg.edir))
        if cfg.eamp is not None:
            sysnl["eamp"] = qe_num(cfg.eamp)
        if cfg.eopreg is not None:
            sysnl["eopreg"] = qe_num(cfg.eopreg)

    # Magnetism / SOC
    if cfg.magnetism == "nonmag":
        sysnl["nspin"] = qe_num(1)
    elif cfg.magnetism == "collinear":
        sysnl["nspin"] = qe_num(2)
        # starting_magnetization per type (use wizard-provided values when available)
        for it, (sym, _, _) in enumerate(geom.atomic_species(), 1):
            key = f"starting_magnetization({it})"
            if key not in sysnl:
                sysnl[key] = qe_num(cfg.starting_magnetization.get(sym, 0.0))
    elif cfg.magnetism == "noncolin":
        sysnl["noncolin"] = qe_bool(True)
        if cfg.soc:
            sysnl["lspinorb"] = qe_bool(True)
        for it, (sym, _, _) in enumerate(geom.atomic_species(), 1):
            key = f"starting_magnetization({it})"
            if key not in sysnl:
                sysnl[key] = qe_num(cfg.starting_magnetization.get(sym, 0.0))

    # Occupations / smearing
    if cfg.occupations:
        sysnl["occupations"] = qe_str(cfg.occupations)
    if cfg.occupations.lower() == "smearing":
        # QE uses smearing string names: 'gaussian', 'methfessel-paxton', 'marzari-vanderbilt', 'fermi-dirac'
        smear_map = {
            "gaussian": "gaussian",
            "mp": "methfessel-paxton",
            "methfessel-paxton": "methfessel-paxton",
            "mv": "marzari-vanderbilt",
            "marzari-vanderbilt": "marzari-vanderbilt",
            "fd": "fermi-dirac",
            "fermi-dirac": "fermi-dirac",
        }
        sysnl["smearing"] = qe_str(smear_map.get(cfg.smearing.lower(), cfg.smearing))
        sysnl["degauss"] = qe_num(cfg.degauss_ry)

    # nbnd
    if cfg.nbnd is not None:
        sysnl["nbnd"] = qe_num(cfg.nbnd)

    # Hybrid extras
    if cfg.ecutfock is not None:
        sysnl["ecutfock"] = qe_num(cfg.ecutfock)
    if cfg.nqx is not None:
        nqx1, nqx2, nqx3 = cfg.nqx
        sysnl["nqx1"] = qe_num(nqx1)
        sysnl["nqx2"] = qe_num(nqx2)
        sysnl["nqx3"] = qe_num(nqx3)

    # Symmetry
    sysnl["nosym"] = qe_bool(cfg.nosym)
    sysnl["noinv"] = qe_bool(cfg.noinv)

    if extra_system:
        sysnl.update(extra_system)

    # ELECTRONS
    elec: Dict[str, str] = {}
    elec.update(geom.namelists.get("ELECTRONS", {}))
    elec["conv_thr"] = qe_num(cfg.conv_thr)
    elec["electron_maxstep"] = qe_num(cfg.electron_maxstep)
    elec["diagonalization"] = qe_str(cfg.diagonalization)
    elec["mixing_mode"] = qe_str(cfg.mixing_mode)
    elec["mixing_beta"] = qe_num(cfg.mixing_beta)
    if cfg.real_space is not None:
        elec["real_space"] = qe_bool(cfg.real_space)
    if cfg.tqr is not None:
        elec["tqr"] = qe_bool(cfg.tqr)
    if extra_electrons:
        elec.update(extra_electrons)

    # IONS
    ions: Dict[str, str] = {}
    ions.update(geom.namelists.get("IONS", {}))
    if calculation in ("relax", "vc-relax", "md", "vc-md"):
        ions["ion_dynamics"] = qe_str(cfg.ion_dynamics)
    if extra_ions:
        ions.update(extra_ions)

    # CELL
    cell: Dict[str, str] = {}
    cell.update(geom.namelists.get("CELL", {}))
    if calculation == "vc-relax":
        cell["cell_dynamics"] = qe_str(cfg.cell_dynamics)
        cell["press"] = qe_num(cfg.press_kbar)      # kbar
        cell["press_conv_thr"] = qe_num(cfg.press_conv_thr)
        if cfg.cell_dofree:
            cell["cell_dofree"] = qe_str(cfg.cell_dofree)
    if extra_cell:
        cell.update(extra_cell)

    # Cards: reuse from geom
    cards: List[CardBlock] = []
    for cname in ("ATOMIC_SPECIES", "ATOMIC_POSITIONS", "CELL_PARAMETERS", "K_POINTS"):
        c = geom.get_card(cname)
        if c and cname != "K_POINTS":  # we will generate kpoints unless user provided a custom block
            cards.append(CardBlock(header=c.header, lines=c.lines[:]))

    # K_POINTS
    if kpoints_block is not None:
        cards.append(kpoints_block)
    else:
        # IMPORTANT:
        # QE's K_POINTS card (Fortran card_kpoints) expects the *numeric* automatic mesh line
        # immediately after the "K_POINTS {automatic}" header. While QE supports "!" comments
        # in many contexts, inserting full comment lines here can break parsing with:
        #   "Error in routine card_kpoints: error while reading automatic k points"
        # Therefore we write ONLY the 6 integers on the next line.
        kp_lines: List[str] = [
            f"{kmesh[0]} {kmesh[1]} {kmesh[2]} {kshift[0]} {kshift[1]} {kshift[2]}"
        ]
        kp = CardBlock(header="K_POINTS {automatic}", lines=kp_lines)
        cards.append(kp)


    # Ordering
    namelists_in_order: List[Tuple[str, Dict[str, str]]] = [
        ("CONTROL", ctrl),
        ("SYSTEM", sysnl),
        ("ELECTRONS", elec),
    ]
    if calculation in ("relax", "vc-relax", "md", "vc-md"):
        namelists_in_order.append(("IONS", ions))
    if calculation == "vc-relax":
        namelists_in_order.append(("CELL", cell))

    # Minimal comments (can be expanded with QE docs if desired)
    comments[("CONTROL", "calculation")] = "Type of run: scf, nscf, relax, vc-relax, bands, ..."
    comments[("SYSTEM", "vdw_corr")] = "van der Waals correction (e.g. grimme-d3 / ts / mbd / xdm / none)"
    comments[("SYSTEM", "noncolin")] = "Noncollinear magnetism (required for SOC)."
    comments[("SYSTEM", "lspinorb")] = "Spin-orbit coupling (requires fully-relativistic pseudopotentials)."
    comments[("CELL", "press")] = "External pressure in kbar (vc-relax only)."

    return namelists_in_order, cards, comments


def default_hexagonal_kpath(points_per_seg: int = 20) -> List[Tuple[float, float, float, int, str]]:
    """
    Simple default hexagonal path: Γ–M–K–Γ–A–L–H–A
    Coordinates in crystal reciprocal coordinates (crystal_b convention).
    """
    G = (0.0, 0.0, 0.0)
    M = (0.5, 0.0, 0.0)
    K = (1.0/3.0, 1.0/3.0, 0.0)
    A = (0.0, 0.0, 0.5)
    L = (0.5, 0.0, 0.5)
    H = (1.0/3.0, 1.0/3.0, 0.5)
    # QE wants list of points with an integer "npoints to next"
    return [
        (*G, points_per_seg, "G"),
        (*M, points_per_seg, "M"),
        (*K, points_per_seg, "K"),
        (*G, points_per_seg, "G"),
        (*A, points_per_seg, "A"),
        (*L, points_per_seg, "L"),
        (*H, points_per_seg, "H"),
        (*A, points_per_seg, "A"),
    ]


def _geom_get_ibrav_int(geom: QEGeometry) -> Optional[int]:
    sysnl = geom.namelists.get("SYSTEM", {})
    raw = sysnl.get("ibrav", "")
    if raw is None:
        return None
    try:
        return int(float(strip_quotes(str(raw))))
    except Exception:
        return None


def infer_bravais_from_geom(geom: QEGeometry) -> str:
    """Very small heuristic: infer a Bravais family from ibrav (if present)."""
    ib = _geom_get_ibrav_int(geom)
    if ib in (1, 2, 3):
        return "cubic"
    if ib in (4, 5):
        return "hexagonal"
    if ib in (6, 7):
        return "tetragonal"
    if ib in (8, 9, 10, 11):
        return "orthorhombic"
    return "unknown"


def default_cubic_kpath(points_per_seg: int = 20) -> List[Tuple[float, float, float, int, str]]:
    """Simple cubic-like path: Γ–X–M–Γ–R–X (heuristic)."""
    G = (0.0, 0.0, 0.0)
    X = (0.5, 0.0, 0.0)
    M = (0.5, 0.5, 0.0)
    R = (0.5, 0.5, 0.5)
    return [
        (*G, points_per_seg, "G"),
        (*X, points_per_seg, "X"),
        (*M, points_per_seg, "M"),
        (*G, points_per_seg, "G"),
        (*R, points_per_seg, "R"),
        (*X, points_per_seg, "X"),
    ]


def default_tetragonal_kpath(points_per_seg: int = 20) -> List[Tuple[float, float, float, int, str]]:
    """Simple tetragonal-like path (heuristic)."""
    G = (0.0, 0.0, 0.0)
    X = (0.5, 0.0, 0.0)
    M = (0.5, 0.5, 0.0)
    Z = (0.0, 0.0, 0.5)
    R = (0.5, 0.0, 0.5)
    A = (0.5, 0.5, 0.5)
    return [
        (*G, points_per_seg, "G"),
        (*X, points_per_seg, "X"),
        (*M, points_per_seg, "M"),
        (*G, points_per_seg, "G"),
        (*Z, points_per_seg, "Z"),
        (*R, points_per_seg, "R"),
        (*A, points_per_seg, "A"),
        (*Z, points_per_seg, "Z"),
    ]


def default_orthorhombic_kpath(points_per_seg: int = 20) -> List[Tuple[float, float, float, int, str]]:
    """Simple orthorhombic-like path (heuristic)."""
    G = (0.0, 0.0, 0.0)
    X = (0.5, 0.0, 0.0)
    S = (0.5, 0.5, 0.0)
    Y = (0.0, 0.5, 0.0)
    Z = (0.0, 0.0, 0.5)
    U = (0.5, 0.0, 0.5)
    R = (0.5, 0.5, 0.5)
    T = (0.0, 0.5, 0.5)
    return [
        (*G, points_per_seg, "G"),
        (*X, points_per_seg, "X"),
        (*S, points_per_seg, "S"),
        (*Y, points_per_seg, "Y"),
        (*G, points_per_seg, "G"),
        (*Z, points_per_seg, "Z"),
        (*U, points_per_seg, "U"),
        (*R, points_per_seg, "R"),
        (*T, points_per_seg, "T"),
        (*Z, points_per_seg, "Z"),
    ]


def default_slab_2d_kpath(geom: QEGeometry, points_per_seg: int = 30) -> List[Tuple[float, float, float, int, str]]:
    """2D slab path (kz=0). Chooses hex vs rectangular based on ibrav."""
    br = infer_bravais_from_geom(geom)
    if br == "hexagonal":
        G = (0.0, 0.0, 0.0)
        M = (0.5, 0.0, 0.0)
        K = (1.0/3.0, 1.0/3.0, 0.0)
        return [
            (*G, points_per_seg, "G"),
            (*M, points_per_seg, "M"),
            (*K, points_per_seg, "K"),
            (*G, points_per_seg, "G"),
        ]
    # rectangular/square default
    G = (0.0, 0.0, 0.0)
    X = (0.5, 0.0, 0.0)
    M = (0.5, 0.5, 0.0)
    return [
        (*G, points_per_seg, "G"),
        (*X, points_per_seg, "X"),
        (*M, points_per_seg, "M"),
        (*G, points_per_seg, "G"),
    ]


def default_bulk_kpath_heuristic(geom: QEGeometry, points_per_seg: int = 20) -> List[Tuple[float, float, float, int, str]]:
    """Fallback k-path when seekpath is unavailable."""
    br = infer_bravais_from_geom(geom)
    if br == "cubic":
        return default_cubic_kpath(points_per_seg)
    if br == "tetragonal":
        return default_tetragonal_kpath(points_per_seg)
    if br == "orthorhombic":
        return default_orthorhombic_kpath(points_per_seg)
    # default to hex (also covers trigonal-ish ibrav=4/5)
    return default_hexagonal_kpath(points_per_seg)


def default_band_kpath_for_geom(geom: QEGeometry, system_kind: str, points_per_seg: int = 20) -> List[Tuple[float, float, float, int, str]]:
    """Choose a reasonable built-in band path for bulk vs slab."""
    if (system_kind or "").strip().lower() == "slab":
        return default_slab_2d_kpath(geom, points_per_seg=max(points_per_seg, 10))
    return default_bulk_kpath_heuristic(geom, points_per_seg=max(points_per_seg, 10))



def make_kpoints_crystal_b(kpath: List[Tuple[float, float, float, int, str]]) -> CardBlock:
    lines = [str(len(kpath))]
    for (kx, ky, kz, npts, label) in kpath:
        # Format: kx ky kz npts !LABEL
        lines.append(f"{kx:.8f} {ky:.8f} {kz:.8f} {npts} !{label}")
    return CardBlock(header="K_POINTS {crystal_b}", lines=lines)


def try_seekpath_kpath(
    geom: QEGeometry,
    points_per_seg: int = 20,
    *,
    debug: bool = False,
) -> Optional[List[Tuple[float, float, float, int, str]]]:
    """Generate a symmetry-aware band k-path using ``seekpath`` (if available).

    Returns:
        A list in QE ``K_POINTS {crystal_b}`` format:
        ``[(kx, ky, kz, npoints_to_next, label), ...]`` where the k-coordinates
        are fractional coordinates in the reciprocal lattice basis.

    Notes:
        * This function is deliberately *best-effort* and will return ``None`` if
          seekpath isn't installed or symmetry detection fails.
        * When ``debug=True`` it prints why it failed and *which Python* is
          running this script (this is the most common failure mode on clusters
          where ``QE`` is launched with a different interpreter than the one
          where you installed seekpath).
    """

    try:
        import seekpath  # type: ignore
    except Exception as e:
        if debug:
            print("[seekpath] import failed. This script is running with:")
            print(f"          sys.executable = {sys.executable}")
            print(f"          error          = {e}")
            print("[seekpath] Fix (install into THIS python):")
            print(f"          {sys.executable} -m pip install seekpath spglib")
        return None

    # Need lattice vectors (Angstrom) and positions in fractional coords + atomic numbers
    lattice = geom_to_lattice_vectors(geom)
    if lattice is None:
        if debug:
            print("[seekpath] failed: could not infer lattice vectors.")
            print("          Provide CELL_PARAMETERS {angstrom} OR a supported ibrav + (A,B,C)/(a,b,c).")
        return None
    positions, numbers = geom_to_seekpath_positions_numbers(geom, lattice=lattice, debug=debug)
    if not positions or not numbers:
        if debug:
            print("[seekpath] failed: could not extract atomic positions + atomic numbers.")
            print("          Tip: ATOMIC_POSITIONS {crystal} is best, but {angstrom}/{bohr}/{alat} is now supported.")
        return None

    # Build seekpath structure
    structure = (lattice, positions, numbers)
    try:
        path_data = seekpath.get_path(structure)  # type: ignore
    except Exception as e:
        if debug:
            print("[seekpath] seekpath.get_path(structure) failed:")
            print(f"          error = {e!r}")
            try:
                import seekpath as _sp
                print(f"          seekpath version = {_sp.__version__}")
            except Exception:
                pass
            print("          If this is a non-primitive or problematic cell, try:")
            print("            * using ibrav=0 + explicit CELL_PARAMETERS {angstrom}")
            print("            * using ATOMIC_POSITIONS {crystal}")
            print("            * or choose the built-in heuristic k-path instead")
        return None

    # seekpath returns point_coords dict and path list of tuples like ('GAMMA','M')
    point_coords = path_data.get("point_coords", {})
    path = path_data.get("path", [])

    # Build kpath list for QE: for each segment endpoint, add that point with npoints
    out: List[Tuple[float, float, float, int, str]] = []
    for seg in path:
        if len(seg) != 2:
            continue
        start, end = seg
        # We encode by adding start (with npoints to next) and end will be added as start of next;
        # but QE expects a list of points, each with "npoints" to next. We'll add the end too, with npoints.
        if start not in point_coords or end not in point_coords:
            continue
        # Add start
        if not out or out[-1][4] != str(start):
            k = point_coords[start]
            out.append((float(k[0]), float(k[1]), float(k[2]), points_per_seg, str(start)))
        # Add end
        k = point_coords[end]
        out.append((float(k[0]), float(k[1]), float(k[2]), points_per_seg, str(end)))
    # QE requires integer npoints for each point; last one is ignored but must be present. We'll keep.
    return out or None


def geom_to_lattice_vectors(geom: QEGeometry) -> Optional[List[List[float]]]:
    """Infer real-space lattice vectors (Angstrom) from a QE input.

    This is used for:
      * k-spacing → nk1 nk2 nk3 conversion
      * converting ATOMIC_POSITIONS {angstrom|bohr|alat} → {crystal}
      * seekpath k-path generation

    Supported:
      * ibrav = 0 with CELL_PARAMETERS {angstrom|bohr|alat}
      * All standard QE ibrav values: 1..14 plus special variants (-3, -5, -9, 91, -12, -13)
        (following the QE INPUT_PW / latgen definitions)

    Returns:
        3x3 list of lattice vectors in Angstrom, or None if not inferable.
    """

    # -----------------------------
    # 1) CELL_PARAMETERS (works for any lattice)
    # -----------------------------
    cell = geom.get_card("CELL_PARAMETERS")
    if cell:
        header = cell.header.lower()
        unit = "alat"  # QE default if not specified
        m = re.search(r"\{([^}]+)\}", header)
        if m:
            unit = m.group(1).strip().lower()

        vecs: List[List[float]] = []
        for ln in cell.lines[:3]:
            parts = ln.split()
            if len(parts) >= 3:
                try:
                    vecs.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    return None
        if len(vecs) != 3:
            return None

        bohr_to_ang = 0.52917721092

        if unit == "angstrom":
            return vecs
        if unit == "bohr":
            return [[x * bohr_to_ang for x in v] for v in vecs]
        if unit == "alat":
            # alat is usually celldm(1) in bohr, but sometimes A/a is provided in angstrom
            sysnl = geom.namelists.get("SYSTEM", {})
            sys_lc = {k.lower(): v for k, v in sysnl.items()}

            def _get_float(key: str) -> Optional[float]:
                v = sysnl.get(key)
                if v is None:
                    v = sys_lc.get(key.lower())
                if v is None:
                    return None
                try:
                    return float(strip_quotes(v))
                except Exception:
                    return None

            alat_ang = None
            cd1 = _get_float("celldm(1)")
            if cd1 and cd1 > 0:
                alat_ang = cd1 * bohr_to_ang
            if not alat_ang:
                alat_ang = _get_float("A") or _get_float("a")
            if not alat_ang or alat_ang <= 0:
                return None
            return [[x * alat_ang for x in v] for v in vecs]

        # Unknown unit
        return None

    # -----------------------------
    # 2) ibrav-based inference (latgen definitions)
    # -----------------------------
    sysnl = geom.namelists.get("SYSTEM", {})
    sys_lc = {k.lower(): v for k, v in sysnl.items()}

    def _get_float(*keys: str) -> Optional[float]:
        for key in keys:
            v = sysnl.get(key)
            if v is None:
                v = sys_lc.get(key.lower())
            if v is None:
                continue
            try:
                return float(strip_quotes(v))
            except Exception:
                continue
        return None

    # Read ibrav (keep sign — negative variants have different QE conventions)
    ibrav_raw = _get_float("ibrav")
    try:
        ibrav = int(ibrav_raw) if ibrav_raw is not None else 0
    except Exception:
        ibrav = 0

    bohr_to_ang = 0.52917721092

    # Lattice lengths
    a_ang = _get_float("A", "a")
    cd1 = _get_float("celldm(1)")
    if (a_ang is None or a_ang <= 0) and cd1 and cd1 > 0:
        a_ang = cd1 * bohr_to_ang

    if not a_ang or a_ang <= 0:
        return None

    # b and c may be expressed as ratios via celldm(2), celldm(3)
    b_ang = _get_float("B", "b")
    c_ang = _get_float("C", "c")

    cd2 = _get_float("celldm(2)")
    cd3 = _get_float("celldm(3)")

    if (b_ang is None or b_ang <= 0) and cd2 and cd2 > 0:
        b_ang = a_ang * cd2
    if (c_ang is None or c_ang <= 0) and cd3 and cd3 > 0:
        c_ang = a_ang * cd3

    # Angle cosines (when needed)
    # These are QE input variables (all dimensionless):
    #   celldm(4..6) OR (cosAB, cosAC, cosBC) OR (cosab, cosac, cosbc)
    cd4 = _get_float("celldm(4)")
    cd5 = _get_float("celldm(5)")
    cd6 = _get_float("celldm(6)")

    cos_ab = _get_float("cosAB", "cosab", "cos_ab")
    cos_ac = _get_float("cosAC", "cosac", "cos_ac")
    cos_bc = _get_float("cosBC", "cosbc", "cos_bc")

    def _clamp_cos(x: float) -> float:
        return max(-1.0, min(1.0, float(x)))

    def _sin_from_cos(c: float) -> float:
        c = _clamp_cos(c)
        return math.sqrt(max(0.0, 1.0 - c * c))

    # -----------------------------
    # ibrav definitions (QE latgen)
    # -----------------------------

    # 1) Cubic P
    if ibrav == 1:
        return [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]]

    # 2) Cubic F (fcc)
    if ibrav == 2:
        return [[a_ang/2.0, 0.0, a_ang/2.0], [a_ang/2.0, a_ang/2.0, 0.0], [0.0, a_ang/2.0, a_ang/2.0]]

    # 3) Cubic I (bcc)
    if ibrav == 3:
        return [[a_ang/2.0, a_ang/2.0, a_ang/2.0], [-a_ang/2.0, a_ang/2.0, a_ang/2.0], [-a_ang/2.0, -a_ang/2.0, a_ang/2.0]]

    # -3) Cubic I (bcc) alternative
    if ibrav == -3:
        return [[-a_ang/2.0, a_ang/2.0, a_ang/2.0], [a_ang/2.0, -a_ang/2.0, a_ang/2.0], [a_ang/2.0, a_ang/2.0, -a_ang/2.0]]

    # 4) Hexagonal / Trigonal P
    if ibrav == 4:
        if not c_ang or c_ang <= 0:
            return None
        v1 = [a_ang, 0.0, 0.0]
        v2 = [-a_ang/2.0, a_ang*math.sqrt(3.0)/2.0, 0.0]
        v3 = [0.0, 0.0, c_ang]
        return [v1, v2, v3]

    # 5) Trigonal R (rhombohedral) — 3-fold axis along c
    if ibrav == 5:
        # QE: celldm(4) = cos(gamma)
        cosg = cd4
        if cosg is None:
            # try any of cosAB/cosAC/cosBC (for rhombohedral they should be equal)
            cosg = cos_ab if cos_ab is not None else (cos_ac if cos_ac is not None else cos_bc)
        if cosg is None:
            return None
        cosg = _clamp_cos(cosg)
        # Guard against invalid values
        if (1.0 + 2.0*cosg) < 0.0:
            return None
        tx = math.sqrt(max(0.0, (1.0 - cosg) / 2.0))
        ty = math.sqrt(max(0.0, (1.0 - cosg) / 6.0))
        tz = math.sqrt(max(0.0, (1.0 + 2.0*cosg) / 3.0))
        v1 = [a_ang*tx, -a_ang*ty, a_ang*tz]
        v2 = [0.0, a_ang*2.0*ty, a_ang*tz]
        v3 = [-a_ang*tx, -a_ang*ty, a_ang*tz]
        return [v1, v2, v3]

    # -5) Trigonal R (rhombohedral) — 3-fold axis along (111)
    if ibrav == -5:
        cosg = cd4
        if cosg is None:
            cosg = cos_ab if cos_ab is not None else (cos_ac if cos_ac is not None else cos_bc)
        if cosg is None:
            return None
        cosg = _clamp_cos(cosg)
        if (1.0 + 2.0*cosg) < 0.0:
            return None
        tx = math.sqrt(max(0.0, (1.0 - cosg) / 2.0))
        ty = math.sqrt(max(0.0, (1.0 - cosg) / 6.0))
        tz = math.sqrt(max(0.0, (1.0 + 2.0*cosg) / 3.0))
        a_p = a_ang / math.sqrt(3.0)
        u = tz - 2.0*math.sqrt(2.0)*ty
        v = tz + math.sqrt(2.0)*ty
        v1 = [a_p*u, a_p*v, a_p*v]
        v2 = [a_p*v, a_p*u, a_p*v]
        v3 = [a_p*v, a_p*v, a_p*u]
        return [v1, v2, v3]

    # 6) Tetragonal P
    if ibrav == 6:
        if not c_ang or c_ang <= 0:
            return None
        return [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, c_ang]]

    # 7) Tetragonal I (body-centered tetragonal)
    if ibrav == 7:
        if not c_ang or c_ang <= 0:
            return None
        return [[a_ang/2.0, -a_ang/2.0, c_ang/2.0], [a_ang/2.0, a_ang/2.0, c_ang/2.0], [-a_ang/2.0, -a_ang/2.0, c_ang/2.0]]

    # Need b,c for all orthorhombic / monoclinic / triclinic below
    def _need_b_c() -> bool:
        return (b_ang is not None and b_ang > 0 and c_ang is not None and c_ang > 0)

    # 8) Orthorhombic P
    if ibrav == 8:
        if not _need_b_c():
            return None
        return [[a_ang, 0.0, 0.0], [0.0, b_ang, 0.0], [0.0, 0.0, c_ang]]

    # 9) Orthorhombic base-centered
    if ibrav == 9:
        if not _need_b_c():
            return None
        return [[a_ang/2.0, b_ang/2.0, 0.0], [-a_ang/2.0, b_ang/2.0, 0.0], [0.0, 0.0, c_ang]]

    # -9) Orthorhombic base-centered alternative
    if ibrav == -9:
        if not _need_b_c():
            return None
        return [[a_ang/2.0, -b_ang/2.0, 0.0], [a_ang/2.0, b_ang/2.0, 0.0], [0.0, 0.0, c_ang]]

    # 91) Orthorhombic one-face base-centered (A-type)
    if ibrav == 91:
        if not _need_b_c():
            return None
        return [[a_ang, 0.0, 0.0], [0.0, b_ang/2.0, -c_ang/2.0], [0.0, b_ang/2.0, c_ang/2.0]]

    # 10) Orthorhombic face-centered
    if ibrav == 10:
        if not _need_b_c():
            return None
        v1 = [a_ang/2.0, 0.0, c_ang/2.0]
        v2 = [a_ang/2.0, b_ang/2.0, 0.0]
        v3 = [0.0, b_ang/2.0, c_ang/2.0]
        return [v1, v2, v3]

    # 11) Orthorhombic body-centered
    if ibrav == 11:
        if not _need_b_c():
            return None
        v1 = [a_ang/2.0, b_ang/2.0, c_ang/2.0]
        v2 = [-a_ang/2.0, b_ang/2.0, c_ang/2.0]
        v3 = [-a_ang/2.0, -b_ang/2.0, c_ang/2.0]
        return [v1, v2, v3]

    # 12) Monoclinic P (unique axis c)
    if ibrav == 12:
        if not _need_b_c():
            return None
        # QE: celldm(4) = cos(ab)
        cosg = cd4
        if cosg is None:
            cosg = cos_ab
        if cosg is None:
            return None
        cosg = _clamp_cos(cosg)
        sing = _sin_from_cos(cosg)
        v1 = [a_ang, 0.0, 0.0]
        v2 = [b_ang*cosg, b_ang*sing, 0.0]
        v3 = [0.0, 0.0, c_ang]
        return [v1, v2, v3]

    # -12) Monoclinic P (unique axis b)
    if ibrav == -12:
        if not _need_b_c():
            return None
        # QE: celldm(5) = cos(ac)
        cosb = cd5
        if cosb is None:
            cosb = cos_ac
        if cosb is None:
            return None
        cosb = _clamp_cos(cosb)
        sinb = _sin_from_cos(cosb)
        v1 = [a_ang, 0.0, 0.0]
        v2 = [0.0, b_ang, 0.0]
        v3 = [c_ang*cosb, 0.0, c_ang*sinb]
        return [v1, v2, v3]

    # 13) Monoclinic base-centered (unique axis c)
    if ibrav == 13:
        if not _need_b_c():
            return None
        # QE: celldm(4) = cos(gamma)
        cosg = cd4
        if cosg is None:
            cosg = cos_ab
        if cosg is None:
            return None
        cosg = _clamp_cos(cosg)
        sing = _sin_from_cos(cosg)
        v1 = [a_ang/2.0, 0.0, -c_ang/2.0]
        v2 = [b_ang*cosg, b_ang*sing, 0.0]
        v3 = [a_ang/2.0, 0.0, c_ang/2.0]
        return [v1, v2, v3]

    # -13) Monoclinic base-centered (unique axis b)
    if ibrav == -13:
        if not _need_b_c():
            return None
        # QE: celldm(5) = cos(beta)
        cosb = cd5
        if cosb is None:
            cosb = cos_ac
        if cosb is None:
            return None
        cosb = _clamp_cos(cosb)
        sinb = _sin_from_cos(cosb)
        v1 = [a_ang/2.0, b_ang/2.0, 0.0]
        v2 = [-a_ang/2.0, b_ang/2.0, 0.0]
        v3 = [c_ang*cosb, 0.0, c_ang*sinb]
        return [v1, v2, v3]

    # 14) Triclinic
    if ibrav == 14:
        if not _need_b_c():
            return None
        # QE: celldm(4)=cos(bc), celldm(5)=cos(ac), celldm(6)=cos(ab)
        cosa = cd4 if cd4 is not None else cos_bc  # cos(alpha) = cos(b,c)
        cosb = cd5 if cd5 is not None else cos_ac  # cos(beta)  = cos(a,c)
        cosg = cd6 if cd6 is not None else cos_ab  # cos(gamma) = cos(a,b)
        if cosa is None or cosb is None or cosg is None:
            return None
        cosa = _clamp_cos(cosa)
        cosb = _clamp_cos(cosb)
        cosg = _clamp_cos(cosg)
        sing = _sin_from_cos(cosg)
        if sing <= 1e-12:
            return None
        v1 = [a_ang, 0.0, 0.0]
        v2 = [b_ang*cosg, b_ang*sing, 0.0]
        # Third vector components
        v3x = c_ang*cosb
        v3y = c_ang*(cosa - cosb*cosg)/sing
        inside = 1.0 + 2.0*cosa*cosb*cosg - cosa*cosa - cosb*cosb - cosg*cosg
        if inside < -1e-10:
            return None
        v3z = c_ang*math.sqrt(max(0.0, inside))/sing
        v3 = [v3x, v3y, v3z]
        return [v1, v2, v3]

    return None
def geom_to_seekpath_positions_numbers(
    geom: QEGeometry,
    *,
    lattice: Optional[List[List[float]]] = None,
    debug: bool = False,
) -> Tuple[List[List[float]], List[int]]:
    """Extract atomic positions + atomic numbers for seekpath.

    seekpath expects:
      * ``lattice``: 3x3 lattice vectors (Cartesian, any units)
      * ``positions``: fractional coordinates (crystal)
      * ``numbers``: atomic numbers

    We support the most common QE conventions:
      - ``ATOMIC_POSITIONS {crystal}`` / ``{crystal_sg}``  -> already fractional
      - ``ATOMIC_POSITIONS {angstrom}``                   -> converted to fractional
      - ``ATOMIC_POSITIONS {bohr}``                       -> converted to fractional
      - ``ATOMIC_POSITIONS {alat}``                       -> converted to fractional (needs celldm(1) or A/a)

    If conversion is needed and ``lattice`` is not provided, we will try to infer it.
    """
    pos_card = geom.get_card("ATOMIC_POSITIONS")
    if not pos_card:
        return [], []

    header = pos_card.header.lower()
    # Default in QE is usually "alat" if no {...} is provided.
    kind = "alat"
    m = re.search(r"\{([^}]+)\}", header)
    if m:
        kind = m.group(1).strip().lower()
    else:
        # also allow headers like: ATOMIC_POSITIONS crystal
        parts = header.split()
        if len(parts) >= 2 and parts[0].startswith("atomic_positions"):
            kind = parts[1].strip().lower()

    # Map symbol -> atomic number
    zmap = periodic_table_z()

    # Helpers: 3x3 inverse (no numpy)
    def _inv3(m3: List[List[float]]) -> Optional[List[List[float]]]:
        if len(m3) != 3 or any(len(r) != 3 for r in m3):
            return None
        a, b, c = m3[0]
        d, e, f = m3[1]
        g, h, i = m3[2]
        det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        if abs(det) < 1e-14:
            return None
        inv_det = 1.0 / det
        return [
            [(e * i - f * h) * inv_det, (c * h - b * i) * inv_det, (b * f - c * e) * inv_det],
            [(f * g - d * i) * inv_det, (a * i - c * g) * inv_det, (c * d - a * f) * inv_det],
            [(d * h - e * g) * inv_det, (b * g - a * h) * inv_det, (a * e - b * d) * inv_det],
        ]

    def _rowvec_mul(v: List[float], m3: List[List[float]]) -> List[float]:
        # v (1x3) times m3 (3x3)
        return [
            v[0] * m3[0][0] + v[1] * m3[1][0] + v[2] * m3[2][0],
            v[0] * m3[0][1] + v[1] * m3[1][1] + v[2] * m3[2][1],
            v[0] * m3[0][2] + v[1] * m3[1][2] + v[2] * m3[2][2],
        ]

    # If we need conversion to fractional, we must have lattice
    if lattice is None and kind not in ("crystal", "crystal_sg"):
        lattice = geom_to_lattice_vectors(geom)

    inv_lat: Optional[List[List[float]]] = None
    if kind not in ("crystal", "crystal_sg"):
        if not lattice:
            if debug:
                print(f"[seekpath] ATOMIC_POSITIONS {{{kind}}} needs lattice to convert -> fractional, but lattice is unavailable.")
            return [], []
        inv_lat = _inv3(lattice)
        if inv_lat is None:
            if debug:
                print("[seekpath] failed to invert lattice matrix (singular?).")
            return [], []

    # Unit conversion for cartesian position kinds
    bohr_to_ang = 0.52917721092
    alat_ang: Optional[float] = None
    if kind == "alat":
        sysnl = geom.namelists.get("SYSTEM", {})
        if "celldm(1)" in sysnl:
            try:
                alat_ang = float(strip_quotes(sysnl["celldm(1)"])) * bohr_to_ang
            except Exception:
                alat_ang = None
        if alat_ang is None:
            # Some inputs use A/a directly in angstrom
            try:
                alat_ang = float(strip_quotes(sysnl.get("A", sysnl.get("a", "0"))))
            except Exception:
                alat_ang = None
        if not alat_ang or alat_ang <= 0:
            if debug:
                print("[seekpath] ATOMIC_POSITIONS {alat}: could not determine alat length from celldm(1) or A/a.")
            return [], []

    positions: List[List[float]] = []
    numbers: List[int] = []
    for ln in pos_card.lines:
        parts = ln.split()
        if len(parts) < 4:
            continue
        sym = parts[0]
        try:
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            continue

        znum = zmap.get(sym.capitalize())
        if not znum:
            # Try stripping any trailing digits (rare in QE but can happen)
            znum = zmap.get(re.sub(r"\d+$", "", sym).capitalize())
        if not znum:
            continue

        if kind in ("crystal", "crystal_sg"):
            frac = [x, y, z]
        else:
            # Convert to Angstrom cartesian, then to fractional using inv(lattice)
            r = [x, y, z]
            if kind == "bohr":
                r = [x * bohr_to_ang, y * bohr_to_ang, z * bohr_to_ang]
            elif kind == "alat":
                assert alat_ang is not None
                r = [x * alat_ang, y * alat_ang, z * alat_ang]
            # For "angstrom" or unknown -> treat as angstrom
            assert inv_lat is not None
            frac = _rowvec_mul(r, inv_lat)

        positions.append([float(frac[0]), float(frac[1]), float(frac[2])])
        numbers.append(int(znum))

    return positions, numbers


def periodic_table_z() -> Dict[str, int]:
    # Minimal mapping; extend as needed
    elems = [
        "H","He",
        "Li","Be","B","C","N","O","F","Ne",
        "Na","Mg","Al","Si","P","S","Cl","Ar",
        "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
        "Ga","Ge","As","Se","Br","Kr",
        "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
        "In","Sn","Sb","Te","I","Xe",
        "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
        "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
        "Tl","Pb","Bi","Po","At","Rn",
    ]
    return {sym: i+1 for i, sym in enumerate(elems)}




# -----------------------------
# K-mesh helpers (QE K_POINTS)
# -----------------------------

def _vec_dot(u: Sequence[float], v: Sequence[float]) -> float:
    return float(u[0]*v[0] + u[1]*v[1] + u[2]*v[2])


def _vec_cross(u: Sequence[float], v: Sequence[float]) -> List[float]:
    return [
        float(u[1]*v[2] - u[2]*v[1]),
        float(u[2]*v[0] - u[0]*v[2]),
        float(u[0]*v[1] - u[1]*v[0]),
    ]


def _vec_norm(u: Sequence[float]) -> float:
    return math.sqrt(_vec_dot(u, u))


def reciprocal_vectors_no_2pi(lattice_ang: List[List[float]]) -> Optional[List[List[float]]]:
    """
    Reciprocal lattice vectors WITHOUT the 2*pi factor.

    Given real-space lattice vectors a1,a2,a3 in Angstrom:
        b1 = (a2 x a3) / V
        b2 = (a3 x a1) / V
        b3 = (a1 x a2) / V
    where V = a1 · (a2 x a3)

    Units: 1/Angstrom.

    NOTE on k-spacing units:
    Many tools (incl. VASPKIT) ask for "k-spacing in units of 2*pi/Angstrom".
    If the user enters a number like 0.03, they often mean:
        physical_spacing ≈ 0.03 * (2*pi/Angstrom)
    Using reciprocal vectors WITHOUT 2*pi makes the common rule of thumb:
        nk_i ≈ ceil(|b_i| / kspacing_user)
    match those VASPKIT-style numbers.
    """
    if not lattice_ang or len(lattice_ang) != 3:
        return None
    a1, a2, a3 = lattice_ang
    v = _vec_dot(a1, _vec_cross(a2, a3))
    if abs(v) < 1e-12:
        return None
    b1 = [x / v for x in _vec_cross(a2, a3)]
    b2 = [x / v for x in _vec_cross(a3, a1)]
    b3 = [x / v for x in _vec_cross(a1, a2)]
    return [b1, b2, b3]


def reciprocal_lengths_no_2pi(lattice_ang: List[List[float]]) -> Optional[Tuple[float, float, float]]:
    b = reciprocal_vectors_no_2pi(lattice_ang)
    if not b:
        return None
    return (_vec_norm(b[0]), _vec_norm(b[1]), _vec_norm(b[2]))


def kmesh_from_kspacing(lattice_ang: List[List[float]], kspacing: float, system_kind: str) -> Optional[Tuple[int, int, int]]:
    """
    Convert a target k-spacing (VASPKIT-style, in units of 2*pi/Angstrom) to an
    integer QE automatic mesh (nk1 nk2 nk3).

    Strategy: nk_i = ceil(|b_i| / kspacing), where |b_i| are reciprocal lengths
    without 2*pi.

    For slabs: force nk3 = 1 (vacuum direction).
    """
    if kspacing <= 0:
        return (1, 1, 1)
    bl = reciprocal_lengths_no_2pi(lattice_ang)
    if not bl:
        return None
    nk = [max(1, int(math.ceil(bl[i] / kspacing))) for i in range(3)]
    if system_kind == "slab":
        nk[2] = 1
    return (nk[0], nk[1], nk[2])


# -----------------------------
# K-mesh sanity helpers
# -----------------------------

# Heuristic threshold for warning about very dense full k-point meshes.
# (This is BEFORE symmetry/IBZ reduction, so it is intentionally conservative.)
KPOINTS_DENSE_WARN = 2000

def estimate_total_kpoints(mesh: Tuple[int, int, int], system_kind: str) -> int:
    """Estimate total k-point count for the full grid (before symmetry reduction)."""
    if not mesh:
        return 0
    kind = (system_kind or "").strip().lower()
    if kind == "slab":
        # For slabs we typically force nk3=1; report the in-plane total.
        return int(mesh[0] * mesh[1])
    return int(mesh[0] * mesh[1] * mesh[2])

def describe_kpoint_count(mesh: Tuple[int, int, int], system_kind: str) -> str:
    kind = (system_kind or "").strip().lower()
    if kind == "slab":
        return f"nk1*nk2 = {mesh[0]}*{mesh[1]} = {estimate_total_kpoints(mesh, 'slab')} (nk3 forced to 1)"
    return f"nk1*nk2*nk3 = {mesh[0]}*{mesh[1]}*{mesh[2]} = {estimate_total_kpoints(mesh, 'bulk')}"

def warn_if_kmesh_too_dense(mesh: Tuple[int, int, int], system_kind: str,
                            threshold: int = KPOINTS_DENSE_WARN, *, scheme_key: str = "") -> bool:
    """Print a warning if the k-mesh looks too dense. Returns True if warned."""
    n = estimate_total_kpoints(mesh, system_kind)
    if n > threshold:
        print(f"WARNING: Estimated total k-points = {n} (> {threshold}). Consider using a larger k-spacing / coarser mesh.")
        sk = (scheme_key or "").strip().lower()
        if sk in ("ibz-gamma", "ibz", "irreducible"):
            print("        (IBZ reduction will lower the number actually computed, but it can still be heavy.)")
        return True
    return False



# -----------------------------
# K-point scheme recommendations (Gamma vs Monkhorst-Pack)
# -----------------------------
# These short heuristics are based on common best-practices for preserving lattice symmetry
# and robust convergence (especially for low-symmetry cells).
#
# Crystal Structure (from list)          Recommended K-mesh scheme   Why?
#   - Hexagonal and Trigonal P           Gamma Scheme                MP grids are "square-like" and can break 6/3-fold symmetry.
#   - Trigonal R (Rhombohedral)          Gamma Scheme                Γ-centered grids preserve rotational symmetry axes.
#   - Cubic (P, F, I)                    Monkhorst-Pack              Efficient; shifted MP samples the BZ volume well.
#   - Tetragonal (P, I)                  Monkhorst-Pack              Efficient for orthogonal axes.
#   - Orthorhombic (P, C, F, I)          Monkhorst-Pack              Efficient for orthogonal axes.
#   - Monoclinic & Triclinic             Gamma Scheme (safest)        Tilted/low symmetry; Γ-centered grids are robust.
#
# Note:
#   * For slabs (2D + vacuum), Gamma-centered meshes are usually the safest default;
#     we also force nk3=1 in the slab direction.

KPOINT_SCHEME_GUIDE: List[Tuple[str, str, str]] = [
    ("Hexagonal and Trigonal P", "gamma",
     "Standard Monkhorst-Pack grids are square-like; they can break the 6-fold/3-fold rotational symmetry."),
    ("Trigonal R (Rhombohedral)", "gamma",
     "Requires a grid centered at Γ (0,0,0) to preserve the specific rotational symmetry axes."),
    ("Cubic (P, F, I)", "mp",
     "Efficient choice; shifted MP samples the Brillouin zone volume well with fewer points."),
    ("Tetragonal (P, I)", "mp",
     "Efficient for orthogonal axes."),
    ("Orthorhombic (P, C, F, I)", "mp",
     "Efficient for orthogonal axes."),
    ("Monoclinic & Triclinic", "gamma",
     "Low symmetry and tilted axes; Gamma-centered is the safer, robust choice."),
]

_KSCHEME_BY_FAMILY = {fam: (scheme, why) for fam, scheme, why in KPOINT_SCHEME_GUIDE}

def _k_scheme_label(key: str) -> str:
    k = (key or "").strip().lower()
    if k in ("gamma", "ibz-gamma", "ibz"):
        return "Gamma Scheme"
    if k in ("mp", "monkhorst", "monkhorst-pack"):
        return "Monkhorst-Pack Scheme"
    return key

def infer_crystal_family_for_kmesh(geom: QEGeometry) -> Tuple[str, Optional[int]]:
    """Infer a *coarse* crystal family label (for k-point scheme hints).

    Preference order:
      1) use SYSTEM/ibrav if present
      2) else estimate from CELL_PARAMETERS lattice angles (best-effort)

    Returns:
        (family_label, ibrav_int_or_None)
    """
    ib = _geom_get_ibrav_int(geom)
    if ib is not None and int(ib) != 0:
        iba = int(ib)
        abs_ib = abs(iba)
        if abs_ib == 4:
            return "Hexagonal and Trigonal P", iba
        if abs_ib == 5:
            return "Trigonal R (Rhombohedral)", iba
        if abs_ib in (1, 2, 3):
            return "Cubic (P, F, I)", iba
        if abs_ib in (6, 7):
            return "Tetragonal (P, I)", iba
        if abs_ib in (8, 9, 10, 11):
            return "Orthorhombic (P, C, F, I)", iba
        if abs_ib in (12, 13, 14):
            return "Monoclinic & Triclinic", iba

    # Fallback: use lattice vectors if available
    lat = geom_to_lattice_vectors(geom)
    if not lat:
        return "Unknown", ib

    def ang(u: Sequence[float], v: Sequence[float]) -> float:
        nu = _vec_norm(u)
        nv = _vec_norm(v)
        if nu < 1e-12 or nv < 1e-12:
            return 0.0
        c = max(-1.0, min(1.0, _vec_dot(u, v) / (nu * nv)))
        return math.degrees(math.acos(c))

    a1, a2, a3 = lat
    a = _vec_norm(a1); b = _vec_norm(a2); c = _vec_norm(a3)
    alpha = ang(a2, a3)  # between b and c
    beta  = ang(a1, a3)  # between a and c
    gamma = ang(a1, a2)  # between a and b

    def close(x: float, y: float, rtol: float = 0.02) -> bool:
        return abs(x - y) <= rtol * max(abs(x), abs(y), 1.0)

    def ang_close(x: float, target: float, tol_deg: float = 2.0) -> bool:
        return abs(x - target) <= tol_deg

    a_eq_b = close(a, b)
    b_eq_c = close(b, c)
    a_eq_c = close(a, c)

    alpha90 = ang_close(alpha, 90.0)
    beta90  = ang_close(beta, 90.0)
    gamma90 = ang_close(gamma, 90.0)

    # Orthogonal families
    if alpha90 and beta90 and gamma90:
        if a_eq_b and b_eq_c:
            return "Cubic (P, F, I)", ib
        if a_eq_b and not a_eq_c:
            return "Tetragonal (P, I)", ib
        return "Orthorhombic (P, C, F, I)", ib

    # Hexagonal-like (a=b, gamma=120, alpha=beta=90)
    if a_eq_b and alpha90 and beta90 and ang_close(gamma, 120.0, tol_deg=3.0):
        return "Hexagonal and Trigonal P", ib

    # Rhombohedral-like (a=b=c, alpha=beta=gamma != 90)
    if a_eq_b and b_eq_c and close(alpha, beta, rtol=0.02) and close(beta, gamma, rtol=0.02) and not alpha90:
        return "Trigonal R (Rhombohedral)", ib

    # Anything else: treat as low-symmetry for scheme suggestion
    return "Monoclinic & Triclinic", ib

def recommend_kmesh_scheme(geom: QEGeometry, system_kind: str) -> Tuple[str, str, str, Optional[int]]:
    """Return (family_label, recommended_scheme_key, reason, ibrav)."""
    fam, ib = infer_crystal_family_for_kmesh(geom)
    scheme, why = _KSCHEME_BY_FAMILY.get(fam, ("gamma", "Unknown lattice; Gamma-centered is a safe default."))
    # Slabs: prefer Gamma for robustness and because nk3 is forced to 1.
    if (system_kind or "").strip().lower() == "slab":
        scheme = "gamma"
        why = "Slab/2D system: Gamma-centered meshes are the safest default (and nk3 is typically 1)."
    return fam, scheme, why, ib

def kpoints_auto_comment_lines(geom: QEGeometry, cfg: 'WorkflowConfig',
                               mesh: Tuple[int, int, int], shift: Tuple[int, int, int]) -> List[str]:
    """Build comment lines (starting with '!') to insert above a K_POINTS {automatic} line."""
    fam, rec_key, why, ib = recommend_kmesh_scheme(geom, getattr(cfg, "system_kind", "bulk"))
    chosen_key = "mp" if any(int(x) != 0 for x in shift) else "gamma"
    ib_txt = f" (ibrav={ib})" if ib is not None else ""
    lines: List[str] = []
    lines.append("! --- K-POINT MESH NOTE (generated by QE wizard) ---")
    lines.append(f"! Detected crystal family: {fam}{ib_txt}")
    lines.append(f"! Recommended scheme: {_k_scheme_label(rec_key)} — {why}")
    lines.append(f"! This file uses: {_k_scheme_label(chosen_key)} (shift {shift[0]} {shift[1]} {shift[2]})")
    lines.append("! Guide: Hex/Trig(P), Trig(R), Mono/Tri -> Gamma; Cubic/Tetra/Ortho -> Monkhorst-Pack")
    lines.append("! ----------------------------------------------------")
    return lines

def _kshift_from_scheme(scheme: str, mesh: Tuple[int, int, int], system_kind: str) -> Tuple[int, int, int]:
    """
    Map "scheme" -> QE k-point shifts (s1 s2 s3).

    scheme:
      - "mp": Monkhorst-Pack (shifted grid): 1 1 1 (but force 0 where nk=1)
      - "gamma": Gamma-centered: 0 0 0
      - "ibz-gamma": same as gamma, but implies symmetry should remain ON (nosym=.FALSE.)

    For slabs: always force shift_z = 0 when nk3=1.
    """
    scheme = (scheme or "").strip().lower()
    if scheme in ("mp", "monkhorst", "monkhorst-pack", "monkhorst_pack"):
        s = [1 if mesh[i] > 1 else 0 for i in range(3)]
    else:
        s = [0, 0, 0]
    if system_kind == "slab" and mesh[2] == 1:
        s[2] = 0
    return (s[0], s[1], s[2])


def wizard_choose_kmesh(geom: QEGeometry, cfg: 'WorkflowConfig', *, step_label: str,
                        default_mesh: Tuple[int, int, int],
                        default_kspacing: Optional[float] = None,
                        auto: bool = False) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Interactive K-mesh chooser inspired by the VASPKIT menu:
      1) Monkhorst-Pack Scheme
      2) Gamma Scheme
      3) Irreducible K-Points with Gamma Scheme

    Additionally supports k-spacing -> mesh conversion (VASPKIT-style).
    """
    print(hr("="))
    print(f"KPOINTS setup for: {step_label.upper()}")
    print(hr("-"))

    # Menu matches your screenshot wording
    schemes = [
        ("mp", "Monkhorst-Pack Scheme"),
        ("gamma", "Gamma Scheme"),
        ("ibz-gamma", "Irreducible K-Points with Gamma Scheme"),
    ]

        # K-point scheme suggestion (Gamma vs Monkhorst-Pack) based on the structure.
    fam, rec_scheme_key, rec_why, ib = recommend_kmesh_scheme(geom, cfg.system_kind)
    ib_txt = f" (ibrav={ib})" if ib is not None else ""
    print("K-point scheme suggestion (based on your structure):")
    print(f"  Detected: {fam}{ib_txt}")
    print(f"  Recommended: {_k_scheme_label(rec_scheme_key)} — {rec_why}")
    print("General guideline:")
    for fam2, scheme2, why2 in KPOINT_SCHEME_GUIDE:
        print(f"  - {fam2}: {_k_scheme_label(scheme2)} — {why2}")
    print(hr("-"))

    default_scheme_key = rec_scheme_key
    # If we've already chosen a scheme earlier in this run, keep it as default
    prev = getattr(cfg, "_kmesh_scheme_key", None)
    if isinstance(prev, str) and prev in [k for k, _ in schemes]:
        default_scheme_key = prev

    scheme_labels = [lbl for _, lbl in schemes]
    default_idx = [k for k, _ in schemes].index(default_scheme_key)

    choice = choose("K-Mesh Scheme:", scheme_labels, default_idx, auto=auto)
    scheme_key = next((k for k, lbl in schemes if lbl == choice), default_scheme_key)
    setattr(cfg, "_kmesh_scheme_key", scheme_key)

    if scheme_key == "ibz-gamma":
        # In QE, irreducible reduction requires symmetry ON.
        if cfg.nosym:
            print("NOTE: 'Irreducible K-Points' needs symmetry. Setting nosym = .FALSE.")
        cfg.nosym = False

    # Tip box like VASPKIT
    print(hr("-"))
    print("Tip:")
    print("  * Accuracy Levels (k-spacing, in units of 2*pi/Angstrom):")
    print("      Low:    0.06–0.04")
    print("      Medium: 0.04–0.03")
    print("      Fine:   0.02–0.01")
    print("  * 0.03–0.04 is generally precise enough for many materials.")
    print("  * Enter 0 for Gamma-only (1x1x1).")
    print(hr("-"))

    # Default k-spacing depends on step (relax vs scf vs dos)
    if default_kspacing is None:
        if step_label.lower().startswith("relax"):
            default_kspacing = 0.04
        elif "dos" in step_label.lower():
            default_kspacing = 0.02
        else:
            default_kspacing = 0.03

    use_spacing = ask_yes_no("Choose mesh from k-spacing (recommended)?", True, auto=auto)

    mesh: Tuple[int, int, int]
    if use_spacing:
        ksp = ask_float("Input the K-spacing value (2*pi/Angstrom)", default_kspacing, minv=0.0, auto=auto)
        if ksp <= 0:
            mesh = (1, 1, 1) if cfg.system_kind == "bulk" else (1, 1, 1)
        else:
            lat = geom_to_lattice_vectors(geom)
            if not lat:
                print("WARNING: could not infer lattice vectors from CELL_PARAMETERS or ibrav parameters.")
                print("         (For ibrav!=0, ensure required celldm()/A,B,C/cos* are present.)")
                print("         Falling back to manual nk1 nk2 nk3 input.")
                use_spacing = False
            else:
                auto_mesh = kmesh_from_kspacing(lat, ksp, cfg.system_kind)
                if not auto_mesh:
                    print("WARNING: failed to compute mesh from k-spacing. Falling back to manual input.")
                    use_spacing = False
                else:
                    mesh = auto_mesh
                    print(f"Auto mesh from k-spacing={ksp}: nk = {mesh[0]} {mesh[1]} {mesh[2]}  (system={cfg.system_kind})")
                    print(f"Estimated k-point count: {describe_kpoint_count(mesh, cfg.system_kind)}")
                    warned = warn_if_kmesh_too_dense(mesh, cfg.system_kind, scheme_key=scheme_key)
                    accept_default = True if auto else (False if warned else True)
                    # Allow quick adjust
                    if ask_yes_no("Accept this mesh?", accept_default, auto=auto) is False:
                        use_spacing = False
    if not use_spacing:
        s = ask("Enter nk1 nk2 nk3", f"{default_mesh[0]} {default_mesh[1]} {default_mesh[2]}", auto=auto)
        parts = s.split()
        if len(parts) >= 3:
            try:
                mesh = (int(parts[0]), int(parts[1]), int(parts[2]))
            except Exception:
                mesh = default_mesh
        else:
            mesh = default_mesh

        if cfg.system_kind == "slab":
            mesh = (mesh[0], mesh[1], 1)

    # Final safety tweaks
    if cfg.system_kind == "slab":
        mesh = (max(1, mesh[0]), max(1, mesh[1]), 1)
    else:
        mesh = (max(1, mesh[0]), max(1, mesh[1]), max(1, mesh[2]))

    shift = _kshift_from_scheme(scheme_key, mesh, cfg.system_kind)

    print(f"Estimated k-point count: {describe_kpoint_count(mesh, cfg.system_kind)}")
    warn_if_kmesh_too_dense(mesh, cfg.system_kind, scheme_key=scheme_key)

    print(f"Final K_POINTS {{automatic}}: {mesh[0]} {mesh[1]} {mesh[2]}  shift {shift[0]} {shift[1]} {shift[2]}")
    return mesh, shift

# -----------------------------
# Interactive wizards
# -----------------------------


# -----------------------------
# Pseudopotential helpers
# -----------------------------

@dataclass
class PseudoInfo:
    path: Path
    filename: str
    element: str
    pp_type: str = ""
    has_soc: Optional[bool] = None
    suggested_ecutwfc_ry: Optional[float] = None
    suggested_ecutrho_ry: Optional[float] = None
    z_valence: Optional[float] = None
    valence_orbitals: Optional[int] = None  # sum(2*l+1) over valence wavefunctions (PP_PSWFC)


def _infer_element_from_filename(fname: str) -> Optional[str]:
    m = re.match(r"^([A-Z][a-z]?)(?:[^a-zA-Z]|$)", fname)
    return m.group(1) if m else None


def _read_text_maybe_gz(path: Path, max_bytes: int = 200000) -> str:
    try:
        if path.suffix.lower() == ".gz":
            import gzip
            with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
                return f.read(max_bytes)
        return path.read_text(encoding="utf-8", errors="ignore")[:max_bytes]
    except Exception:
        return ""


def _infer_valence_orbitals_from_upf_text(text: str) -> Optional[int]:
    """Infer a 'full valence orbital count' per atom from an UPF file.

    Many GUIs use this as a practical default for nbnd (#bands).

    Strategy (best-effort, robust):
      1) Try to parse the <PP_PSWFC> block (UPF v2) and sum (2*l+1) over each PP_CHI entry
         with occupation > 0 (if occupation is present).
      2) Fallback: parse text-lines inside PP_PSWFC and interpret columns like: label  l  occ ...

    Returns:
      - int orbitals_per_atom, or None if not detected.

    Notes:
      - This is a heuristic. QE's nbnd fundamentally relates to number of KS eigenstates,
        but using the 'full valence orbitals' often gives a safe starting value.
    """
    if not text:
        return None

    tl = text

    # Locate PP_PSWFC block (UPF v2 XML or older text formats)
    m_start = re.search(r"<\s*PP_PSWFC\b[^>]*>", tl, flags=re.IGNORECASE)
    m_end = None
    block = ""
    if m_start:
        m_end = re.search(r"</\s*PP_PSWFC\s*>", tl[m_start.end():], flags=re.IGNORECASE)
        if m_end:
            block = tl[m_start.end(): m_start.end() + m_end.start()]
        else:
            # Some UPFs may omit explicit closing tag in the truncated read; just take a chunk
            block = tl[m_start.end(): m_start.end() + 20000]
    else:
        # Text UPF: PP_PSWFC may appear as a header line
        m2 = re.search(r"^\s*PP_PSWFC\b.*$", tl, flags=re.IGNORECASE | re.MULTILINE)
        if m2:
            # take until next PP_ section marker
            tail = tl[m2.end():]
            m_next = re.search(r"^\s*PP_[A-Z0-9_]+\b.*$", tail, flags=re.IGNORECASE | re.MULTILINE)
            block = tail[: m_next.start()] if m_next else tail[:20000]

    if not block.strip():
        return None

    # 1) XML-like PP_CHI entries
    orbitals = 0
    chi_tags = re.findall(r"<\s*PP_CHI[^>]*>", block, flags=re.IGNORECASE)
    if not chi_tags:
        chi_tags = re.findall(r"<\s*PP_CHI\.[0-9]+[^>]*/\s*>", block, flags=re.IGNORECASE)

    if chi_tags:
        for tag in chi_tags:
            lm = re.search(r"\bl\s*=\s*\"?([0-9]+)\"?", tag, flags=re.IGNORECASE)
            if not lm:
                continue
            try:
                l = int(lm.group(1))
            except Exception:
                continue
            occm = re.search(r"\boccupation\s*=\s*\"?([0-9.]+)\"?", tag, flags=re.IGNORECASE)
            if occm:
                try:
                    occ = float(occm.group(1))
                except Exception:
                    occ = 1.0
                if occ <= 0.0:
                    continue
            orbitals += (2 * l + 1)

        if orbitals > 0:
            return orbitals

    # 2) Fallback: text lines within block
    for ln in block.splitlines():
        s = ln.strip()
        if not s or s.startswith("<") or s.startswith("!") or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        # Often: label  l  occ  ...
        try:
            l = int(parts[1])
        except Exception:
            continue
        # If occupancy column exists and is <= 0, skip
        if len(parts) >= 3:
            try:
                occ = float(parts[2])
                if occ <= 0.0:
                    continue
            except Exception:
                pass
        orbitals += (2 * l + 1)

    return orbitals if orbitals > 0 else None


def scan_pseudopotentials(pseudo_dir: Path) -> List[PseudoInfo]:
    pseudos: List[PseudoInfo] = []
    if not pseudo_dir.exists():
        return pseudos

    patterns = ["*.UPF", "*.upf", "*.UPF.gz", "*.upf.gz"]
    files: List[Path] = []
    for pat in patterns:
        files.extend(sorted(pseudo_dir.glob(pat)))

    for p in files:
        fname = p.name
        elem = _infer_element_from_filename(fname) or ""
        text = _read_text_maybe_gz(p, max_bytes=120000)

        if not elem and text:
            m = re.search(r'element\s*=\s*"([A-Za-z]{1,2})"', text)
            if m:
                elem = m.group(1)
            else:
                m = re.search(r"\bElement\s*[:=]\s*([A-Za-z]{1,2})\b", text)
                if m:
                    elem = m.group(1)

        if not elem:
            continue

        pp_type = ""
        has_soc: Optional[bool] = None
        sug_wfc: Optional[float] = None
        sug_rho: Optional[float] = None
        z_valence: Optional[float] = None

        if text:
            m = re.search(r'pseudo_type\s*=\s*"([A-Za-z0-9_ -]+)"', text)
            if m:
                pp_type = m.group(1).strip()
            else:
                if "ultrasoft" in text.lower():
                    pp_type = "USPP"
                elif "paw" in text.lower():
                    pp_type = "PAW"
                elif "norm-conserving" in text.lower() or "normconserving" in text.lower():
                    pp_type = "NC"

            if re.search(r'has_so\s*=\s*"?T"?', text, flags=re.IGNORECASE) or "spin-orbit" in text.lower():
                has_soc = True
            m = re.search(r'relativistic\s*=\s*"([A-Za-z]+)"', text, flags=re.IGNORECASE)
            if m:
                rel = m.group(1).lower()
                if rel in ("full", "dirac"):
                    has_soc = True
                elif rel in ("scalar", "scalar-relativistic"):
                    has_soc = False

            # Suggested cutoffs (Ry). Many UPFs contain e.g.:
            #   "Suggested minimum cutoff for wavefunctions: 60 Ry"
            #   "Suggested minimum cutoff for charge density: 480 Ry"
            # Some UPF v2 headers also include wfc_cutoff/rho_cutoff attributes.
            def _grab_cutoff(patterns: List[str]) -> Optional[float]:
                for pat in patterns:
                    mm = re.search(pat, text, flags=re.IGNORECASE)
                    if not mm:
                        continue
                    try:
                        val = float(mm.group(1))
                    except Exception:
                        continue
                    unit = "ry"
                    try:
                        if mm.lastindex and mm.lastindex >= 2 and mm.group(2):
                            unit = str(mm.group(2)).strip().lower()
                    except Exception:
                        unit = "ry"
                    if unit in ("ha", "hartree"):
                        val *= 2.0  # 1 Ha = 2 Ry
                    return val
                return None

            sug_wfc = _grab_cutoff([
                r"Suggested\s+(?:minimum\s+)?cutoff\s+for\s+wavefunctions\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
                r"Suggested\s+cutoff\s+for\s+wavefunctions\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
                r"Suggested\s+cutoff\s+for\s+wfc\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
                r"\bwfc_cutoff\s*=\s*\"?([0-9.]+)\"?\s*(Ry|Ha)?",
            ])
            sug_rho = _grab_cutoff([
                r"Suggested\s+(?:minimum\s+)?cutoff\s+for\s+charge\s+density\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
                r"Suggested\s+cutoff\s+for\s+charge\s+density\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
                r"Suggested\s+cutoff\s+for\s+rho\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
                r"\brho_cutoff\s*=\s*\"?([0-9.]+)\"?\s*(Ry|Ha)?",
            ])

        pseudos.append(PseudoInfo(
            path=p,
            filename=fname,
            element=elem,
            pp_type=pp_type,
            has_soc=has_soc,
            suggested_ecutwfc_ry=sug_wfc,
            suggested_ecutrho_ry=sug_rho,
        ))

    return pseudos


def choose_pseudos_for_geometry(geom: QEGeometry, cfg: WorkflowConfig, *, auto: bool = False) -> List[PseudoInfo]:
    """
    Select pseudopotentials present in cfg.pseudo_dir and update ATOMIC_SPECIES.

    Returns the list of selected PseudoInfo (one per element when available).
    """
    pseudo_dir = Path(cfg.pseudo_dir).expanduser()
    species = geom.atomic_species()
    if not species:
        print("No ATOMIC_SPECIES card found; skipping pseudo selection.")
        return []

    pseudos = scan_pseudopotentials(pseudo_dir)
    if not pseudos:
        print(f"No pseudopotential files found in: {pseudo_dir}")
        return []

    by_elem: Dict[str, List[PseudoInfo]] = {}
    for p in pseudos:
        by_elem.setdefault(p.element, []).append(p)

    need_soc = (cfg.magnetism == "noncolin" and cfg.soc)

    selected: List[PseudoInfo] = []
    new_lines: List[str] = []
    for sym, mass, current_pseudo in species:
        cand = by_elem.get(sym, [])
        if not cand:
            print(f"WARNING: no pseudos found for element {sym} in {pseudo_dir}. Keeping: {current_pseudo}")
            new_lines.append(f"{sym}  {mass:.5f}  {current_pseudo}")
            continue

        default_idx = 0
        for i, p in enumerate(cand):
            if p.filename == current_pseudo or str(p.path) == current_pseudo:
                default_idx = i
                break
        if need_soc:
            for i, p in enumerate(cand):
                if p.has_soc is True:
                    default_idx = i
                    break

        if auto or len(cand) == 1:
            sel = cand[default_idx]
        else:
            print(hr("-"))
            print(f"Pseudopotentials for {sym} (SOC needed: {need_soc}):")
            for i, p in enumerate(cand, 1):
                soc_flag = "SOC" if p.has_soc else ("noSOC" if p.has_soc is False else "?")
                cut = ""
                if p.suggested_ecutwfc_ry:
                    if p.suggested_ecutrho_ry:
                        cut = f" (ecutwfc~{p.suggested_ecutwfc_ry} Ry, ecutrho~{p.suggested_ecutrho_ry} Ry)"
                    else:
                        cut = f" (ecutwfc~{p.suggested_ecutwfc_ry} Ry)"
                ptype = f"[{p.pp_type}]" if p.pp_type else ""
                mark = "*" if (i - 1) == default_idx else " "
                print(f" {mark} {i}) {p.filename} {ptype} {soc_flag}{cut}")
            sel_i = ask_int("Select number", default_idx + 1, minv=1, maxv=len(cand), auto=auto)
            sel = cand[sel_i - 1]

        if need_soc and sel.has_soc is False:
            print(f"WARNING: selected pseudo for {sym} does not look fully-relativistic (SOC). Consider a .rel. UPF.")

        selected.append(sel)
        new_lines.append(f"{sym}  {mass:.5f}  {sel.filename}")

    c = geom.get_card("ATOMIC_SPECIES")
    if c:
        c.lines = new_lines

    return selected


def _default_dual_for_pp_type(pp_type: str, filename: str = "") -> float:
    """
    Return a typical ecutrho/ecutwfc ratio ("dual") by pseudopotential type.

    Heuristic defaults (Ry):
      - NC  : ~4
      - USPP: ~8 (often 8–12)
      - PAW : ~8
    """
    s = (pp_type or "").strip().upper()
    fn = filename.lower()
    if not s:
        if "paw" in fn or "kjpaw" in fn:
            s = "PAW"
        elif "uspp" in fn or "ultrasoft" in fn:
            s = "USPP"
        elif "nc" in fn or "norm" in fn:
            s = "NC"
    if s.startswith("NC") or "NORM" in s:
        return 4.0
    if "US" in s or "ULTRASOFT" in s:
        return 8.0
    if "PAW" in s:
        return 8.0
    return 8.0


def parse_pseudo_file(path: Path, *, element_hint: str = "") -> Optional[PseudoInfo]:
    """Parse a single UPF (or UPF.gz) for metadata (type/SOC/suggested cutoffs)."""
    if not path.exists():
        return None
    text = _read_text_maybe_gz(path, max_bytes=120000)
    elem = element_hint or _infer_element_from_filename(path.name) or ""
    if not elem and text:
        m = re.search(r'element\s*=\s*"([A-Za-z]{1,2})"', text)
        if m:
            elem = m.group(1)

    pp_type = ""
    has_soc: Optional[bool] = None
    sug_wfc: Optional[float] = None
    sug_rho: Optional[float] = None
    z_valence: Optional[float] = None

    if text:
        m = re.search(r'pseudo_type\s*=\s*"([A-Za-z0-9_ -]+)"', text)
        if m:
            pp_type = m.group(1).strip()
        else:
            tl = text.lower()
            if "ultrasoft" in tl:
                pp_type = "USPP"
            elif "paw" in tl:
                pp_type = "PAW"
            elif "norm-conserving" in tl or "normconserving" in tl:
                pp_type = "NC"

        if re.search(r'has_so\s*=\s*"?T"?', text, flags=re.IGNORECASE) or "spin-orbit" in text.lower():
            has_soc = True
        m = re.search(r'relativistic\s*=\s*"([A-Za-z]+)"', text, flags=re.IGNORECASE)
        if m:
            rel = m.group(1).lower()
            if rel in ("full", "dirac"):
                has_soc = True
            elif rel in ("scalar", "scalar-relativistic"):
                has_soc = False

        # Suggested cutoffs (Ry) — same patterns used in scan_pseudopotentials()
        def _grab_cutoff(patterns: List[str]) -> Optional[float]:
            for pat in patterns:
                mm = re.search(pat, text, flags=re.IGNORECASE)
                if not mm:
                    continue
                try:
                    val = float(mm.group(1))
                except Exception:
                    continue
                unit = "ry"
                try:
                    if mm.lastindex and mm.lastindex >= 2 and mm.group(2):
                        unit = str(mm.group(2)).strip().lower()
                except Exception:
                    unit = "ry"
                if unit in ("ha", "hartree"):
                    val *= 2.0
                return val
            return None

        sug_wfc = _grab_cutoff([
            r"Suggested\s+(?:minimum\s+)?cutoff\s+for\s+wavefunctions\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
            r"Suggested\s+cutoff\s+for\s+wavefunctions\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
            r"Suggested\s+cutoff\s+for\s+wfc\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
            r"\bwfc_cutoff\s*=\s*\"?([0-9.]+)\"?\s*(Ry|Ha)?",
        ])
        sug_rho = _grab_cutoff([
            r"Suggested\s+(?:minimum\s+)?cutoff\s+for\s+charge\s+density\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
            r"Suggested\s+cutoff\s+for\s+charge\s+density\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
            r"Suggested\s+cutoff\s+for\s+rho\s*[:=]\s*([0-9.]+)\s*(Ry|Ha)?",
            r"\brho_cutoff\s*=\s*\"?([0-9.]+)\"?\s*(Ry|Ha)?",
        ])


    # Valence electrons (z_valence) for estimating total electrons / nbnd.
    # Common in UPF v2 header as: z_valence="13.0"
    # Many UPFs store it in scientific notation, e.g. z_valence="1.500000000000E+01".
    if text and z_valence is None:
        _float_re = r"[-+]?\d*\.?\d+(?:[eEdD][-+]?\d+)?"
        m = re.search(rf'\bz_valence\s*=\s*["\']?({_float_re})', text, flags=re.IGNORECASE)
        if m:
            try:
                z_valence = float(m.group(1).replace("D", "e").replace("d", "e"))
            except Exception:
                z_valence = None
        if z_valence is None:
            m = re.search(rf'Z\s*valence\s*=\s*({_float_re})', text, flags=re.IGNORECASE)
            if m:
                try:
                    z_valence = float(m.group(1).replace("D", "e").replace("d", "e"))
                except Exception:
                    z_valence = None

    return PseudoInfo(
        path=path,
        filename=path.name,
        element=elem or element_hint or "",
        pp_type=pp_type,
        has_soc=has_soc,
        suggested_ecutwfc_ry=sug_wfc,
        suggested_ecutrho_ry=sug_rho,
        z_valence=z_valence,
        valence_orbitals=_infer_valence_orbitals_from_upf_text(text) if text else None,
    )


def pseudo_infos_from_atomic_species(geom: QEGeometry, cfg: WorkflowConfig) -> List[PseudoInfo]:
    """Parse UPFs referenced in ATOMIC_SPECIES and return their PseudoInfo."""
    pseudo_dir = Path(cfg.pseudo_dir).expanduser()
    infos: List[PseudoInfo] = []
    for sym, mass, pseudo_name in geom.atomic_species():
        p = Path(str(pseudo_name).strip())
        if not p.is_absolute():
            p = pseudo_dir / p
        info = parse_pseudo_file(p, element_hint=sym)
        if info:
            infos.append(info)
    return infos


def recommend_cutoffs_from_pseudos(pinfos: List[PseudoInfo]) -> Tuple[Optional[float], Optional[float], float]:
    """
    Compute recommended (ecutwfc, ecutrho, dual) from a list of PseudoInfo.
    - ecutwfc: max suggested ecutwfc across species (if available)
    - ecutrho: max suggested ecutrho across species (if available) or dual*ecutwfc
    - dual: typical ecutrho/ecutwfc ratio (max across pseudo types present)
    """
    if not pinfos:
        return None, None, 8.0

    dual = max(_default_dual_for_pp_type(p.pp_type, p.filename) for p in pinfos)

    wfc_vals = [p.suggested_ecutwfc_ry for p in pinfos if p.suggested_ecutwfc_ry]
    rho_vals = [p.suggested_ecutrho_ry for p in pinfos if p.suggested_ecutrho_ry]

    rec_wfc = max(wfc_vals) if wfc_vals else None
    rec_rho = max(rho_vals) if rho_vals else None

    if rec_wfc and not rec_rho:
        rec_rho = dual * rec_wfc

    if rec_wfc and rec_rho:
        dual = max(dual, float(rec_rho) / float(rec_wfc))

    return rec_wfc, rec_rho, dual


def prompt_cutoffs_interactive(cfg: WorkflowConfig, geom: QEGeometry, *, auto: bool = False) -> None:
    """
    Ask the user for ecutwfc/ecutrho, showing recommendations from selected pseudopotentials
    and from pseudopotential type (NC/USPP/PAW).
    """
    pinfos = pseudo_infos_from_atomic_species(geom, cfg)

    print(hr("-"))
    print("Plane-wave cutoffs (ecutwfc/ecutrho)")

    if pinfos:
        # Show per-species metadata
        for p in pinfos:
            ptype = p.pp_type or ("PAW" if "paw" in p.filename.lower() else "")
            rec = []
            if p.suggested_ecutwfc_ry:
                rec.append(f"ecutwfc~{p.suggested_ecutwfc_ry} Ry")
            if p.suggested_ecutrho_ry:
                rec.append(f"ecutrho~{p.suggested_ecutrho_ry} Ry")
            rec_s = (", ".join(rec)) if rec else "no cutoff hint in UPF header"
            print(f"  {p.element}: {p.filename} [{ptype or '?'}] → {rec_s}")

        rec_wfc, rec_rho, dual = recommend_cutoffs_from_pseudos(pinfos)

        print(hr("."))
        if rec_wfc:
            if rec_rho:
                print(f"Recommended from UPF headers (max over species): ecutwfc={rec_wfc:g} Ry, ecutrho={rec_rho:g} Ry (dual≈{float(rec_rho)/float(rec_wfc):.1f})")
            else:
                print(f"Recommended from UPF headers (max over species): ecutwfc={rec_wfc:g} Ry")
        else:
            print("No suggested ecutwfc found in UPF headers. We'll fall back to type-based dual heuristics and your defaults.")

        print("Type-based guide (heuristic):")
        print("  NC   : ecutrho ≈ 4 × ecutwfc")
        print("  USPP : ecutrho ≈ 8–12 × ecutwfc (8 is a common starting point)")
        print("  PAW  : ecutrho ≈ 8 × ecutwfc")
        print(f"Using dual≈{dual:g} as a starting point for defaults.")

        default_wfc = float(rec_wfc) if rec_wfc else float(cfg.ecutwfc)
        if ask_yes_no("Set/override cutoffs now?", default=True, auto=auto):
            cfg.ecutwfc = ask_float("ecutwfc (Ry)", default_wfc, minv=1.0, auto=auto)

            # Default ecutrho: use suggested rho if present; otherwise dual*ecutwfc
            if rec_rho:
                default_rho = max(float(rec_rho), dual * float(cfg.ecutwfc))
            else:
                default_rho = max(float(cfg.ecutrho), dual * float(cfg.ecutwfc))
            cfg.ecutrho = ask_float("ecutrho (Ry)", default_rho, minv=float(cfg.ecutwfc), auto=auto)

            try:
                print(f"Using ecutwfc={cfg.ecutwfc:g} Ry  ecutrho={cfg.ecutrho:g} Ry  (dual≈{float(cfg.ecutrho)/float(cfg.ecutwfc):.1f})")
            except Exception:
                print(f"Using ecutwfc={cfg.ecutwfc} Ry  ecutrho={cfg.ecutrho} Ry")
    else:
        print("No pseudopotential metadata found (could not read UPF files).")
        print("You can still set cutoffs manually.")
        if ask_yes_no("Set/override cutoffs now?", default=True, auto=auto):
            cfg.ecutwfc = ask_float("ecutwfc (Ry)", float(cfg.ecutwfc), minv=1.0, auto=auto)
            cfg.ecutrho = ask_float("ecutrho (Ry)", float(cfg.ecutrho), minv=float(cfg.ecutwfc), auto=auto)
            print(f"Using ecutwfc={cfg.ecutwfc:g} Ry  ecutrho={cfg.ecutrho:g} Ry")
# -----------------------------
# nbnd helpers (estimate minimum bands from UPF valence electrons)
# -----------------------------

def _to_float_safe(x: Any) -> Optional[float]:
    try:
        s = str(x).strip().strip(",")
        if not s:
            return None
        # Fortran uses d/D for exponents sometimes
        s = s.replace("D", "e").replace("d", "e")
        return float(s)
    except Exception:
        return None


def count_atoms_by_symbol(geom: QEGeometry) -> Dict[str, int]:
    """Count atoms per element symbol from ATOMIC_POSITIONS card."""
    counts: Dict[str, int] = {}
    c = geom.get_card("ATOMIC_POSITIONS")
    if not c:
        return counts
    for ln in c.lines:
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("!"):
            continue
        parts = s.split()
        if not parts:
            continue
        sym = parts[0]
        # Strip possible position flags like 'Fe1'? (keep as-is if present)
        counts[sym] = counts.get(sym, 0) + 1
    return counts


def estimate_valence_electrons_from_upf(geom: QEGeometry, cfg: WorkflowConfig) -> Tuple[Optional[float], List[str]]:
    """Estimate total (valence) electrons from UPF z_valence and ATOMIC_POSITIONS.

    Returns: (nelec_effective, missing_species)

    Notes:
      - Uses z_valence parsed from the chosen UPF files.
      - Applies tot_charge (if present in &SYSTEM) as: nelec_eff = nelec - tot_charge
        (positive tot_charge means fewer electrons).
    """
    pinfos = pseudo_infos_from_atomic_species(geom, cfg)
    counts = count_atoms_by_symbol(geom)

    zmap: Dict[str, float] = {}
    for p in pinfos:
        if p.element and (p.z_valence is not None):
            zmap[p.element] = float(p.z_valence)

    missing = [sym for sym in counts.keys() if sym not in zmap]
    if missing:
        return None, missing

    nelec = 0.0
    for sym, n in counts.items():
        nelec += float(n) * float(zmap[sym])

    # Apply tot_charge if present
    tot_charge = 0.0
    sys_nl = geom.namelists.get("SYSTEM", {})
    if isinstance(sys_nl, dict) and "tot_charge" in sys_nl:
        tc = _to_float_safe(sys_nl.get("tot_charge"))
        if tc is not None:
            tot_charge = tc

    nelec_eff = nelec - tot_charge
    return nelec_eff, []

def estimate_valence_orbitals_from_upf(geom: QEGeometry, cfg: WorkflowConfig) -> Tuple[Optional[int], List[str]]:
    """Estimate a 'full valence orbital' count from UPF PP_PSWFC blocks.

    Returns: (n_orbitals_total, missing_species)

    This is a heuristic used by some GUIs to choose a safe default for nbnd.
    """
    pinfos = pseudo_infos_from_atomic_species(geom, cfg)
    counts = count_atoms_by_symbol(geom)

    omap: Dict[str, int] = {}
    for p in pinfos:
        if p.element and (p.valence_orbitals is not None):
            try:
                omap[p.element] = int(p.valence_orbitals)
            except Exception:
                continue

    missing = [sym for sym in counts.keys() if sym not in omap]
    if missing:
        return None, missing

    total = 0
    for sym, n in counts.items():
        total += int(n) * int(omap[sym])

    return total, []



def suggest_nbnd_from_nelec(nelec_eff: float, *, noncolin: bool, need_empty: bool, extra_frac: float = 0.20, extra_min: int = 4) -> Tuple[int, int, int]:
    """Return (occupied_bands_min, extra_bands, nbnd_recommended).

    Notes:
      - Collinear (non-SOC): occupied bands ~ nelec/2
      - Noncollinear/SOC   : occupied bands ~ nelec
      - If you want empty states (metals, DOS/bands, or conduction bands),
        use: extra = max(extra_min, ceil(extra_frac * occupied))

    Parameters
    ----------
    nelec_eff:
        Effective valence electron count (from UPF z_valence, minus tot_charge).
    noncolin:
        If True, estimate occupied bands for noncollinear/SOC mode.
    need_empty:
        If True, add empty bands according to extra_frac/extra_min.
    extra_frac:
        Fraction of occupied bands to add as empty bands (e.g., 0.20 or 0.30).
    extra_min:
        Minimum number of empty bands to add.
    """
    if nelec_eff <= 0:
        occ = 1
    else:
        occ = int(math.ceil(nelec_eff if noncolin else (nelec_eff / 2.0)))

    extra = 0
    if need_empty:
        extra = max(int(extra_min), int(math.ceil(float(extra_frac) * float(occ))))
    return occ, extra, occ + extra


def prompt_nbnd_interactive(cfg: WorkflowConfig, geom: QEGeometry, *, is_metal: bool, auto: bool = False) -> None:
    """Prompt for nbnd with a recommendation computed from UPF metadata.

    We provide two independent estimates:
      1) Electron-based (from UPF z_valence):
           - collinear/non-SOC: nbnd_min ~ ceil(nelec/2)
           - noncollinear/SOC : nbnd_min ~ ceil(nelec)
      2) Orbital-based heuristic (from UPF PP_PSWFC):
           - nbnd ~ total 'full valence orbitals' (sum(2*l+1) over valence wfcs) × atoms

    The wizard will show both estimates and let you choose the default strategy (electron-based recommended is the default).
    """
    print(hr("-"))
    print("Bands / empty states (nbnd)")

    # Electron-based estimate (z_valence)
    nelec_eff, missing_e = estimate_valence_electrons_from_upf(geom, cfg)

    # Orbital-based estimate (PP_PSWFC heuristic)
    norb_total, missing_o = estimate_valence_orbitals_from_upf(geom, cfg)

    if nelec_eff is None and norb_total is None:
        missing = sorted(set(missing_e + missing_o)) if (missing_e or missing_o) else []
        print("Could not estimate nbnd from UPF files for:", ", ".join(missing) if missing else "(unknown)")
        print("Tip: ensure ATOMIC_SPECIES points to valid UPF files under pseudo_dir.")
        if ask_yes_no("Set nbnd manually?", default=False, auto=auto):
            cfg.nbnd = ask_int("nbnd (number of bands)", default=int(cfg.nbnd or 0) or 0, minv=1, auto=auto)
        else:
            cfg.nbnd = None
        return

    # Compute electron-based suggestions if available
    occ_col = occ_nc = 1
    rec_col = rec_nc = 1

    need_unocc_for_workflow = bool(cfg.do_dos or cfg.do_bands)

    # Decide how many empty bands to recommend.
    # - Metals: QE commonly suggests +max(4, 20% of occupied)
    # - DOS/BANDS: you often want *more* empty states to see conduction bands
    #              (default here: +max(8, 30% of occupied))
    if is_metal:
        need_empty = True
        extra_frac = 0.20
        extra_min = 4
    elif need_unocc_for_workflow:
        need_empty = True
        extra_frac = 0.30
        extra_min = 8
    else:
        need_empty = False
        extra_frac = 0.0
        extra_min = 0

    if nelec_eff is not None:
        occ_col, extra_col, rec_col = suggest_nbnd_from_nelec(
            nelec_eff, noncolin=False, need_empty=need_empty, extra_frac=extra_frac, extra_min=extra_min
        )
        occ_nc, extra_nc, rec_nc = suggest_nbnd_from_nelec(
            nelec_eff, noncolin=True, need_empty=need_empty, extra_frac=extra_frac, extra_min=extra_min
        )

        print(f"Estimated valence electrons (from UPF z_valence, minus tot_charge): nelec ≈ {nelec_eff:.3f}")
        print("Minimum occupied bands estimate:")
        print(f"  Non-SOC / collinear   : ceil(nelec/2) ≈ {occ_col}")
        print(f"  SOC / noncollinear(*) : ceil(nelec)   ≈ {occ_nc}")

        if is_metal:
            print("Metallic rule-of-thumb: add max(4, 20% of occupied) empty bands")
            print(f"  Recommended nbnd (collinear)   : {occ_col} + {extra_col} = {rec_col}")
            print(f"  Recommended nbnd (noncollinear): {occ_nc} + {extra_nc} = {rec_nc}")
        elif need_unocc_for_workflow:
            print("DOS/BANDS selected: adding empty bands ≈ max(8, 30% of occupied) as a practical default")
            print(f"  Recommended nbnd (collinear)   : {occ_col} + {extra_col} = {rec_col}")
            print(f"  Recommended nbnd (noncollinear): {occ_nc} + {extra_nc} = {rec_nc}")
        else:
            print(f"  Recommended nbnd (collinear)   : {rec_col} (occupied only)")
            print(f"  Recommended nbnd (noncollinear): {rec_nc} (occupied only)")

        print("(*) QE uses spinor wavefunctions in noncollinear/SOC mode; the occupied-band count is ~nelec (not nelec/2).")
    else:
        print("Note: could not read z_valence from UPFs; skipping electron-based nbnd estimate.")

    # Orbital-based heuristic (GUI-like)
    if norb_total is not None:
        print(hr("."))
        print(f"Estimated 'full valence orbitals' from UPF PP_PSWFC: norb_total ≈ {norb_total}")
        print("GUI-like default: many workflows set nbnd ≈ (full valence orbitals) to include enough states.")

    # Pick a default based on current magnetism/SOC settings
    current_noncolin = (cfg.magnetism == "noncolin")
    rec_default = rec_nc if current_noncolin else rec_col
    min_allowed = occ_nc if current_noncolin else occ_col
    base_default = int(rec_default)

    # If we have the PP_PSWFC orbital-based heuristic, let the user decide how to use it.
    # (You said you don't want a fixed default like "45" for every material.)
    if norb_total is not None:
        print(hr("."))
        print("nbnd default strategy (computed from your pseudos/structure):")
        print(f"  1) Electron-based recommended (default): {int(rec_default)}")
        print(f"  2) GUI-like 'full valence orbitals' (PP_PSWFC): {int(norb_total)}")
        print(f"  3) Max(1,2) (safest): {max(int(rec_default), int(norb_total))}")
        strat = ask_int("Select 1-3", 1, minv=1, maxv=3, auto=auto)
        if strat == 2:
            base_default = int(norb_total)
        elif strat == 3:
            base_default = max(int(rec_default), int(norb_total))
        else:
            base_default = int(rec_default)

    # Never allow nbnd below the occupied minimum
    base_default = max(int(base_default), int(min_allowed))

    if ask_yes_no("Write nbnd explicitly in pw.x inputs?", default=True, auto=auto):
        cfg.nbnd = ask_int("nbnd (number of bands)", default=int(base_default), minv=int(min_allowed), auto=auto)
    else:
        cfg.nbnd = None







def wizard_main(geom_path: Path, out_dir: Path, docs: QEDocs, options_db: Dict[str, Any], presets: Optional[List['QEPreset']] = None, auto: bool = False) -> None:
    geom = parse_structure_file(geom_path)
    cfg = build_default_config_from_geom(geom)

    species = [s[0] for s in geom.atomic_species()]

    print(hr("="))
    print("Quantum ESPRESSO input workflow wizard (pw.x + postproc + optional extras)")
    print(hr("="))
    print(f"Geometry file: {geom_path}")
    print(f"Detected: nat={geom.nat()}  ntyp={geom.ntyp()}  species={species}")
    print(hr("-"))

    # -----------------------------
    # Basic paths / labels
    # -----------------------------
    cfg.prefix = ask("SYSTEM prefix (QE 'prefix')", cfg.prefix, auto=auto).strip() or cfg.prefix
    cfg.file_base = ask("Base filename for input/output files (e.g. 'espresso')", cfg.file_base, auto=auto).strip() or cfg.file_base
    cfg.outdir = ask("QE scratch outdir (must be same across steps)", cfg.outdir, auto=auto)
    cfg.pseudo_dir = ask("pseudo_dir", cfg.pseudo_dir, auto=auto)

    # Optional: interactively pick pseudopotentials present in pseudo_dir
    if ask_yes_no("Select pseudopotentials from pseudo_dir now?", default=True, auto=auto):
        choose_pseudos_for_geometry(geom, cfg, auto=auto)
    # Plane-wave cutoffs (ecutwfc/ecutrho): ask with recommendations from chosen UPFs
    prompt_cutoffs_interactive(cfg, geom, auto=auto)


    # -----------------------------
    # System kind
    # -----------------------------
    cfg.system_kind = choose("System kind:", ["bulk", "slab"], 0 if cfg.system_kind == "bulk" else 1, auto=auto)

    # Keep dependent defaults consistent with the chosen system kind.
    # (Avoid stale slab-like defaults if the initial heuristic guessed wrong.)
    if cfg.system_kind == "bulk":
        # k-mesh: ensure kz is not accidentally 1
        if cfg.k_relax[2] == 1:
            cfg.k_relax = (cfg.k_relax[0], cfg.k_relax[1], max(2, cfg.k_relax[0]))
        if cfg.k_scf[2] == 1:
            cfg.k_scf = (cfg.k_scf[0], cfg.k_scf[1], max(2, cfg.k_scf[0]))
        if cfg.k_dos[2] == 1:
            cfg.k_dos = (cfg.k_dos[0], cfg.k_dos[1], max(2, cfg.k_dos[0]))
        # cell_dofree: bulk default is "all"
        if cfg.cell_dofree and cfg.cell_dofree.lower().startswith("2d"):
            cfg.cell_dofree = "all"
    else:
        # slab: kz should be 1
        if cfg.k_relax[2] != 1:
            cfg.k_relax = (cfg.k_relax[0], cfg.k_relax[1], 1)
        if cfg.k_scf[2] != 1:
            cfg.k_scf = (cfg.k_scf[0], cfg.k_scf[1], 1)
        if cfg.k_dos[2] != 1:
            cfg.k_dos = (cfg.k_dos[0], cfg.k_dos[1], 1)
        # vc-relax slab default is "2Dxy"
        if not cfg.cell_dofree:
            cfg.cell_dofree = "2Dxy"


    # -----------------------------
    # What to generate
    # -----------------------------
    print(hr("-"))
    print("Workflow steps to generate:")
    preset_menu = [
        "Relax only (structure optimization)",
        "Relax + SCF (optimize then static)",
        "SCF only (static)",
        "SCF + DOS/PDOS",
        "SCF + Bands",
        "SCF + DOS + Bands",
        "Relax + SCF + DOS + Bands (full)",
        "Custom (choose each step)"
    ]
    sel = choose("Select a workflow preset:", preset_menu, 6, auto=auto)

    # Map preset selection to enabled steps (avoid ambiguous prefix matching).
    # NOTE: we use the preset index instead of `startswith()` because some presets
    # share prefixes (e.g. "Relax + SCF ..." vs "Relax + SCF + DOS + Bands ..."),
    # which previously caused DOS/Bands files to not be generated even when selected.
    preset_idx = preset_menu.index(sel) if sel in preset_menu else -1

    if preset_idx == 0:  # Relax only (structure optimization)
        cfg.do_relax, cfg.do_scf, cfg.do_dos, cfg.do_bands = True, False, False, False
    elif preset_idx == 1:  # Relax + SCF
        cfg.do_relax, cfg.do_scf, cfg.do_dos, cfg.do_bands = True, True, False, False
    elif preset_idx == 2:  # SCF only (static)
        cfg.do_relax, cfg.do_scf, cfg.do_dos, cfg.do_bands = False, True, False, False
    elif preset_idx == 3:  # SCF + DOS/PDOS
        cfg.do_relax, cfg.do_scf, cfg.do_dos, cfg.do_bands = False, True, True, False
    elif preset_idx == 4:  # SCF + Bands
        cfg.do_relax, cfg.do_scf, cfg.do_dos, cfg.do_bands = False, True, False, True
    elif preset_idx == 5:  # SCF + DOS + Bands
        cfg.do_relax, cfg.do_scf, cfg.do_dos, cfg.do_bands = False, True, True, True
    elif preset_idx == 6:  # Relax + SCF + DOS + Bands (full)
        cfg.do_relax, cfg.do_scf, cfg.do_dos, cfg.do_bands = True, True, True, True
    else:
        print("Custom selection (enable each step):")
        cfg.do_relax = ask_yes_no("Generate relax/vc-relax step (pw.x)?", True, auto=auto)
        cfg.do_scf = ask_yes_no("Generate SCF step (pw.x)?", True, auto=auto)
        cfg.do_dos = ask_yes_no("Generate DOS/PDOS workflow (pw.x nscf + dos.x + projwfc.x)?", True, auto=auto)
        cfg.do_bands = ask_yes_no("Generate band structure workflow (pw.x bands + bands.x)?", True, auto=auto)
    print(f"Enabled steps: relax={cfg.do_relax}  scf={cfg.do_scf}  dos={cfg.do_dos}  bands={cfg.do_bands}")

    print(hr("-"))
    print("Optional advanced workflows (templates):")
    cfg.do_phonon_gamma = ask_yes_no("Phonons at Γ (ph.x + dynmat.x template)?", False, auto=auto)
    cfg.do_phonon_disp = ask_yes_no("Phonon dispersion (ph.x ldisp + q2r.x + matdyn.x templates)?", False, auto=auto)
    cfg.do_tddft = ask_yes_no("turboTDDFT templates (turbo_lanczos/turbo_spectrum)?", False, auto=auto)
    cfg.do_xspectra = ask_yes_no("XSpectra template (XANES/EXAFS)?", False, auto=auto)
    cfg.do_gipaw = ask_yes_no("GIPAW template (NMR/EFG/...)?", False, auto=auto)
    cfg.do_neb = ask_yes_no("NEB template (neb.x)?", False, auto=auto)
    cfg.do_md = ask_yes_no("MD template (pw.x calculation='md')?", False, auto=auto)

    # Ensure SCF exists when optional workflows need it
    needs_scf = cfg.do_phonon_gamma or cfg.do_phonon_disp or cfg.do_tddft or cfg.do_xspectra or cfg.do_gipaw
    if needs_scf and not cfg.do_scf:
        print("NOTE: You enabled workflows that usually need an SCF wavefunction.")
        cfg.do_scf = ask_yes_no("Enable SCF step automatically?", True, auto=auto)

    # -----------------------------
    # Presets (optional)
    # -----------------------------
    presets = presets or []
    if presets:
        print(hr("-"))
        print(f"Loaded {len(presets)} preset(s). You can apply one as a baseline (you can still edit later).")
        if ask_yes_no("Apply a preset now?", default=False, auto=auto):
            menu = ["<none>"] + [p.name for p in presets]
            sel = choose("Select preset:", menu, 0, auto=auto)
            if sel != "<none>":
                preset = next((p for p in presets if p.name == sel), None)
                if preset:
                    apply_qe_preset(cfg, preset, auto=auto)

    # -----------------------------
    # Relaxation settings (if requested)
    # -----------------------------
    if cfg.do_relax:
        # Select relax kind first (bulk/slab), then shared ionic/cell settings.
        if cfg.system_kind == "slab":
            cfg.relax_kind = choose(
                "Relaxation for slab:",
                ["relax (ions only)", "vc-relax (cell+ions)"],
                0, auto=auto
            )
            cfg.relax_kind = "relax" if cfg.relax_kind.startswith("relax") else "vc-relax"
        else:
            cfg.relax_kind = choose(
                "Relaxation type:",
                ["vc-relax (cell+ions)", "relax (ions only)"],
                0, auto=auto
            )
            cfg.relax_kind = "vc-relax" if cfg.relax_kind.startswith("vc-relax") else "relax"

        cfg.ion_dynamics = choose("ion_dynamics:", ["bfgs", "damp", "verlet"], 0, auto=auto)
        cfg.forc_conv_thr = ask_float("forc_conv_thr (Ry/Bohr)", cfg.forc_conv_thr, minv=1e-6, auto=auto)
        cfg.nstep = ask_int("nstep (max ionic steps)", cfg.nstep, minv=1, auto=auto)

        if cfg.relax_kind == "vc-relax":
            cfg.cell_dynamics = choose("cell_dynamics:", ["bfgs", "damp-pr", "damp-w"], 0, auto=auto)
            cfg.press_kbar = ask_float("External pressure (kbar) for vc-relax", cfg.press_kbar, auto=auto)
            cfg.press_conv_thr = ask_float("press_conv_thr (kbar)", cfg.press_conv_thr, minv=0.0, auto=auto)

            # cell_dofree: show the *full* set of known options.
            # Prefer the offline qe_options_db.json (options_db), and only try docs if DB is missing.
            cell_opts: Dict[str, str] = dict(CELL_DOFREE_FALLBACK)
            dbv = _qe_lookup_db_var(options_db, "pw.x", "cell_dofree")
            db_opts: Dict[str, str] = {}
            if dbv and isinstance(dbv.get("options"), dict):
                db_opts = {str(k): str(v) for k, v in (dbv.get("options") or {}).items()}
                cell_opts.update(db_opts)

            if not db_opts:
                try:
                    doc_opts = docs.get_options("pw.x", "cell_dofree")
                    if doc_opts:
                        cell_opts.update({str(k): str(v) for k, v in doc_opts.items()})
                except Exception:
                    pass

            preferred = [
                # bulk-ish first
                "all", "ibrav",
                "a", "b", "c",
                "fixa", "fixb", "fixc",
                "x", "y", "z",
                "xy", "xz", "yz", "xyz",
                "shape", "volume",
                # slab-ish
                "2Dxy", "2Dshape",
                "epitaxial_ab", "epitaxial_ac", "epitaxial_bc",
            ]
            ordered: List[str] = []
            for k in preferred:
                if k in cell_opts and k not in ordered:
                    ordered.append(k)
            for k in sorted(cell_opts.keys(), key=lambda s: s.lower()):
                if k not in ordered:
                    ordered.append(k)

            menu = ["<default>"] + ordered
            descs = ["Do not set (QE default: \"all\")"] + [cell_opts.get(k, "") for k in ordered]

            # Recommended default: if cfg already has a value, use it; otherwise choose a sensible kind-based default.
            default_val = cfg.cell_dofree if (cfg.cell_dofree and cfg.cell_dofree in menu) else ("2Dxy" if cfg.system_kind == "slab" else "all")
            default_index = menu.index(default_val) if default_val in menu else 0

            choice = choose("cell_dofree (vc-relax only):", menu, default_index, auto=auto, descriptions=descs)
            cfg.cell_dofree = None if choice == "<default>" else choice

        # KPOINTS mesh for relax / vc-relax
        cfg.k_relax, cfg.k_shift_relax = wizard_choose_kmesh(
            geom, cfg,
            step_label="relax",
            default_mesh=cfg.k_relax,
            default_kspacing=0.04,
            auto=auto,
        )

# Slab helpers: assume_isolated + external field
    # -----------------------------
    if cfg.system_kind == "slab":
        # assume_isolated options from docs if possible
        ai_default = cfg.assume_isolated or "none"
        try:
            ai_opts = docs.get_options("pw.x", "assume_isolated")
        except Exception:
            ai_opts = {}
        if ai_opts:
            # Prefer a stable ordering: common values first
            ai_keys = list(ai_opts.keys())
            # normalize to unique list (docs sometimes include duplicates)
            seen = set()
            ai_values: List[str] = []
            for k in ai_keys:
                kk = k.strip("'\"")
                if kk.lower() in seen:
                    continue
                seen.add(kk.lower())
                ai_values.append(kk)
            ai_desc = [ai_opts.get(k, "") for k in ai_keys[:len(ai_values)]]
            # Map descriptions by value
            desc_map = {k.strip("'\"").lower(): v for k, v in ai_opts.items()}
            ai_desc2 = [desc_map.get(v.lower(), "") for v in ai_values]
            def_idx = 0
            for i, v in enumerate(ai_values):
                if v.lower() == ai_default.lower():
                    def_idx = i
                    break
            cfg.assume_isolated = choose("assume_isolated:", ai_values, def_idx, auto=auto, descriptions=ai_desc2)
        else:
            cfg.assume_isolated = choose("assume_isolated:", ["none", "2D", "esm", "martyna-tuckerman"], 0, auto=auto)

        cfg.tefield = ask_yes_no("Apply external sawtooth electric field (tefield)?", False, auto=auto)
        if cfg.tefield:
            cfg.dipfield = ask_yes_no("Apply dipole correction (dipfield)?", True, auto=auto)
            cfg.edir = ask_int("edir (1=x, 2=y, 3=z)", cfg.edir, minv=1, maxv=3, auto=auto)
            cfg.eamp = ask_float("eamp (a.u.)", cfg.eamp or 0.0, auto=auto)
            cfg.eopreg = ask_float("eopreg (a.u.)", cfg.eopreg or 0.0, auto=auto)

    # -----------------------------
    # DFT+U wizard (classic)
    # -----------------------------
    cfg.use_dftu = ask_yes_no("Enable DFT+U (lda_plus_u)?", False, auto=auto)
    if cfg.use_dftu:
        try:
            kind_opts = docs.get_options("pw.x", "lda_plus_u_kind")
        except Exception:
            kind_opts = {}
        if kind_opts:
            keys = sorted(kind_opts.keys(), key=lambda x: int(re.sub(r"[^0-9]", "", x) or "0"))
            descs = [kind_opts[k] for k in keys]
            choice = choose("lda_plus_u_kind:", keys, 0, auto=auto, descriptions=descs)
            try:
                cfg.lda_plus_u_kind = int(choice)
            except Exception:
                cfg.lda_plus_u_kind = 1
        else:
            cfg.lda_plus_u_kind = ask_int("lda_plus_u_kind", cfg.lda_plus_u_kind, minv=0, auto=auto)

        print("Enter Hubbard U values per element (blank or 0 => skip).")
        for sym in species:
            u = ask_float(f"Hubbard_U for {sym}", cfg.hubbard_u.get(sym, 0.0), auto=auto)
            if abs(u) > 1e-12:
                cfg.hubbard_u[sym] = u
        if ask_yes_no("Set Hubbard_J0 values too?", False, auto=auto):
            for sym in species:
                j0 = ask_float(f"Hubbard_J0 for {sym}", cfg.hubbard_j0.get(sym, 0.0), auto=auto)
                if abs(j0) > 1e-12:
                    cfg.hubbard_j0[sym] = j0

    # -----------------------------
    # Magnetism and SOC
    # -----------------------------
    cfg.magnetism = choose("Magnetism:", ["nonmag", "collinear", "noncolin"], 0, auto=auto)
    if cfg.magnetism in ("collinear", "noncolin"):
        print("Starting magnetizations (per atomic species):")
        for sym in species:
            m0 = cfg.starting_magnetization.get(sym, 0.0)
            m0 = ask_float(f"starting_magnetization for {sym}", m0, auto=auto)
            cfg.starting_magnetization[sym] = m0

    if cfg.magnetism == "noncolin":
        cfg.soc = ask_yes_no("Enable SOC (lspinorb)?", True, auto=auto)
    else:
        cfg.soc = False

    # -----------------------------
    # Occupations / smearing
    # -----------------------------
    is_metal = ask_yes_no("Is your system metallic? (affects default occupations)", False, auto=auto)
    if is_metal and cfg.occupations.lower() != "smearing":
        cfg.occupations = "smearing"
    elif (not is_metal) and cfg.occupations.lower() == "smearing":
        cfg.occupations = "fixed"

    cfg.occupations = choose("occupations:", ["smearing", "fixed", "tetrahedra"], 0 if cfg.occupations=="smearing" else (1 if cfg.occupations=="fixed" else 2), auto=auto)
    if cfg.occupations == "smearing":
        cfg.smearing = choose("smearing type:", ["mv (marzari-vanderbilt)", "gaussian", "mp (methfessel-paxton)", "fd (fermi-dirac)"], 0, auto=auto)
        # normalize short names
        if cfg.smearing.startswith("mv"):
            cfg.smearing = "mv"
        elif cfg.smearing.startswith("mp"):
            cfg.smearing = "mp"
        elif cfg.smearing.startswith("fd"):
            cfg.smearing = "fd"
        else:
            cfg.smearing = cfg.smearing.split()[0]
        cfg.degauss_ry = ask_float("degauss (Ry)", cfg.degauss_ry, minv=1e-6, auto=auto)

    # -----------------------------
    # Bands (nbnd)
    # -----------------------------
    prompt_nbnd_interactive(cfg, geom, is_metal=is_metal, auto=auto)


    # -----------------------------
    # Electronic relaxation / mixing
    # -----------------------------
    cfg.conv_thr = ask_float("conv_thr (Ry)", cfg.conv_thr, minv=1e-12, auto=auto)
    cfg.electron_maxstep = ask_int("electron_maxstep", cfg.electron_maxstep, minv=1, auto=auto)
    cfg.diagonalization = choose("diagonalization:", ["rmm", "david", "cg"], 0, auto=auto)
    cfg.mixing_mode = choose("mixing_mode:", ["plain", "TF", "local-TF"], 0, auto=auto)
    cfg.mixing_beta = ask_float("mixing_beta", cfg.mixing_beta, minv=0.01, maxv=1.0, auto=auto)

    # Optional electron flags
    cfg.real_space = ask_yes_no("Use real_space projection in &ELECTRONS? (real_space)", False, auto=auto) if ask_yes_no("Set optional ELECTRONS speed flags?", False, auto=auto) else None
    if cfg.real_space is not None:
        cfg.tqr = ask_yes_no("Use tqr in &ELECTRONS? (tqr)", False, auto=auto)

    # -----------------------------
    # Symmetry toggles
    # -----------------------------
    cfg.nosym = ask_yes_no("Disable symmetry? (nosym)", cfg.nosym, auto=auto)
    cfg.noinv = ask_yes_no("Disable inversion? (noinv)", cfg.noinv, auto=auto)

    # -----------------------------
    # KPOINTS meshes
    # -----------------------------
    if cfg.do_scf:
        cfg.k_scf, cfg.k_shift_scf = wizard_choose_kmesh(
            geom, cfg,
            step_label="scf",
            default_mesh=cfg.k_scf,
            default_kspacing=0.03,
            auto=auto,
        )
    # ------------------------
    # Optional phonon workflows
    # ------------------------
    ph_gamma_dir = dynmat_dir = None
    ph_gamma_in = dynmat_in = None
    ph_gamma_log = ph_gamma_err = None
    dynmat_log = dynmat_err = None

    ph_disp_dir = q2r_dir = matdyn_dir = None
    ph_disp_in = q2r_in = matdyn_in = None
    ph_disp_log = ph_disp_err = None
    q2r_log = q2r_err = None
    matdyn_log = matdyn_err = None


    if cfg.do_dos:
        cfg.k_dos, cfg.k_shift_dos = wizard_choose_kmesh(
            geom, cfg,
            step_label="dos-nscf",
            default_mesh=cfg.k_dos,
            default_kspacing=0.02,
            auto=auto,
        )

    # -----------------------------
    # DOS windows
    # -----------------------------
    if cfg.do_dos:
        cfg.dos_emin = ask_float("DOS Emin (eV)", cfg.dos_emin, auto=auto)
        cfg.dos_emax = ask_float("DOS Emax (eV)", cfg.dos_emax, auto=auto)
        cfg.dos_deltae = ask_float("DOS DeltaE (eV)", cfg.dos_deltae, minv=1e-4, auto=auto)
        cfg.pdos_emin = cfg.dos_emin
        cfg.pdos_emax = cfg.dos_emax
        cfg.pdos_deltae = cfg.dos_deltae

    # -----------------------------
    # Bands path
    # -----------------------------
    if cfg.do_bands:
        cfg.band_points_per_segment = ask_int("Band points per segment", cfg.band_points_per_segment, minv=5, auto=auto)

        # Choose how to generate the band path through the BZ.
        # Bulk: seekpath is recommended (symmetry-aware).
        # Slab: a 2D kz=0 path is usually what people plot.
        if (cfg.system_kind or "").strip().lower() == "slab":
            modes = [
                "2D slab path (kz=0, recommended)",
                "Auto 3D path (seekpath symmetry, if installed)",
                "Built-in 3D path (heuristic by ibrav)",
            ]
            default_mode = 0
        else:
            modes = [
                "Auto 3D path (seekpath symmetry, if installed)",
                "Built-in 3D path (heuristic by ibrav)",
            ]
            default_mode = 0

        mode = choose("Band k-path mode:", modes, default_mode, auto=auto)

        kpath: Optional[List[Tuple[float, float, float, int, str]]] = None
        if mode.startswith("Auto"):
            cfg.use_seekpath = True
            # NOTE: debug=True prints *why* it failed (import vs symmetry detection vs input parsing)
            kpath = try_seekpath_kpath(geom, points_per_seg=cfg.band_points_per_segment, debug=True)
            if not kpath:
                print("NOTE: seekpath not available or failed; falling back to built-in k-path.")
                kpath = default_bulk_kpath_heuristic(geom, cfg.band_points_per_segment)
        elif mode.startswith("2D"):
            cfg.use_seekpath = False
            kpath = default_slab_2d_kpath(geom, cfg.band_points_per_segment)
        else:
            cfg.use_seekpath = False
            kpath = default_bulk_kpath_heuristic(geom, cfg.band_points_per_segment)

        cfg.band_kpath = kpath

    # -----------------------------
    # Phonon settings
    # -----------------------------
    if cfg.do_phonon_gamma or cfg.do_phonon_disp:
        cfg.ph_tr2_ph = ask_float("ph.x: tr2_ph", cfg.ph_tr2_ph, minv=1e-16, auto=auto)
        cfg.ph_epsil = ask_yes_no("ph.x: epsil (dielectric)", cfg.ph_epsil, auto=auto)
        cfg.ph_zeu = ask_yes_no("ph.x: zeu (Born charges)", cfg.ph_zeu, auto=auto)
        cfg.ph_asr = choose("ph.x: asr", ["crystal", "simple", "no"], 0, auto=auto)

    if cfg.do_phonon_gamma:
        q_str = ask("ph.x Γ-q point (q1 q2 q3)", f"{cfg.ph_q[0]} {cfg.ph_q[1]} {cfg.ph_q[2]}", auto=auto)
        try:
            q1, q2, q3 = [float(x) for x in q_str.split()]
            cfg.ph_q = (q1, q2, q3)
        except Exception:
            pass

    if cfg.do_phonon_disp:
        nq_str = ask("ph.x dispersion grid (nq1 nq2 nq3)", f"{cfg.ph_nq[0]} {cfg.ph_nq[1]} {cfg.ph_nq[2]}", auto=auto)
        try:
            n1, n2, n3 = [int(x) for x in nq_str.split()]
            cfg.ph_nq = (n1, n2, n3)
        except Exception:
            pass
        nk_str = ask("matdyn DOS grid (nk1 nk2 nk3)", f"{cfg.matdyn_nk[0]} {cfg.matdyn_nk[1]} {cfg.matdyn_nk[2]}", auto=auto)
        try:
            n1, n2, n3 = [int(x) for x in nk_str.split()]
            cfg.matdyn_nk = (n1, n2, n3)
        except Exception:
            pass

    # -----------------------------
    # turboTDDFT settings (templates)
    # -----------------------------
    if cfg.do_tddft:
        cfg.tddft_ipol = ask_int("turboTDDFT: ipol", cfg.tddft_ipol, minv=1, auto=auto)
        q_str = ask("turboTDDFT: q-vector (q1 q2 q3)", f"{cfg.tddft_q[0]} {cfg.tddft_q[1]} {cfg.tddft_q[2]}", auto=auto)
        try:
            q1, q2, q3 = [float(x) for x in q_str.split()]
            cfg.tddft_q = (q1, q2, q3)
        except Exception:
            pass
        cfg.tddft_itermax = ask_int("turboTDDFT: itermax", cfg.tddft_itermax, minv=1, auto=auto)
        cfg.tddft_restart_step = ask_int("turboTDDFT: restart_step", cfg.tddft_restart_step, minv=1, auto=auto)
        cfg.tddft_start_ev = ask_float("turbo_spectrum: start (eV)", cfg.tddft_start_ev, auto=auto)
        cfg.tddft_end_ev = ask_float("turbo_spectrum: end (eV)", cfg.tddft_end_ev, auto=auto)
        cfg.tddft_increment_ev = ask_float("turbo_spectrum: increment (eV)", cfg.tddft_increment_ev, minv=1e-6, auto=auto)
        cfg.tddft_epsil = ask_float("turbo_spectrum: epsil", cfg.tddft_epsil, minv=0.0, auto=auto)

    # -----------------------------
    # XSpectra settings (template)
    # -----------------------------
    if cfg.do_xspectra:
        cfg.xs_edge = ask("XSpectra: edge (K/L1/L2/L3)", cfg.xs_edge, auto=auto)
        cfg.xs_iatom = ask_int("XSpectra: iatom (absorbing atom index)", cfg.xs_iatom, minv=1, auto=auto)
        eps = ask("XSpectra: polarization xepsilon (x y z)", f"{cfg.xs_xepsilon[0]} {cfg.xs_xepsilon[1]} {cfg.xs_xepsilon[2]}", auto=auto)
        try:
            ex, ey, ez = [float(x) for x in eps.split()]
            cfg.xs_xepsilon = (ex, ey, ez)
        except Exception:
            pass
        cfg.xs_xniter = ask_int("XSpectra: xniter", cfg.xs_xniter, minv=1, auto=auto)
        cfg.xs_xerror = ask_float("XSpectra: xerror", cfg.xs_xerror, minv=0.0, auto=auto)

    # -----------------------------
    # GIPAW settings (template)
    # -----------------------------
    if cfg.do_gipaw:
        cfg.gipaw_job = ask("GIPAW: job (nmr/efg/chi/...)", cfg.gipaw_job, auto=auto)
        cfg.gipaw_conv_threshold = ask_float("GIPAW: conv_threshold", cfg.gipaw_conv_threshold, minv=0.0, auto=auto)
        cfg.gipaw_q_gipaw = ask_float("GIPAW: q_gipaw", cfg.gipaw_q_gipaw, minv=0.0, auto=auto)

    # -----------------------------
    # NEB settings (template)
    # -----------------------------
    neb_final_geom: Optional[Path] = None
    if cfg.do_neb:
        cfg.neb_num_images = ask_int("NEB: num_of_images", cfg.neb_num_images, minv=2, auto=auto)
        cfg.neb_nstep_path = ask_int("NEB: nstep_path", cfg.neb_nstep_path, minv=1, auto=auto)
        cfg.neb_path_thr = ask_float("NEB: path_thr", cfg.neb_path_thr, minv=0.0, auto=auto)
        final_path = ask("NEB: path to FINAL geometry file (optional; blank => template)", "", auto=auto)
        if final_path.strip():
            neb_final_geom = Path(final_path).expanduser().resolve()
            if not neb_final_geom.exists():
                print(f"WARNING: final geometry file not found: {neb_final_geom}. Will write a template last image.")
                neb_final_geom = None

    # -----------------------------
    # MD settings (template)
    # -----------------------------
    if cfg.do_md:
        cfg.md_dt = ask_float("MD: dt", cfg.md_dt, minv=1e-6, auto=auto)
        cfg.md_nstep = ask_int("MD: nstep", cfg.md_nstep, minv=1, auto=auto)
        cfg.md_ion_dynamics = ask("MD: ion_dynamics (verlet/beeman/...) ", cfg.md_ion_dynamics, auto=auto)

    # Generate files
    generate_workflow_files(geom, cfg, out_dir, neb_final_geom=neb_final_geom)
    print(hr("="))
    print(f"Done. Files written under: {out_dir}")
    print("See README.txt and run_all.sh for commands.")
def qe_input_to_string(namelists_in_order: List[Tuple[str, Dict[str, str]]],
                       cards: List[CardBlock],
                       comments: Optional[Dict[Tuple[str, str], str]] = None) -> str:
    """
    Render QE namelists + cards to a string (helper for embedding, e.g., NEB engine input).
    """
    buf: List[str] = []
    for nl_name, nl_params in namelists_in_order:
        if not nl_params:
            continue
        c_map = None
        if comments:
            c_map = {k: v for (n, k), v in comments.items() if n.upper() == nl_name.upper()}
        buf.append(render_namelist(nl_name, nl_params, comment_map=c_map))
    buf.append(render_cards(cards))
    return "\n".join(buf).rstrip() + "\n"


# -----------------------------
# Optional workflow generators
# -----------------------------

def make_ph_input(geom: QEGeometry, cfg: WorkflowConfig, *, ldisp: bool,
                  fildyn: str, q: Tuple[float, float, float], nq: Tuple[int, int, int]) -> List[Tuple[str, Dict[str, str]]]:
    """
    Build ph.x input (namelist &INPUTPH).
    """
    nl: Dict[str, str] = {
        "prefix": qe_str(cfg.prefix),
        "outdir": qe_str(cfg.outdir),
        "tr2_ph": qe_num(cfg.ph_tr2_ph),
        "fildyn": qe_str(fildyn),
        "epsil": qe_bool(cfg.ph_epsil),
        "zeu": qe_bool(cfg.ph_zeu),
    }

    # asr is often a string (e.g. 'crystal', 'simple', 'no')
    if cfg.ph_asr:
        nl["asr"] = qe_str(cfg.ph_asr)

    # masses
    for it, (sym, mass, _) in enumerate(geom.atomic_species(), 1):
        if mass > 0:
            nl[f"amass({it})"] = qe_num(mass)

    if ldisp:
        nl["ldisp"] = qe_bool(True)
        nl["nq1"], nl["nq2"], nl["nq3"] = (qe_num(nq[0]), qe_num(nq[1]), qe_num(nq[2]))
    else:
        nl["ldisp"] = qe_bool(False)
        nl["q1"], nl["q2"], nl["q3"] = (qe_num(q[0]), qe_num(q[1]), qe_num(q[2]))

    return [("INPUTPH", nl)]


def make_dynmat_input(cfg: WorkflowConfig, *, fildyn: str, filout: str) -> List[Tuple[str, Dict[str, str]]]:
    """
    dynmat.x input (best-effort template).
    """
    nl: Dict[str, str] = {
        "fildyn": qe_str(fildyn),
        "filout": qe_str(filout),
        "asr": qe_str(cfg.ph_asr or "crystal"),
    }
    return [("INPUT", nl)]


def make_q2r_input(cfg: WorkflowConfig, *, fildyn: str, flfrc: str) -> List[Tuple[str, Dict[str, str]]]:
    nl: Dict[str, str] = {
        "fildyn": qe_str(fildyn),
        "flfrc": qe_str(flfrc),
        "zasr": qe_str(cfg.q2r_zasr or "crystal"),
    }
    return [("INPUT", nl)]


def make_matdyn_dos_input(cfg: WorkflowConfig, *, flfrc: str, fldos: str) -> Tuple[List[Tuple[str, Dict[str, str]]], List[CardBlock]]:
    nl: Dict[str, str] = {
        "flfrc": qe_str(flfrc),
        "asr": qe_str(cfg.ph_asr or "crystal"),
        "dos": qe_bool(True),
        "fldos": qe_str(fldos),
        "nk1": qe_num(cfg.matdyn_nk[0]),
        "nk2": qe_num(cfg.matdyn_nk[1]),
        "nk3": qe_num(cfg.matdyn_nk[2]),
    }
    return [("INPUT", nl)], []


def make_matdyn_band_input(cfg: WorkflowConfig, *, flfrc: str, flfrq: str, qpoints: CardBlock) -> Tuple[List[Tuple[str, Dict[str, str]]], List[CardBlock]]:
    nl: Dict[str, str] = {
        "flfrc": qe_str(flfrc),
        "asr": qe_str(cfg.ph_asr or "crystal"),
        "flfrq": qe_str(flfrq),
        "q_in_band_form": qe_bool(True),
    }
    return [("INPUT", nl)], [qpoints]


def make_turbo_lanczos_input(cfg: WorkflowConfig) -> List[Tuple[str, Dict[str, str]]]:
    lr_input: Dict[str, str] = {
        "prefix": qe_str(cfg.prefix),
        "outdir": qe_str(cfg.outdir),
        "restart_step": qe_num(cfg.tddft_restart_step),
        "max_seconds": qe_num(cfg.max_seconds),
    }
    lr_ctrl: Dict[str, str] = {
        "ipol": qe_num(cfg.tddft_ipol),
        "itermax": qe_num(cfg.tddft_itermax),
        "approximation": qe_str("TDDFT"),
        "lrpa": qe_bool(False),
        "pseudo_hermitian": qe_bool(True),
        "q1": qe_num(cfg.tddft_q[0]),
        "q2": qe_num(cfg.tddft_q[1]),
        "q3": qe_num(cfg.tddft_q[2]),
    }
    return [("LR_INPUT", lr_input), ("LR_CONTROL", lr_ctrl)]


def make_turbo_spectrum_input(cfg: WorkflowConfig) -> List[Tuple[str, Dict[str, str]]]:
    lr_input: Dict[str, str] = {
        "prefix": qe_str(cfg.prefix),
        "outdir": qe_str(cfg.outdir),
        "max_seconds": qe_num(cfg.max_seconds),
    }
    lr_spec: Dict[str, str] = {
        "start": qe_num(cfg.tddft_start_ev),
        "end": qe_num(cfg.tddft_end_ev),
        "increment": qe_num(cfg.tddft_increment_ev),
        "epsil": qe_num(cfg.tddft_epsil),
        "units": qe_str("eV"),
    }
    return [("LR_INPUT", lr_input), ("LR_SPECTRUM", lr_spec)]


def make_xspectra_input(cfg: WorkflowConfig) -> List[Tuple[str, Dict[str, str]]]:
    # Template: users should edit to match their XSpectra version + desired calculation.
    nl: Dict[str, str] = {
        "prefix": qe_str(cfg.prefix),
        "outdir": qe_str(cfg.outdir),
        "edge": qe_str(cfg.xs_edge),
        "iatom": qe_num(cfg.xs_iatom),
        "xepsilon(1)": qe_num(cfg.xs_xepsilon[0]),
        "xepsilon(2)": qe_num(cfg.xs_xepsilon[1]),
        "xepsilon(3)": qe_num(cfg.xs_xepsilon[2]),
        "xniter": qe_num(cfg.xs_xniter),
        "xerror": qe_num(cfg.xs_xerror),
        "time_limit": qe_num(cfg.xs_time_limit),
    }
    return [("INPUT_XSPECTRA", nl)]


def make_gipaw_input(cfg: WorkflowConfig) -> List[Tuple[str, Dict[str, str]]]:
    nl: Dict[str, str] = {
        "prefix": qe_str(cfg.prefix),
        "outdir": qe_str(cfg.outdir),
        "job": qe_str(cfg.gipaw_job),
        "conv_threshold": qe_num(cfg.gipaw_conv_threshold),
        "q_gipaw": qe_num(cfg.gipaw_q_gipaw),
    }
    return [("INPUTGIPAW", nl)]


def write_neb_input(path: Path, geom_init: QEGeometry, cfg: WorkflowConfig, *, geom_final: Optional[QEGeometry] = None) -> None:
    """
    Write a NEB input template for neb.x (best-effort).
    If geom_final is not provided, LAST_IMAGE will be a copy of FIRST_IMAGE.
    """
    # PATH namelist
    path_nl: Dict[str, str] = {
        "string_method": qe_str("neb"),
        "restart_mode": qe_str("from_scratch"),
        "num_of_images": qe_num(cfg.neb_num_images),
        "nstep_path": qe_num(cfg.neb_nstep_path),
        "path_thr": qe_num(cfg.neb_path_thr),
        "ci_scheme": qe_str(cfg.neb_ci_scheme),
        "opt_scheme": qe_str(cfg.neb_opt_scheme),
        "first_last_opt": qe_bool(True),
    }

    # ENGINE input: use a pw.x SCF-style input
    nls_engine, cards_engine, comments_engine = make_pw_input(
        geom_init, cfg, "scf", cfg.k_scf, cfg.k_shift_scf,
        extra_electrons={"startingpot": qe_str("file"), "startingwfc": qe_str("file")}
    )
    engine_text = qe_input_to_string(nls_engine, cards_engine, comments=None)

    pos_init = geom_init.get_card("ATOMIC_POSITIONS")
    pos_final = geom_final.get_card("ATOMIC_POSITIONS") if geom_final else None
    if not pos_init:
        raise RuntimeError("NEB requires ATOMIC_POSITIONS in the geometry file.")

    if not pos_final:
        pos_final = pos_init

    buf: List[str] = []
    buf.append("BEGIN")
    buf.append("BEGIN_PATH_INPUT")
    buf.append(render_namelist("PATH", path_nl))
    buf.append("END_PATH_INPUT")
    buf.append("")
    buf.append("BEGIN_ENGINE_INPUT")
    buf.append(engine_text.rstrip())
    buf.append("END_ENGINE_INPUT")
    buf.append("")
    buf.append("BEGIN_POSITIONS")
    buf.append("FIRST_IMAGE")
    buf.append(render_cards([pos_init]).rstrip())
    buf.append("")
    buf.append("LAST_IMAGE")
    buf.append(render_cards([pos_final]).rstrip())
    buf.append("END_POSITIONS")
    buf.append("END")
    buf.append("")
    buf.append("! NOTE: Edit LAST_IMAGE (and add INTERMEDIATE_IMAGE blocks) for a real NEB run.")
    path.write_text("\n".join(buf), encoding="utf-8")


def generate_workflow_files(geom: QEGeometry, cfg: WorkflowConfig, out_dir: Path, neb_final_geom: Optional[Path] = None) -> None:
    """
    Create a step-by-step Quantum ESPRESSO workflow folder.

    Folder names are wizard-style (00_relax, 01_scf, ...), but the *file names* follow the
    common "espresso.*" style shown in many GUIs/tutorials, e.g.:

      espresso.opt.in / espresso.in
      espresso.scf.in
      espresso.nscf.in
      espresso.dos.in
      espresso.band.in

    Stdout/stderr are written as:
      espresso.log.<step> and espresso.err.<step>

    This makes it easy to compare with external tools that expect these names.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    base = (cfg.file_base or "").strip() or "espresso"

    # Ensure the scratch outdir is **shared across all step folders**.
    # If user provided a relative path (e.g. ./tmp), make it absolute under the workflow root.
    try:
        od = Path(str(cfg.outdir)).expanduser()
        if not od.is_absolute():
            # strip leading './' to avoid 'workflow/./tmp'
            od = (out_dir / od).resolve()
        cfg.outdir = str(od)
        od.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(out_dir))
        except Exception:
            return str(p)

    # Save a copy of the base geometry input in the workflow root (as in the screenshot)
    try:
        geom_out = out_dir / f"{base}.geom.in"
        write_qe_input(geom_out, geom.namelists, geom.cards, annotate=False)
    except Exception:
        pass

    # Step directories
    relax_dir = ensure_dir(out_dir / "00_relax")
    scf_dir = ensure_dir(out_dir / "01_scf")
    dos_nscf_dir = ensure_dir(out_dir / "02_nscf_dos") if cfg.do_dos else None
    dos_dir = ensure_dir(out_dir / "03_dos") if cfg.do_dos else None
    pdos_dir = ensure_dir(out_dir / "04_projwfc") if cfg.do_dos else None
    bands_dir = ensure_dir(out_dir / "05_bands") if cfg.do_bands else None
    bands_post_dir = ensure_dir(out_dir / "06_bands_post") if cfg.do_bands else None

    # Optional phonon step directories
    ph_gamma_dir = ensure_dir(out_dir / "07_phonon_gamma") if cfg.do_phonon_gamma else None
    dynmat_dir = ensure_dir(out_dir / "08_dynmat") if cfg.do_phonon_gamma else None
    phdisp_dir = ensure_dir(out_dir / "09_phdisp") if cfg.do_phonon_disp else None
    q2r_dir = ensure_dir(out_dir / "10_q2r") if cfg.do_phonon_disp else None
    matdyn_dir = ensure_dir(out_dir / "11_matdyn") if cfg.do_phonon_disp else None

    # File names (inputs)
    pw_relax_opt = relax_dir / f"{base}.opt.in"
    pw_relax_alias = relax_dir / f"{base}.in"  # kept for compatibility with common naming
    pw_scf = scf_dir / f"{base}.scf.in"
    pw_nscf_dos = (dos_nscf_dir / f"{base}.nscf.in") if dos_nscf_dir else None
    dos_in = (dos_dir / f"{base}.dos.in") if dos_dir else None
    projwfc_in = (pdos_dir / f"{base}.pdos.in") if pdos_dir else None
    pw_bands = (bands_dir / f"{base}.band.in") if bands_dir else None
    bands_in = (bands_post_dir / f"{base}.band.in") if bands_post_dir else None  # bands.x input

    # File names (stdout/err)
    relax_log = relax_dir / f"{base}.log.opt"
    relax_err = relax_dir / f"{base}.err.opt"
    scf_log = scf_dir / f"{base}.log.scf"
    scf_err = scf_dir / f"{base}.err.scf"
    nscf_log = (dos_nscf_dir / f"{base}.log.nscf") if dos_nscf_dir else None
    nscf_err = (dos_nscf_dir / f"{base}.err.nscf") if dos_nscf_dir else None
    dos_log = (dos_dir / f"{base}.log.dos") if dos_dir else None
    dos_err = (dos_dir / f"{base}.err.dos") if dos_dir else None
    pdos_log = (pdos_dir / f"{base}.log.pdos") if pdos_dir else None
    pdos_err = (pdos_dir / f"{base}.err.pdos") if pdos_dir else None
    bands_log = (bands_dir / f"{base}.log.bands") if bands_dir else None
    bands_err = (bands_dir / f"{base}.err.bands") if bands_dir else None
    bands_post_log = (bands_post_dir / f"{base}.log.band") if bands_post_dir else None
    bands_post_err = (bands_post_dir / f"{base}.err.band") if bands_post_dir else None


    # Phonon I/O (optional)
    ph_gamma_in  = (ph_gamma_dir / f"{base}.phonon.in") if ph_gamma_dir else None
    ph_gamma_log = (ph_gamma_dir / f"{base}.log.phonon") if ph_gamma_dir else None
    ph_gamma_err = (ph_gamma_dir / f"{base}.err.phonon") if ph_gamma_dir else None

    dynmat_in  = (dynmat_dir / f"{base}.dynmat.in") if dynmat_dir else None
    dynmat_log = (dynmat_dir / f"{base}.log.dynmat") if dynmat_dir else None
    dynmat_err = (dynmat_dir / f"{base}.err.dynmat") if dynmat_dir else None

    ph_disp_in  = (phdisp_dir / f"{base}.phdisp.in") if phdisp_dir else None
    ph_disp_log = (phdisp_dir / f"{base}.log.phdisp") if phdisp_dir else None
    ph_disp_err = (phdisp_dir / f"{base}.err.phdisp") if phdisp_dir else None

    q2r_in  = (q2r_dir / f"{base}.q2r.in") if q2r_dir else None
    q2r_log = (q2r_dir / f"{base}.log.q2r") if q2r_dir else None
    q2r_err = (q2r_dir / f"{base}.err.q2r") if q2r_dir else None

    matdyn_in  = (matdyn_dir / f"{base}.md.in") if matdyn_dir else None
    matdyn_log = (matdyn_dir / f"{base}.log.md") if matdyn_dir else None
    matdyn_err = (matdyn_dir / f"{base}.err.md") if matdyn_dir else None

    matdyn_band_in  = (matdyn_dir / f"{base}.md_band.in") if matdyn_dir else None
    matdyn_band_log = (matdyn_dir / f"{base}.log.md_band") if matdyn_dir else None
    matdyn_band_err = (matdyn_dir / f"{base}.err.md_band") if matdyn_dir else None
    # ---------- Build inputs ----------
    # RELAX
    nl, cards, cm = make_pw_input(
        geom,
        cfg,
        calculation=cfg.relax_kind,
        kmesh=cfg.k_relax,
        kshift=cfg.k_shift_relax,
    )
    write_qe_input(pw_relax_opt, nl, cards, annotate=False)
    # Also write a copy as "<prefix>.in" to match common GUI naming (optional, but harmless)
    try:
        shutil.copy2(pw_relax_opt, pw_relax_alias)
    except Exception:
        try:
            _write_text(pw_relax_alias, pw_relax_opt.read_text())
        except Exception:
            pass
    write_qe_input(relax_dir / f"{base}.opt.annotated.in", nl, cards, annotate=True, comments=cm)

    # SCF
    nl, cards, cm = make_pw_input(
        geom,
        cfg,
        calculation="scf",
        kmesh=cfg.k_scf,
        kshift=cfg.k_shift_scf,
    )
    write_qe_input(pw_scf, nl, cards, annotate=False)
    write_qe_input(scf_dir / f"{base}.scf.annotated.in", nl, cards, annotate=True, comments=cm)


    # ---------- NSCF for DOS/PDOS (pw.x) ----------
    if cfg.do_dos and dos_nscf_dir and pw_nscf_dos:
        nl, cards, cm = make_pw_input(
            geom,
            cfg,
            calculation="nscf",
            kmesh=cfg.k_dos,
            kshift=cfg.k_shift_dos,
        )
        write_qe_input(pw_nscf_dos, nl, cards, annotate=False)
        write_qe_input(dos_nscf_dir / f"{base}.nscf.annotated.in", nl, cards, annotate=True, comments=cm)

    # ----------
    # Phonon templates (optional)
    # ----------
    if cfg.do_phonon_gamma and ph_gamma_in and dynmat_in and ph_gamma_dir and dynmat_dir:
        # ph.x at a single q-point (default Γ). Write dyn file into 07_phonon_gamma.
        fildyn_gamma = f"{base}.dynG"
        nl_ph = make_ph_input(
            cfg,
            prefix=cfg.prefix,
            outdir=cfg.outdir,
            fildyn=fildyn_gamma,
            ldisp=False,
            q=cfg.ph_q,
            nq=(1, 1, 1),
            recover=False,
        )
        write_qe_input(ph_gamma_in, nl_ph, [], annotate=False)

        # dynmat.x reads the dyn file produced by ph.x (path relative to 08_dynmat)
        fildyn_for_dynmat = os.path.relpath(ph_gamma_dir / fildyn_gamma, start=dynmat_dir)
        nl_dyn = make_dynmat_input(cfg, fildyn=fildyn_for_dynmat, filout=f"{base}.dynmat", asr=cfg.ph_asr)
        write_qe_input(dynmat_in, nl_dyn, [], annotate=False)

    if cfg.do_phonon_disp and ph_disp_in and q2r_in and matdyn_in and ph_disp_dir and q2r_dir and matdyn_dir:
        # ph.x on a q-grid (ldisp). Write dyn files into 09_phdisp.
        fildyn_disp = f"{base}.dyn"
        nl_phd = make_ph_input(
            cfg,
            prefix=cfg.prefix,
            outdir=cfg.outdir,
            fildyn=fildyn_disp,
            ldisp=True,
            q=(0.0, 0.0, 0.0),
            nq=cfg.ph_nq,
            recover=False,
        )
        write_qe_input(ph_disp_in, nl_phd, [], annotate=False)

        # q2r.x: Fourier transform dyn -> real-space force constants in 10_q2r
        fildyn_for_q2r = os.path.relpath(ph_disp_dir / fildyn_disp, start=q2r_dir)
        flfrc_name = f"{base}.fc"
        nl_q2r = make_q2r_input(cfg, fildyn=fildyn_for_q2r, flfrc=flfrc_name, zasr=cfg.ph_asr)
        write_qe_input(q2r_in, nl_q2r, [], annotate=False)

        # matdyn.x templates in 11_matdyn (read force constants from 10_q2r)
        flfrc_for_matdyn = os.path.relpath(q2r_dir / flfrc_name, start=matdyn_dir)

        # 1) Phonon DOS (grid integration)
        nl_md_dos = make_matdyn_dos_input(
            cfg,
            flfrc=flfrc_for_matdyn,
            dos_out=f"{base}.phdos",
            nk=cfg.matdyn_nk,
            asr=cfg.ph_asr,
        )
        write_qe_input(matdyn_in, nl_md_dos, [], annotate=False)

        # 2) Phonon dispersion along a q-path (matdyn q_in_band_form)
        if matdyn_band_in:
            # Prefer using the electronic band path if available (seekpath / built-in kpath)
            qpath = []
            try:
                if cfg.band_kpath and isinstance(cfg.band_kpath, CardBlock) and len(cfg.band_kpath.lines) >= 2:
                    for line in cfg.band_kpath.lines[1:]:
                        parts = line.strip().split()
                        if len(parts) >= 4:
                            qpath.append((float(parts[0]), float(parts[1]), float(parts[2]), int(float(parts[3]))))
            except Exception:
                qpath = []

            if not qpath:
                # Fallback: Γ–X–M–Γ–R style path (works as a generic example)
                nseg = int(cfg.band_npts)
                qpath = [
                    (0.0, 0.0, 0.0, nseg),
                    (0.5, 0.0, 0.0, nseg),
                    (0.5, 0.5, 0.0, nseg),
                    (0.0, 0.0, 0.0, nseg),
                    (0.5, 0.5, 0.5, nseg),
                ]

            nl_md_band, md_band_cards = make_matdyn_band_input(
                cfg,
                flfrc=flfrc_for_matdyn,
                freq_out=f"{base}.phfreq",
                qpath=qpath,
                asr=cfg.ph_asr,
            )
            write_qe_input(matdyn_band_in, nl_md_band, md_band_cards, annotate=False)


    # DOS.x input (dos.x)
    if cfg.do_dos and dos_in:
        # QE DOS output file will be "<prefix>.dos" (as in the screenshot)
        dos_text = f"""&DOS
  outdir = '{cfg.outdir}'
  prefix = '{cfg.prefix}'
  fildos = '{base}.dos'
  Emin = {cfg.dos_emin}
  Emax = {cfg.dos_emax}
  DeltaE = {cfg.dos_deltae}
/
"""
        _write_text(dos_in, dos_text)

    # PROJWFC.x input (PDOS)
    if projwfc_in is not None:
        projwfc_text = f"""&projwfc
  outdir = '{cfg.outdir}'
  prefix = '{cfg.prefix}'
  filpdos = '{base}.pdos'
/
"""
        _write_text(projwfc_in, projwfc_text)

        # Also create a helper sumpdos script (element/orbital summation).
        # Usage examples (matching your SnTe example):
        #   ./sum_pdos.sh "Sn"        > atom_Sn_tot.dat
        #   ./sum_pdos.sh "Sn(s)"     > atom_Sn_s.dat
        #   ./sum_pdos.sh "Te(p)"     > atom_Te_p.dat
        sum_script = r"""#!/usr/bin/env bash
set -e
set -o pipefail

# Sum PDOS files produced by projwfc.x (filpdos='<prefix>.pdos')
# Usage:
#   ./sum_pdos.sh "Sn"        > atom_Sn_tot.dat
#   ./sum_pdos.sh "Sn(s)"     > atom_Sn_s.dat
#   ./sum_pdos.sh "Sn(p)"     > atom_Sn_p.dat
#   ./sum_pdos.sh "Sn(d)"     > atom_Sn_d.dat
#   ./sum_pdos.sh "Te(p)"     > atom_Te_p.dat
#
# Internally uses:
#   sumpdos.x *(Element)      or *(Element)(orbital)

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 \"Element\" or \"Element(s|p|d|f)\""
  exit 1
fi

PAT="$1"

# QE's sumpdos syntax uses patterns like:
#   sumpdos.x *(Sn)      or *(Sn)(p)
# We accept "Sn" or "Sn(p)" and build the pattern.
if [[ "$PAT" =~ ^([A-Za-z]{1,2})$ ]]; then
  E="${BASH_REMATCH[1]}"
  exec sumpdos.x "*(${E})"
elif [[ "$PAT" =~ ^([A-Za-z]{1,2})\((s|p|d|f)\)$ ]]; then
  E="${BASH_REMATCH[1]}"
  L="${BASH_REMATCH[2]}"
  exec sumpdos.x "*(${E})(${L})"
else
  echo "ERROR: invalid pattern. Use e.g. \"Sn\" or \"Sn(p)\""
  exit 2
fi
"""
        p = pdos_dir / "sum_pdos.sh"
        _write_text(p, sum_script)
        try:
            mode = p.stat().st_mode
            p.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except Exception:
            pass

    # Bands workflow
    if pw_bands is not None and bands_in is not None:
        # PW bands input (k-path)
        # Build K_POINTS {crystal_b} from wizard-generated k-path (seekpath/heuristic)
        kpath_pts = cfg.band_kpath
        if not kpath_pts:
            # Fallback minimal path (Γ → X → Γ)
            kpath_pts = [
                (0.0, 0.0, 0.0, cfg.band_points_per_segment, 'G'),
                (0.5, 0.0, 0.0, cfg.band_points_per_segment, 'X'),
                (0.0, 0.0, 0.0, 1, 'G'),
            ]
        kpoints_block = make_kpoints_crystal_b(kpath_pts)
        # PW bands input (k-path)
        nl, cards, cm = make_pw_input(
            geom,
            cfg,
            calculation="bands",
            kmesh=(1, 1, 1),  # unused when kpoints_block is provided
            kshift=(0, 0, 0),
            kpoints_block=kpoints_block,
        )
        write_qe_input(pw_bands, nl, cards, annotate=False)
        write_qe_input(bands_dir / f"{base}.band.annotated.in", nl, cards, annotate=True, comments=cm)

        # bands.x input: write outputs as "<prefix>.band1*" (matching your screenshot)
        bands_text = f"""&bands
  outdir = '{cfg.outdir}'
  prefix = '{cfg.prefix}'
  filband = '{base}.band1'
/
"""
        _write_text(bands_in, bands_text)

    # ---------- run_all.sh + README ----------
    run_lines: List[str] = []
    readme: List[str] = []

    def add_step(title: str, cmd: str) -> None:
        run_lines.append(f'echo "============================================================"')
        run_lines.append(f'echo "Running: {title}"')
        run_lines.append(f'echo "  $ {cmd}"')
        run_lines.append(f'echo "============================================================"')
        run_lines.append(cmd)
        run_lines.append("")

        readme.append(f"- {title}")
        readme.append(f"  Command: {cmd}")

    # Helper: split stdout/stderr into log/err while still showing both on screen
    def cmd_split(exe: str, in_file: Path, log_file: Path, err_file: Path, use_in_flag: bool = True) -> str:
        # pw.x style uses: pw.x -in file
        if use_in_flag:
            base_cmd = f"$QE_LAUNCH {exe} -in {_rel(in_file)}"
        else:
            base_cmd = f"$QE_LAUNCH {exe} < {_rel(in_file)}"
        return f"{base_cmd} 2> >(tee {_rel(err_file)} >&2) | tee {_rel(log_file)}"

    # Header scripts
    header = f"""#!/usr/bin/env bash
set -e
set -o pipefail

# Edit if needed:
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi

NPROCS=${{NPROCS:-${{DFT_NPROCS:-4}}}}
export OMP_NUM_THREADS=${{OMP_NUM_THREADS:-${{DFT_OMP_NUM_THREADS:-2}}}}
export OPENBLAS_NUM_THREADS=${{OPENBLAS_NUM_THREADS:-1}}
export GOTO_NUM_THREADS=${{GOTO_NUM_THREADS:-1}}
export MKL_NUM_THREADS=${{MKL_NUM_THREADS:-1}}
export BLIS_NUM_THREADS=${{BLIS_NUM_THREADS:-1}}
if [[ -z "${{QE_LAUNCH:-}}" ]]; then
  if [[ -n "${{QE_RANKFILE:-${{DFT_RANKFILE:-}}}}" ]]; then
    _rankfile="${{QE_RANKFILE:-${{DFT_RANKFILE:-}}}}"
    export QE_LAUNCH="mpirun -np $NPROCS --map-by rankfile:file=$_rankfile"
  else
    export QE_LAUNCH="mpirun -np $NPROCS"
  fi
fi
export PW=${{PW:-"pw.x"}}
export DOSX=${{DOSX:-"dos.x"}}
export PROJWFC=${{PROJWFC:-"projwfc.x"}}
export BANDSX=${{BANDSX:-"bands.x"}}
export PH=${{PH:-"ph.x"}}
export DYNMAT=${{DYNMAT:-"dynmat.x"}}
export Q2R=${{Q2R:-"q2r.x"}}
export MATDYN=${{MATDYN:-"matdyn.x"}}
"""
    _write_text(out_dir / "run_all.sh", header + "\n")

    # Add steps in order
    add_step("Relax (pw.x)", cmd_split("$PW", pw_relax_opt, relax_log, relax_err, use_in_flag=True))
    add_step("SCF (pw.x)", cmd_split("$PW", pw_scf, scf_log, scf_err, use_in_flag=True))

    if cfg.do_phonon_gamma and ph_gamma_in and ph_gamma_log and ph_gamma_err and dynmat_in and dynmat_log and dynmat_err:
        add_step("Phonons Γ (ph.x)", cmd_split("$PH", ph_gamma_in, ph_gamma_log, ph_gamma_err, use_in_flag=True))
        add_step("Phonons Γ post (dynmat.x)", cmd_split("$DYNMAT", dynmat_in, dynmat_log, dynmat_err, use_in_flag=True))

    if cfg.do_phonon_disp and ph_disp_in and ph_disp_log and ph_disp_err and q2r_in and q2r_log and q2r_err and matdyn_in and matdyn_log and matdyn_err:
        add_step("Phonon dispersion (ph.x)", cmd_split("$PH", ph_disp_in, ph_disp_log, ph_disp_err, use_in_flag=True))
        add_step("q2r.x", cmd_split("$Q2R", q2r_in, q2r_log, q2r_err, use_in_flag=True))
        add_step("matdyn.x", cmd_split("$MATDYN", matdyn_in, matdyn_log, matdyn_err, use_in_flag=True))
        if matdyn_band_in and matdyn_band_log and matdyn_band_err:
            add_step("matdyn.x (band)", cmd_split("$MATDYN", matdyn_band_in, matdyn_band_log, matdyn_band_err, use_in_flag=True))

    if cfg.do_dos and pw_nscf_dos and nscf_log and nscf_err and dos_in and dos_log and dos_err and projwfc_in and pdos_log and pdos_err:
        add_step("NSCF for DOS (pw.x)", cmd_split("$PW", pw_nscf_dos, nscf_log, nscf_err, use_in_flag=True))
        add_step("DOS (dos.x)", cmd_split("$DOSX", dos_in, dos_log, dos_err, use_in_flag=True))
        add_step("PDOS (projwfc.x)", cmd_split("$PROJWFC", projwfc_in, pdos_log, pdos_err, use_in_flag=True))

    if cfg.do_bands and pw_bands and bands_log and bands_err and bands_in and bands_post_log and bands_post_err:
        add_step("Bands (pw.x)", cmd_split("$PW", pw_bands, bands_log, bands_err, use_in_flag=True))
        add_step("Bands postproc (bands.x)", cmd_split("$BANDSX", bands_in, bands_post_log, bands_post_err, use_in_flag=True))

    # Write run_all.sh body
    run_sh = out_dir / "run_all.sh"
    run_sh_text = run_sh.read_text() + "\n".join(run_lines) + "\n"
    _write_text(run_sh, run_sh_text)
    try:
        mode = run_sh.stat().st_mode
        run_sh.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except Exception:
        pass

    # README
    readme2: List[str] = []
    readme2.append("Quantum ESPRESSO workflow created by QE wizard")
    readme2.append("")
    readme2.append(f"Workflow root: {out_dir}")
    readme2.append(f"QE prefix: {cfg.prefix}")
    readme2.append("")
    readme2.append("Steps:")
    readme2.extend(readme)
    readme2.append("")
    readme2.append("Run all steps:")
    readme2.append("  bash run_all.sh")
    readme2.append("")
    readme2.append("Run step-by-step:")
    readme2.append("  Use the QE launcher menu -> Workflow runner, or run the commands shown above.")
    _write_text(out_dir / "README.txt", "\n".join(readme2) + "\n")

    # Write a tiny meta file so the runner can detect naming easily
    meta = {
        "generator": "QE_wizard",
        "version": QE_WIZARD_VERSION,
        "prefix": cfg.prefix,
        "file_base": base,
        "folders": {
            "relax": "00_relax",
            "scf": "01_scf",
            "nscf_dos": "02_nscf_dos" if cfg.do_dos else None,
            "dos": "03_dos" if cfg.do_dos else None,
            "projwfc": "04_projwfc" if cfg.do_dos else None,
            "bands": "05_bands" if cfg.do_bands else None,
            "bands_post": "06_bands_post" if cfg.do_bands else None,
            "phonon_gamma": "07_phonon_gamma" if cfg.do_phonon_gamma else None,
            "dynmat": "08_dynmat" if cfg.do_phonon_gamma else None,
            "phdisp": "09_phdisp" if cfg.do_phonon_disp else None,
            "q2r": "10_q2r" if cfg.do_phonon_disp else None,
            "matdyn": "11_matdyn" if cfg.do_phonon_disp else None,
        },
        "files": {
            "relax_in": _rel(pw_relax_opt),
            "relax_in_alias": _rel(pw_relax_alias),
            "relax_log": _rel(relax_log),
            "relax_err": _rel(relax_err),
            "scf_in": _rel(pw_scf),
            "scf_log": _rel(scf_log),
            "scf_err": _rel(scf_err),
            "nscf_in": _rel(pw_nscf_dos) if pw_nscf_dos else None,
            "nscf_log": _rel(nscf_log) if nscf_log else None,
            "nscf_err": _rel(nscf_err) if nscf_err else None,
            "dos_in": _rel(dos_in) if dos_in else None,
            "dos_log": _rel(dos_log) if dos_log else None,
            "dos_err": _rel(dos_err) if dos_err else None,
            "pdos_in": _rel(projwfc_in) if projwfc_in else None,
            "pdos_log": _rel(pdos_log) if pdos_log else None,
            "pdos_err": _rel(pdos_err) if pdos_err else None,
            "bands_in_pw": _rel(pw_bands) if pw_bands else None,
            "bands_log": _rel(bands_log) if bands_log else None,
            "bands_err": _rel(bands_err) if bands_err else None,
            "bands_in_bandsx": _rel(bands_in) if bands_in else None,
            "bands_post_log": _rel(bands_post_log) if bands_post_log else None,
            "bands_post_err": _rel(bands_post_err) if bands_post_err else None,
            "phonon_in": _rel(ph_gamma_in) if ph_gamma_in else None,
            "phonon_log": _rel(ph_gamma_log) if ph_gamma_log else None,
            "phonon_err": _rel(ph_gamma_err) if ph_gamma_err else None,
            "dynmat_in": _rel(dynmat_in) if dynmat_in else None,
            "dynmat_log": _rel(dynmat_log) if dynmat_log else None,
            "dynmat_err": _rel(dynmat_err) if dynmat_err else None,
            "phdisp_in": _rel(ph_disp_in) if ph_disp_in else None,
            "phdisp_log": _rel(ph_disp_log) if ph_disp_log else None,
            "phdisp_err": _rel(ph_disp_err) if ph_disp_err else None,
            "q2r_in": _rel(q2r_in) if q2r_in else None,
            "q2r_log": _rel(q2r_log) if q2r_log else None,
            "q2r_err": _rel(q2r_err) if q2r_err else None,
            "matdyn_in": _rel(matdyn_in) if matdyn_in else None,
            "matdyn_log": _rel(matdyn_log) if matdyn_log else None,
            "matdyn_err": _rel(matdyn_err) if matdyn_err else None,
            "matdyn_band_in": _rel(matdyn_band_in) if matdyn_band_in else None,
            "matdyn_band_log": _rel(matdyn_band_log) if matdyn_band_log else None,
            "matdyn_band_err": _rel(matdyn_band_err) if matdyn_band_err else None,
        },
    }
    try:
        _write_text(out_dir / "workflow_meta.json", json.dumps(meta, indent=2) + "\n")
    except Exception:
        pass


def _bash_run_pipefail(cmd: str, cwd: Path) -> int:
    """
    Run a shell pipeline with 'set -o pipefail' so errors propagate through '| tee'.
    Returns the process return code.
    """
    full = f"set -o pipefail; {cmd}"
    try:
        res = subprocess.run(["bash", "-lc", full], cwd=str(cwd))
        return int(res.returncode)
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        print(f"ERROR running command: {e}")
        return 1


def extract_final_coordinates_from_pw_output(out_path: Path) -> Tuple[Optional["CardBlock"], Optional["CardBlock"]]:
    """
    Robustly extract the last CELL_PARAMETERS and ATOMIC_POSITIONS blocks from a pw.x relax/vc-relax output.

    Priority:
      1) Prefer the final block:
            Begin final coordinates
              ATOMIC_POSITIONS ...
              CELL_PARAMETERS ...
            End final coordinates
      2) Otherwise, use the last explicit ATOMIC_POSITIONS/CELL_PARAMETERS cards found anywhere.
      3) Otherwise, fall back to parsing the last "crystal axes" (alat units) and "tau(...)" positions block.

    Returns (cell_card, pos_card) or (None, None) if not found.
    """
    BOHR_TO_ANG = 0.52917721092

    try:
        lines = out_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return None, None

    # ---- helpers (card-style grabs) ----
    def _grab_cell_from_cards(from_lines: List[str]) -> Optional["CardBlock"]:
        last = None
        for i, line in enumerate(from_lines):
            if line.strip().startswith("CELL_PARAMETERS"):
                last = i
        if last is None:
            return None
        header = from_lines[last].strip()
        vecs: List[str] = []
        for k in range(1, 4):
            if last + k < len(from_lines):
                v = from_lines[last + k].strip()
                if v:
                    vecs.append(v)
        if len(vecs) != 3:
            return None
        return CardBlock(header=header, lines=vecs)

    def _grab_pos_from_cards(from_lines: List[str]) -> Optional["CardBlock"]:
        last = None
        for i, line in enumerate(from_lines):
            if line.strip().startswith("ATOMIC_POSITIONS"):
                last = i
        if last is None:
            return None
        header = from_lines[last].strip()
        body: List[str] = []
        # Accept labels beyond 3 chars (users sometimes use labels like Fe1, O2, etc.)
        atom_pat = re.compile(r"^[A-Za-z][A-Za-z0-9_\-\.]{0,15}\s+[-+0-9Ee\.]+\s+[-+0-9Ee\.]+\s+[-+0-9Ee\.]+")
        for j in range(last + 1, len(from_lines)):
            s = from_lines[j].strip()
            if not s:
                if body:
                    break
                continue
            if s.startswith("CELL_PARAMETERS") or s.startswith("ATOMIC_POSITIONS") or "End final coordinates" in s:
                break
            if atom_pat.match(s):
                body.append(s)
            else:
                if body:
                    break
        if not body:
            return None
        return CardBlock(header=header, lines=body)

    # ---- 1) Prefer explicit final-coordinates block ----
    start_idx = None
    for i, line in enumerate(lines):
        if "Begin final coordinates" in line:
            start_idx = i
    block = lines
    if start_idx is not None:
        end_idx = None
        for j in range(start_idx + 1, len(lines)):
            if "End final coordinates" in lines[j]:
                end_idx = j
                break
        block = lines[start_idx:end_idx + 1] if end_idx is not None else lines[start_idx:]

    cell = _grab_cell_from_cards(block) or _grab_cell_from_cards(lines)
    pos = _grab_pos_from_cards(block) or _grab_pos_from_cards(lines)

    # ---- 2/3) Fallback: parse "crystal axes" + "tau(...)" blocks (alat units) ----
    def _find_last_alat_bohr(from_lines: List[str]) -> Optional[float]:
        # Common QE patterns:
        #   lattice parameter (alat)  =   20.1911  a.u.
        #   alat = 20.1911 a.u.
        #   celldm(1)=  20.1911
        patts = [
            re.compile(r"lattice parameter\s*\(alat\)\s*=\s*([-+0-9Ee\.]+)\s*a\.u\.", re.IGNORECASE),
            re.compile(r"\balat\s*=\s*([-+0-9Ee\.]+)\s*a\.u\.", re.IGNORECASE),
            re.compile(r"celldm\s*\(\s*1\s*\)\s*=\s*([-+0-9Ee\.]+)", re.IGNORECASE),
        ]
        last = None
        for ln in from_lines:
            for p in patts:
                m = p.search(ln)
                if m:
                    try:
                        last = float(m.group(1))
                    except Exception:
                        pass
        return last

    def _grab_cell_from_crystal_axes(from_lines: List[str], alat_bohr: float) -> Optional["CardBlock"]:
        idx = None
        for i, ln in enumerate(from_lines):
            if "crystal axes" in ln.lower():
                idx = i
        if idx is None:
            return None
        # Parse a(1), a(2), a(3) lines following
        vec_pat = re.compile(r"^\s*a\(\s*([123])\s*\)\s*=\s*\(\s*([-+0-9Ee\.]+)\s+([-+0-9Ee\.]+)\s+([-+0-9Ee\.]+)\s*\)")
        got: Dict[int, Tuple[float, float, float]] = {}
        for j in range(idx + 1, min(idx + 60, len(from_lines))):
            m = vec_pat.match(from_lines[j])
            if m:
                k = int(m.group(1))
                got[k] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
                if len(got) == 3:
                    break
        if len(got) != 3:
            return None
        vecs_ang: List[str] = []
        for k in (1, 2, 3):
            x, y, z = got[k]
            x *= alat_bohr * BOHR_TO_ANG
            y *= alat_bohr * BOHR_TO_ANG
            z *= alat_bohr * BOHR_TO_ANG
            vecs_ang.append(f"{x:.10f} {y:.10f} {z:.10f}")
        return CardBlock(header="CELL_PARAMETERS {angstrom}", lines=vecs_ang)

    def _grab_pos_from_tau(from_lines: List[str], alat_bohr: float) -> Optional["CardBlock"]:
        # Locate the last "site n. atom positions" block (usually followed by tau(...) lines)
        start = None
        for i, ln in enumerate(from_lines):
            low = ln.lower()
            if ("site n." in low) and ("positions" in low):
                start = i
        if start is None:
            return None

        body: List[Tuple[str, float, float, float]] = []
        # Typical:
        #   1 Te  tau( 1) = (  0.0000000  0.0000000  0.0000000 )
        tau_pat = re.compile(
            r"^\s*\d+\s+([A-Za-z][A-Za-z0-9_\-\.]{0,15})\s+tau\(\s*\d+\s*\)\s*=\s*\(\s*([-+0-9Ee\.]+)\s+([-+0-9Ee\.]+)\s+([-+0-9Ee\.]+)\s*\)"
        )
        # Sometimes QE prints without the "tau(...)=(" part in summary tables:
        alt_pat = re.compile(r"^\s*\d+\s+([A-Za-z][A-Za-z0-9_\-\.]{0,15})\s+([-+0-9Ee\.]+)\s+([-+0-9Ee\.]+)\s+([-+0-9Ee\.]+)\s*$")

        for j in range(start + 1, len(from_lines)):
            s = from_lines[j].strip()
            if not s:
                if body:
                    break
                continue
            m = tau_pat.match(from_lines[j]) or alt_pat.match(from_lines[j])
            if m:
                sym = m.group(1)
                x = float(m.group(2))
                y = float(m.group(3))
                z = float(m.group(4))
                body.append((sym, x, y, z))
                continue
            else:
                if body:
                    break

        if not body:
            return None

        out_lines: List[str] = []
        for sym, x, y, z in body:
            x *= alat_bohr * BOHR_TO_ANG
            y *= alat_bohr * BOHR_TO_ANG
            z *= alat_bohr * BOHR_TO_ANG
            out_lines.append(f"{sym} {x:.10f} {y:.10f} {z:.10f}")
        return CardBlock(header="ATOMIC_POSITIONS {angstrom}", lines=out_lines)

    if cell is None or pos is None:
        alat_bohr = _find_last_alat_bohr(lines)
        if alat_bohr:
            if cell is None:
                cell = _grab_cell_from_crystal_axes(lines, alat_bohr)
            if pos is None:
                pos = _grab_pos_from_tau(lines, alat_bohr)

    if cell is None or pos is None:
        return None, None

    # Normalize geometry cards to ANGSTROM cartesian.
    # This avoids the common QE error "lattice parameter not specified" when
    # an updated SCF/NSCF/BANDS input uses ibrav=0 but ATOMIC_POSITIONS {alat}.
    def _normalize_cell_and_pos_to_angstrom(cell: "CardBlock", pos: "CardBlock") -> Tuple["CardBlock", "CardBlock"]:
        import re as _re

        def _floats3(s: str) -> Tuple[float, float, float]:
            nums = _re.findall(r"[-+]?(?:\d+\.?\d*|\d*\.?\d+)(?:[Ee][-+]?\d+)?", s)
            if len(nums) < 3:
                raise ValueError(f"Cannot parse 3 floats from: {s}")
            return float(nums[0]), float(nums[1]), float(nums[2])

        # ---- CELL_PARAMETERS -> angstrom ----
        h = (cell.header or "").lower()
        alat_bohr: Optional[float] = None
        if "alat" in h:
            m = _re.search(r"alat\s*=\s*([-+0-9Ee\.]+)", h)
            if m:
                alat_bohr = float(m.group(1))
            else:
                alat_bohr = _find_last_alat_bohr(lines)
            if not alat_bohr:
                raise ValueError("alat not found for CELL_PARAMETERS")
            cell_scale = alat_bohr * BOHR_TO_ANG
        elif "bohr" in h:
            cell_scale = BOHR_TO_ANG
        else:
            # default: already angstrom (or unknown -> assume angstrom)
            cell_scale = 1.0

        cell_vecs: List[List[float]] = []
        for ln in cell.lines[:3]:
            x, y, z = _floats3(ln)
            cell_vecs.append([x * cell_scale, y * cell_scale, z * cell_scale])

        # ---- ATOMIC_POSITIONS -> angstrom ----
        ph = (pos.header or "").lower()
        out_pos_lines: List[str] = []
        for ln in pos.lines:
            toks = ln.split()
            if len(toks) < 4:
                continue
            sym = toks[0]
            # parse coords from tokens 1..3
            try:
                x = float(toks[1]); y = float(toks[2]); z = float(toks[3])
            except Exception:
                x, y, z = _floats3(" ".join(toks[1:]))
            rest = toks[4:]

            if "crystal" in ph:
                # fractional -> cartesian angstrom
                rx = x * cell_vecs[0][0] + y * cell_vecs[1][0] + z * cell_vecs[2][0]
                ry = x * cell_vecs[0][1] + y * cell_vecs[1][1] + z * cell_vecs[2][1]
                rz = x * cell_vecs[0][2] + y * cell_vecs[1][2] + z * cell_vecs[2][2]
            elif "alat" in ph:
                m = _re.search(r"alat\s*=\s*([-+0-9Ee\.]+)", ph)
                alat_p = float(m.group(1)) if m else (alat_bohr or _find_last_alat_bohr(lines))
                if not alat_p:
                    raise ValueError("alat not found for ATOMIC_POSITIONS")
                sc = alat_p * BOHR_TO_ANG
                rx, ry, rz = x * sc, y * sc, z * sc
            elif "bohr" in ph:
                rx, ry, rz = x * BOHR_TO_ANG, y * BOHR_TO_ANG, z * BOHR_TO_ANG
            else:
                # assume angstrom
                rx, ry, rz = x, y, z

            if rest:
                out_pos_lines.append(f"{sym} {rx:.10f} {ry:.10f} {rz:.10f} " + " ".join(rest))
            else:
                out_pos_lines.append(f"{sym} {rx:.10f} {ry:.10f} {rz:.10f}")

        new_cell = CardBlock(
            header="CELL_PARAMETERS {angstrom}",
            lines=[f"{v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell_vecs],
        )
        new_pos = CardBlock(
            header="ATOMIC_POSITIONS {angstrom}",
            lines=out_pos_lines,
        )
        return new_cell, new_pos

    try:
        cell, pos = _normalize_cell_and_pos_to_angstrom(cell, pos)
    except Exception:
        # non-fatal; keep original cards if normalization fails
        pass

    return cell, pos


def patch_qe_input_geometry(in_path: Path, cell_card: "CardBlock", pos_card: "CardBlock") -> bool:
    """
    Patch an existing QE input file to use the given CELL_PARAMETERS and ATOMIC_POSITIONS.
    Also sets ibrav=0 and removes a/b/c/celldm/cos* if present (to avoid conflicts).
    Creates a .bak backup the first time.
    """
    try:
        original = in_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"ERROR reading {in_path}: {e}")
        return False

    try:
        geom = parse_qe_input(in_path)
    except Exception as e:
        print(f"ERROR parsing {in_path}: {e}")
        return False

    # Backup once
    bak = in_path.with_suffix(in_path.suffix + ".bak")
    try:
        if not bak.exists():
            bak.write_text(original, encoding="utf-8")
    except Exception:
        pass

    # Replace cards in-place if present, otherwise insert in a sensible location.
    new_cards: List[CardBlock] = []
    have_pos = False
    have_cell = False
    for c in geom.cards:
        h = c.header.strip().upper()
        if h.startswith("ATOMIC_POSITIONS"):
            new_cards.append(pos_card)
            have_pos = True
        elif h.startswith("CELL_PARAMETERS"):
            new_cards.append(cell_card)
            have_cell = True
        else:
            new_cards.append(c)

    if not have_pos:
        # Insert after ATOMIC_SPECIES if possible, else at end.
        insert_at = None
        for i, c in enumerate(new_cards):
            if c.header.strip().upper().startswith("ATOMIC_SPECIES"):
                insert_at = i + 1
                break
        if insert_at is None:
            insert_at = len(new_cards)
        new_cards.insert(insert_at, pos_card)

    if not have_cell:
        # Insert at end (QE accepts CELL_PARAMETERS late)
        new_cards.append(cell_card)

    geom.cards = new_cards

    # Force ibrav=0 and remove lattice parameter keys that belong to ibrav!=0.
    sysnl = geom.namelists.get("SYSTEM", {})
    # Normalize key as "ibrav"
    sysnl["ibrav"] = "0"
    # Remove conflicting keys
    for k in list(sysnl.keys()):
        kl = k.strip().lower()
        if kl in {"a", "b", "c", "cosab", "cosac", "cosbc"}:
            del sysnl[k]
        elif kl.startswith("celldm"):
            del sysnl[k]
    geom.namelists["SYSTEM"] = sysnl

    try:
        write_qe_input(in_path, list(geom.namelists.items()), geom.cards, annotate=False)
        return True
    except Exception as e:
        print(f"ERROR writing {in_path}: {e}")
        return False


def update_workflow_inputs_from_relax(workflow_root: Path) -> None:
    """
    Patch SCF / NSCF / BANDS pw.x inputs using the final geometry from the RELAX step.

    Supports both the old wizard naming (pw.relax.out, pw.scf.in, ...) and the
    "espresso.*" naming (espresso.log.opt, espresso.scf.in, ...).
    """
    root = Path(workflow_root).expanduser().resolve()

    # Try meta first (newer workflows)
    base: Optional[str] = None
    meta = root / "workflow_meta.json"
    if meta.exists():
        try:
            d = json.loads(meta.read_text())
            base = (d.get("file_base") or d.get("prefix") or "").strip() or None
        except Exception:
            base = None

    # Fallback: infer base from common filenames
    if not base:
        for cand in [
            root / "01_scf",
            root / "00_relax",
            root / "02_nscf_dos",
            root / "05_bands",
        ]:
            if cand.exists():
                for f in cand.glob("*.scf.in"):
                    base = f.name.split(".")[0]
                    break
                if base:
                    break
        if not base:
            # last resort: any <base>.opt.in
            relax_dir = root / "00_relax"
            if relax_dir.exists():
                for f in relax_dir.glob("*.opt.in"):
                    base = f.name.split(".")[0]
                    break

    relax_dir = root / "00_relax"
    if not relax_dir.exists():
        print(f"ERROR: relax folder not found: {relax_dir}")
        return

    # Relax output candidates (prefer stdout log file, not stderr)
    relax_out_candidates: List[Path] = []
    if base:
        relax_out_candidates += [
            relax_dir / f"{base}.log.opt",
            relax_dir / f"{base}.log.relax",
            relax_dir / f"{base}.log",
        ]
    relax_out_candidates += [
        relax_dir / "pw.relax.out",
        relax_dir / "pw.relax.log",
    ]
    # pick first existing
    out_file = next((p for p in relax_out_candidates if p.exists()), None)
    if out_file is None:
        # fall back to "any *.log.*" file (stdout) if present
        logs = sorted([p for p in relax_dir.glob("*.log*") if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
        out_file = logs[0] if logs else None

    if out_file is None or not out_file.exists():
        print("ERROR: relax output not found. Run RELAX first.")
        print(f"  Looked in: {relax_dir}")
        return

    cell_card, pos_card = extract_final_coordinates_from_pw_output(out_file)
    if cell_card is None or pos_card is None:
        print("ERROR: could not extract final CELL_PARAMETERS / ATOMIC_POSITIONS from relax output.")
        print("Tip: ensure relax finished and the output contains final CELL_PARAMETERS + ATOMIC_POSITIONS blocks.")
        return

    # Target input files to patch (patch what exists)
    targets: List[Path] = []

    def add_if_exists(p: Path) -> None:
        if p.exists() and p.is_file():
            targets.append(p)

    # SCF
    add_if_exists(root / "01_scf" / "pw.scf.in")
    if base:
        add_if_exists(root / "01_scf" / f"{base}.scf.in")

    # NSCF for DOS
    add_if_exists(root / "02_nscf_dos" / "pw.nscf_dos.in")
    if base:
        add_if_exists(root / "02_nscf_dos" / f"{base}.nscf.in")

    # Bands (pw.x)
    add_if_exists(root / "05_bands" / "pw.bands.in")
    if base:
        add_if_exists(root / "05_bands" / f"{base}.band.in")
        add_if_exists(root / "05_bands" / f"{base}.bands.in")

    if not targets:
        print("ERROR: no pw.x input files found to patch (SCF/NSCF/BANDS).")
        return

    patched_any = False
    for in_file in targets:
        try:
            bak = in_file.with_suffix(in_file.suffix + ".bak")
            if not bak.exists():
                shutil.copy2(in_file, bak)
            ok = patch_qe_input_geometry(in_file, cell_card=cell_card, pos_card=pos_card)
            if not ok:
                print(f"WARNING: could not patch: {in_file}")
                continue
            print(f"Updated geometry in: {in_file}")
            patched_any = True
        except Exception as e:
            print(f"WARNING: patch failed for {in_file}: {e}")

    if not patched_any:
        print("ERROR: geometry patching failed.")


def workflow_runner_interactive(default_root: Optional[Path] = None) -> None:
    """
    Run an existing QE wizard workflow step-by-step (or all at once).

    Supports both:
      - old naming: 00_relax/pw.relax.in + pw.relax.out
      - espresso naming: 00_relax/espresso.opt.in + espresso.log.opt / espresso.err.opt
    """
    print(hr("="))
    print("Quantum ESPRESSO workflow runner")
    print(hr("="))

    # If launched right after generating a workflow, the launcher passes the
    # workflow folder as a default. Still allow the user to override.
    default_root_str = str((default_root or Path(os.getcwd())).expanduser().resolve())
    root_in = ask("Workflow root", default_root_str).strip()
    root = Path(root_in).expanduser().resolve()

    if not root.exists():
        print(f"ERROR: folder not found: {root}")
        return

    mpi_default = os.environ.get("QE_LAUNCH")
    if not mpi_default:
        nprocs = os.environ.get("DFT_NPROCS", os.environ.get("NPROCS", "8"))
        rankfile = os.environ.get("QE_RANKFILE") or os.environ.get("DFT_RANKFILE")
        mpi_default = f"mpirun -np {nprocs} --map-by rankfile:file={rankfile}" if rankfile else f"mpirun -np {nprocs}"
    mpi = ask("MPI launcher (e.g., mpirun -np 4)", mpi_default).strip()
    pw = ask("pw.x executable", "pw.x").strip()
    dosx = ask("dos.x executable", "dos.x").strip()
    projwfc = ask("projwfc.x executable", "projwfc.x").strip()
    bandsx = ask("bands.x executable", "bands.x").strip()

    # Keep all program names in one place (runner uses this for optional steps
    # like phonons).  NOTE: older versions crashed with NameError: progs.
    progs: Dict[str, str] = {
        "pw": pw,
        "dos": dosx,
        "projwfc": projwfc,
        "bands": bandsx,
    }

    # Optional phonon executables (ask only if phonon step folders exist)
    if (root / "07_phonon_gamma").exists() or (root / "08_phonon_disp").exists():
        progs["ph"] = ask("ph.x executable", "ph.x").strip()
        progs["dynmat"] = ask("dynmat.x executable", "dynmat.x").strip()
        progs["q2r"] = ask("q2r.x executable", "q2r.x").strip()
        progs["matdyn"] = ask("matdyn.x executable", "matdyn.x").strip()

    # Load meta if present
    meta_path = root / "workflow_meta.json"
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            meta = {}

    base = (meta.get("file_base") or meta.get("prefix") or "").strip()
    if not base:
        # Try infer from filenames
        for pat in ["01_scf/*.scf.in", "00_relax/*.opt.in", "00_relax/*.in"]:
            for p in root.glob(pat):
                if p.name.endswith(".annotated.in"):
                    continue
                parts = p.name.split(".")
                if parts:
                    base = parts[0]
                    break
            if base:
                break
    if not base:
        base = ask("File prefix (for names like <prefix>.scf.in)", "espresso").strip() or "espresso"

    # Helper pickers
    def pick_existing(candidates: List[Path]) -> Path:
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]

    def cmd_split(exe: str, in_file: Path, log_file: Path, err_file: Path) -> str:
        # Show both stdout and stderr live, and save separately
        return f"{mpi} {exe} -in {in_file} 2> >(tee {err_file} >&2) | tee {log_file}"

    # Step file paths (prefer espresso naming; fall back to wizard naming)
    relax_dir = root / "00_relax"
    scf_dir = root / "01_scf"
    nscf_dir = root / "02_nscf_dos"
    dos_dir = root / "03_dos"
    pdos_dir = root / "04_projwfc"
    bands_dir = root / "05_bands"
    bands_post_dir = root / "06_bands_post"

    relax_in = pick_existing([relax_dir / f"{base}.opt.in", relax_dir / f"{base}.in", relax_dir / "pw.relax.in"])
    relax_log = pick_existing([relax_dir / f"{base}.log.opt", relax_dir / f"{base}.log.relax", relax_dir / "pw.relax.out"])
    relax_err = pick_existing([relax_dir / f"{base}.err.opt", relax_dir / f"{base}.err.relax", relax_dir / "pw.relax.err"])

    scf_in = pick_existing([scf_dir / f"{base}.scf.in", scf_dir / "pw.scf.in"])
    scf_log = pick_existing([scf_dir / f"{base}.log.scf", scf_dir / "pw.scf.out"])
    scf_err = pick_existing([scf_dir / f"{base}.err.scf", scf_dir / "pw.scf.err"])

    have_dos = nscf_dir.exists() and dos_dir.exists() and pdos_dir.exists()
    have_bands = bands_dir.exists() and bands_post_dir.exists()

    if have_dos:
        nscf_in = pick_existing([nscf_dir / f"{base}.nscf.in", nscf_dir / "pw.nscf_dos.in"])
        nscf_log = pick_existing([nscf_dir / f"{base}.log.nscf", nscf_dir / "pw.nscf_dos.out"])
        nscf_err = pick_existing([nscf_dir / f"{base}.err.nscf", nscf_dir / "pw.nscf_dos.err"])

        dos_in = pick_existing([dos_dir / f"{base}.dos.in", dos_dir / "dos.in"])
        dos_log = pick_existing([dos_dir / f"{base}.log.dos", dos_dir / "dos.out"])
        dos_err = pick_existing([dos_dir / f"{base}.err.dos", dos_dir / "dos.err"])

        pdos_in = pick_existing([pdos_dir / f"{base}.pdos.in", pdos_dir / "projwfc.in"])
        pdos_log = pick_existing([pdos_dir / f"{base}.log.pdos", pdos_dir / "projwfc.out"])
        pdos_err = pick_existing([pdos_dir / f"{base}.err.pdos", pdos_dir / "projwfc.err"])
    else:
        nscf_in = nscf_log = nscf_err = dos_in = dos_log = dos_err = pdos_in = pdos_log = pdos_err = None  # type: ignore

    if have_bands:
        bands_in = pick_existing([bands_dir / f"{base}.band.in", bands_dir / f"{base}.bands.in", bands_dir / "pw.bands.in"])
        bands_log = pick_existing([bands_dir / f"{base}.log.bands", bands_dir / "pw.bands.out"])
        bands_err = pick_existing([bands_dir / f"{base}.err.bands", bands_dir / "pw.bands.err"])

        bandsx_in = pick_existing([bands_post_dir / f"{base}.band.in", bands_post_dir / "bands.in"])
        bandsx_log = pick_existing([bands_post_dir / f"{base}.log.band", bands_post_dir / "bands.out"])
        bandsx_err = pick_existing([bands_post_dir / f"{base}.err.band", bands_post_dir / "bands.err"])
    else:
        bands_in = bands_log = bands_err = bandsx_in = bandsx_log = bandsx_err = None  # type: ignore

    # Define steps
    steps: List[Tuple[str, str, Path, Path, Path, str]] = []
    steps.append(("Relax (pw.x)", pw, relax_in, relax_log, relax_err, cmd_split(pw, relax_in, relax_log, relax_err)))
    steps.append(("SCF (pw.x)", pw, scf_in, scf_log, scf_err, cmd_split(pw, scf_in, scf_log, scf_err)))

    if have_dos and nscf_in and dos_in and pdos_in:
        steps.append(("NSCF for DOS (pw.x)", pw, nscf_in, nscf_log, nscf_err, cmd_split(pw, nscf_in, nscf_log, nscf_err)))
        steps.append(("DOS (dos.x)", dosx, dos_in, dos_log, dos_err, cmd_split(dosx, dos_in, dos_log, dos_err)))
        steps.append(("PDOS (projwfc.x)", projwfc, pdos_in, pdos_log, pdos_err, cmd_split(projwfc, pdos_in, pdos_log, pdos_err)))

    if have_bands and bands_in and bandsx_in:
        steps.append(("Bands (pw.x)", pw, bands_in, bands_log, bands_err, cmd_split(pw, bands_in, bands_log, bands_err)))
        steps.append(("Bands postproc (bands.x)", bandsx, bandsx_in, bandsx_log, bandsx_err, cmd_split(bandsx, bandsx_in, bandsx_log, bandsx_err)))

    # Optional phonons
    ph = progs.get("ph", "ph.x")
    dynmat = progs.get("dynmat", "dynmat.x")
    q2r = progs.get("q2r", "q2r.x")
    matdyn = progs.get("matdyn", "matdyn.x")

    if (root / "07_phonon_gamma").exists():
        ph_in = root / "07_phonon_gamma" / f"{base}.phonon.in"
        ph_log = root / "07_phonon_gamma" / f"{base}.log.phonon"
        ph_err = root / "07_phonon_gamma" / f"{base}.err.phonon"
        steps.append(("Phonons Γ (ph.x)", ph, ph_in, ph_log, ph_err, cmd_split(ph, ph_in, ph_log, ph_err)))

    if (root / "08_dynmat").exists():
        dm_in = root / "08_dynmat" / f"{base}.dynmat.in"
        dm_log = root / "08_dynmat" / f"{base}.log.dynmat"
        dm_err = root / "08_dynmat" / f"{base}.err.dynmat"
        steps.append(("Dynmat (dynmat.x)", dynmat, dm_in, dm_log, dm_err, cmd_split(dynmat, dm_in, dm_log, dm_err)))

    if (root / "09_phdisp").exists():
        pd_in = root / "09_phdisp" / f"{base}.phdisp.in"
        pd_log = root / "09_phdisp" / f"{base}.log.phdisp"
        pd_err = root / "09_phdisp" / f"{base}.err.phdisp"
        steps.append(("Phonon dispersion (ph.x)", ph, pd_in, pd_log, pd_err, cmd_split(ph, pd_in, pd_log, pd_err)))


    if (root / "10_q2r").exists():
        q2r_in = root / "10_q2r" / f"{base}.q2r.in"
        q2r_log = root / "10_q2r" / f"{base}.log.q2r"
        q2r_err = root / "10_q2r" / f"{base}.err.q2r"
        steps.append(("q2r (q2r.x)", q2r, q2r_in, q2r_log, q2r_err, cmd_split(q2r, q2r_in, q2r_log, q2r_err)))

    if (root / "11_matdyn").exists():
        md_in = find_first([
            root / "11_matdyn" / f"{base}.md.in",
            root / "11_matdyn" / f"{base}.md_dos.in",
        ])
        if md_in:
            md_log = md_in.with_name(f"{base}.log.md")
            md_err = md_in.with_name(f"{base}.err.md")
            steps.append(("Matdyn DOS (matdyn.x)", matdyn, md_in, md_log, md_err, cmd_split(matdyn, md_in, md_log, md_err)))

        md_band_in = find_first([
            root / "11_matdyn" / f"{base}.md_band.in",
        ])
        if md_band_in:
            md_band_log = md_band_in.with_name(f"{base}.log.md_band")
            md_band_err = md_band_in.with_name(f"{base}.err.md_band")
            steps.append(("Matdyn band (matdyn.x)", matdyn, md_band_in, md_band_log, md_band_err, cmd_split(matdyn, md_band_in, md_band_log, md_band_err)))




    def print_status() -> None:
        print(hr("-"))
        print(f"Workflow root: {root}")
        print(f"MPI: {mpi}")
        print("Steps:")
        for i, (title, _exe, _inp, out_log, _out_err, _cmd) in enumerate(steps, 1):
            st = "done" if out_log.exists() and out_log.stat().st_size > 0 else "not run"
            print(f"  {i}) {title} -> {out_log} ({st})")
        print(hr("-"))

    def run_one(step_idx: int) -> None:
        title, _exe, inp, out_log, out_err, cmd = steps[step_idx]
        if not inp.exists():
            print(f"ERROR: input not found: {inp}")
            return
        out_log.parent.mkdir(parents=True, exist_ok=True)
        out_err.parent.mkdir(parents=True, exist_ok=True)
        print(hr("="))
        print(f"Running: {title}")
        print(f"$ {cmd}")
        print(hr("="))
        _bash_run_pipefail(cmd, cwd=root)

    while True:
        print_status()
        print("Actions:")
        print("  a) Run ALL steps in order")
        print("  u) Update SCF/NSCF/BANDS inputs from RELAX final coordinates (patch geometry)")
        print("  q) Back to launcher")
        sel = ask("Select step number / a / u / q", "q").strip().lower()

        if sel in {"q", "quit", "exit"}:
            return
        if sel in {"u"}:
            update_workflow_inputs_from_relax(root)
            continue
        if sel in {"a"}:
            for i in range(len(steps)):
                run_one(i)
            continue
        if sel.isdigit():
            n = int(sel)
            if 1 <= n <= len(steps):
                run_one(n - 1)
            else:
                print("Invalid step number.")
            continue

        print("Invalid selection.")


def doc_explorer(docs: QEDocs, auto: bool = False) -> None:
    print(hr("="))
    print("QE Doc Explorer")
    print("Search variables across QE docs (cached).")
    print("Examples:")
    print("  pw.x                  (list ALL documented variables for pw.x)")
    print("  dos.x                 (list ALL documented variables for dos.x)")
    print("  calculation           (search all common programs)")
    print("  pw.x calculation      (restrict search to pw.x)")
    print("  :pw calculation       (show exact variable from pw.x)")
    print("Commands: q quit, help, ls, :limit N (0=all), :pw VAR")
    print(hr("="))

    def resolve_program(token: str) -> Optional[str]:
        t = token.strip()
        if not t:
            return None
        alias = {"pw": "pw.x", "dos": "dos.x", "proj": "projwfc.x", "bands": "bands.x", "ph": "ph.x", "pp": "pp.x", "neb": "neb.x"}
        t_low = t.lower()
        if t_low in alias:
            return alias[t_low]
        if not t_low.endswith(".x"):
            t2 = t_low + ".x"
        else:
            t2 = t_low
        idx = docs.build_index()
        if t2 in idx:
            return t2
        return None

    # How many matches to print when listing search results.
    # Set to 0 to print ALL matches.
    limit = 30

    while True:
        q = ask("search", "", auto=False).strip()
        if not q:
            continue

        # convenience quit commands
        if q in (":q", "q", "quit", "exit"):
            return

        # help
        if q in (":help", "help"):
            print("Commands:")
            print("  q / :q            quit")
            print("  ls / :ls          list available programs in the doc index")
            print("  :limit N          show up to N matches (default 30)")
            print("  :limit 0          show all matches")
            print("  :pw VAR           show exact variable VAR from pw.x (same for :dos/:ph/:pp/:neb/:bands/:proj)")
            print("Search syntax:")
            print("  pw.x              list ALL documented variables for pw.x (same for dos.x, ph.x, neb.x, ...)")
            print("  KEYWORD           search across common programs (pw.x, dos.x, projwfc.x, bands.x, ...)")
            print("  pw.x KEYWORD      restrict search to a program (aliases: pw, dos, proj, bands, ph, pp, neb)")
            print("Notes:")
            print("  If you get suspiciously few/no results, try running with --refresh-cache to re-download docs.")
            continue

        # list programs
        if q in (":ls", "ls"):
            progs = sorted(docs.build_index().keys())
            print(f"Programs in index ({len(progs)}):")
            print("  " + ", ".join(progs))
            continue

        # set match display limit
        mlim = re.match(r"^(?::)?limit(?:\s+(.+))?$", q, flags=re.IGNORECASE)
        if mlim:
            arg = (mlim.group(1) or "").strip()
            if not arg:
                print(f"Current match display limit: {limit} (0 means 'show all')")
                continue
            if arg.lower() in ("all", "0", "none", "inf", "infinite"):
                limit = 0
                print("Match display limit set to: ALL")
                continue
            try:
                n = int(arg)
                if n < 0:
                    raise ValueError
                limit = n
                print(f"Match display limit set to: {limit if limit != 0 else 'ALL'}")
            except Exception:
                print("Usage: :limit N  (N=0 for all)")
            continue

        # Explicit show command: :pw VAR  or  :pw.x VAR
        mcmd = re.match(r"^:([A-Za-z0-9_\.]+)\s+(.+)$", q)
        if mcmd:
            prog = resolve_program(mcmd.group(1))
            var = mcmd.group(2).strip()
            if not prog:
                print("Unknown program. Try 'ls'.")
                continue
            show_var(docs, prog, var)
            continue

        
        # If the query is just a program token (e.g. "dos.x" or "pw"), list all variables for that program.
        # This is a common expectation when exploring docs interactively.
        prog_only = resolve_program(q) if len(q.split()) == 1 else None
        if prog_only:
            try:
                all_vars = docs.list_docvars(prog_only)
            except Exception as e:
                print(f"Error: {e}")
                continue
            all_vars.sort(key=lambda dv: (dv.namelist.lower(), dv.name.lower()))
            show_n = len(all_vars) if limit == 0 else min(limit, len(all_vars))
            print(f"{prog_only}: {len(all_vars)} documented variables:")
            for i, dv in enumerate(all_vars[:show_n], 1):
                dflt = dv.default if dv.default else "-"
                print(f"  {i}) [&{dv.namelist}] {dv.name} (Default: {dflt})")
            if len(all_vars) > show_n:
                print(f"  ... (showing first {show_n}). Use ':limit 0' to show all.")
            if show_n > 0 and ask_yes_no("View one?", default=False):
                idxn = ask_int("Select number", 1, minv=1, maxv=show_n)
                dv = all_vars[idxn - 1]
                show_var(docs, dv.program, dv.name)
            continue

# program-filtered search: "pw.x keyword"
        toks = q.split()
        prog = resolve_program(toks[0]) if len(toks) >= 2 else None
        if prog:
            keyword = " ".join(toks[1:]).strip()
            matches = docs.find_vars(keyword, programs=[prog])
        else:
            matches = docs.find_vars(q)

        if not matches:
            print("No matches.")
            continue

        show_n = len(matches) if limit == 0 else min(limit, len(matches))
        print(f"Found {len(matches)} matches:")
        for i, dv in enumerate(matches[:show_n], 1):
            dflt = dv.default if dv.default else "-"
            print(f"  {i}) [{dv.program} &{dv.namelist}] {dv.name} (Default: {dflt})")
        if len(matches) > show_n:
            print(f"  ... (showing first {show_n}). Use ':limit 0' to show all.")

        if ask_yes_no("View one?", default=False):
            idxn = ask_int("Select number", 1, minv=1, maxv=show_n)
            dv = matches[idxn - 1]
            show_var(docs, dv.program, dv.name)
def show_var(docs: QEDocs, program: str, var: str) -> None:
    try:
        dv = docs.get_var(program, var)
    except Exception as e:
        print(f"Error: {e}")
        return
    if not dv:
        print("Not found.")
        return
    print(hr("-"))
    print(f"{dv.program} :: &{dv.namelist} :: {dv.name} [{dv.vtype}]")
    if dv.default:
        print(f"Default: {dv.default}")
    if dv.description:
        print("Description:")
        print(dv.description)
    if dv.options:
        print("Options (value → meaning):")
        def _opt_key(x: str) -> Any:
            xs = str(x).strip("'\"")
            try:
                return (0, int(xs))
            except Exception:
                return (1, xs.lower())
        for i, k in enumerate(sorted(dv.options.keys(), key=_opt_key)):
            if i >= 50:
                print("  ...")
                break
            print(f"  {k}: {dv.options[k]}")
    print(hr("-"))


# -----------------------------
# Main
# -----------------------------


def export_options_db(docs: QEDocs, out_json: Path, programs: Optional[List[str]] = None) -> None:
    """Export parsed QE variable option maps to a JSON file.

    Produces a compact database you can reuse offline for auto-suggestions.
    """
    index = docs.build_index()

    if programs:
        wanted = {p.strip() for p in programs if p.strip()}
        index = {k: v for k, v in index.items() if k in wanted}

    data: Dict[str, Any] = {
        "_meta": {
            "source": "quantum-espresso.org input-data-description (or local docs)",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "programs": sorted(index.keys()),
            "parser_version": DOC_PARSER_VERSION,
        },
        "programs": {},
    }

    for prog in sorted(index.keys()):
        try:
            vars_list = docs.list_docvars(prog)
        except Exception as e:
            eprint(f"WARNING: skipping {prog}: {e}")
            continue

        prog_dict: Dict[str, Any] = {}
        for dv in vars_list:
            prog_dict[dv.name] = {
                "namelist": dv.namelist,
                "type": dv.vtype,
                "default": dv.default,
                "options": dv.options,
                "description": dv.description,
            }
        data["programs"][prog] = prog_dict

    out_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote options DB to: {out_json}")


# ============================================================
# QE input file editor (online/offline doc suggestions)
# ============================================================

@dataclass
class QEParsedInput:
    path: Path
    program: str
    kind: str
    preamble_lines: List[str]
    namelists: Dict[str, Dict[str, str]]          # NL -> {var -> value(raw)}
    namelist_order: List[str]
    tail_lines: List[str]


def _strip_inline_comment_qe(line: str) -> str:
    """
    Strip QE/Fortran-style inline comments.
    QE commonly uses '!' for comments; we also treat a leading '#' as comment.
    We do NOT strip comment markers inside single quotes.
    """
    s = line.rstrip("\n")
    ls = s.lstrip()
    if ls.startswith("#"):
        return ""
    out: List[str] = []
    in_quote = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "'":
            in_quote = not in_quote
            out.append(ch)
            i += 1
            continue
        if (not in_quote) and ch == "!":
            break
        out.append(ch)
        i += 1
    return "".join(out).rstrip()


def _split_fortran_assignments(blob: str) -> List[str]:
    """
    Split a namelist content blob into assignment chunks on commas, but only when
    not inside quotes and not inside parentheses (for indices like (1,2)).
    """
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    in_quote = False
    for ch in blob:
        if ch == "'":
            in_quote = not in_quote
            buf.append(ch)
            continue
        if not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
                continue
        buf.append(ch)
    seg = "".join(buf).strip()
    if seg:
        parts.append(seg)
    return parts


def parse_qe_input_file(path: Path) -> QEParsedInput:
    """
    Parse a QE input file into:
      - preamble lines (before the first namelist)
      - namelists (CONTROL/SYSTEM/..., DOS/PROJWFC/BANDS/...)
      - tail lines (cards, and anything after the last namelist)

    Important:
      QE inputs frequently contain blank/comment lines between namelists.
      Older versions of this parser stopped after the *first* namelist if they
      encountered a blank line, so only &CONTROL was detected. This version
      keeps scanning for additional namelists until it hits a real card/tail line.
    """
    raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    preamble: List[str] = []
    tail: List[str] = []
    namelists: Dict[str, Dict[str, str]] = {}
    order: List[str] = []

    i = 0
    seen_first_nl = False

    nl_header_re = re.compile(r"^\s*&\s*([A-Za-z0-9_]+)")

    while i < len(raw_lines):
        line = raw_lines[i]
        m = nl_header_re.match(line)
        if m:
            seen_first_nl = True
            nl_name = m.group(1).strip().upper()
            order.append(nl_name)
            i += 1

            content_lines: List[str] = []
            while i < len(raw_lines):
                l2 = _strip_inline_comment_qe(raw_lines[i])
                s2 = l2.strip()
                if not s2:
                    i += 1
                    continue
                if s2 == "/" or s2.upper().startswith("&END"):
                    i += 1
                    break
                # handle "/"" at end of line: "... /"
                if s2.endswith("/"):
                    before = l2.rsplit("/", 1)[0]
                    if before.strip():
                        content_lines.append(before)
                    i += 1
                    break
                content_lines.append(l2)
                i += 1

            blob = ",".join(content_lines)
            assigns = _split_fortran_assignments(blob)

            d: Dict[str, str] = {}
            for seg in assigns:
                if "=" not in seg:
                    continue
                var, val = seg.split("=", 1)
                var = var.strip()
                val = val.strip()
                if not var:
                    continue
                if val.endswith(","):
                    val = val[:-1].strip()
                if val:
                    d[var] = val
            namelists[nl_name] = d
            continue

        # Not a namelist header
        if not seen_first_nl:
            preamble.append(line)
            i += 1
            continue

        # After we have seen at least one namelist, allow blank/comment separator lines.
        s = _strip_inline_comment_qe(line).strip()
        if not s:
            i += 1
            continue

        # First "real" non-namelist, non-blank line => tail starts here.
        tail = raw_lines[i:]
        break
    else:
        tail = []

    # Detect program + kind
    program = detect_program_from_namelists(order, path.name)
    kind = detect_kind_from_parsed(program, namelists, path.name)

    return QEParsedInput(
        path=path,
        program=program,
        kind=kind,
        preamble_lines=preamble,
        namelists=namelists,
        namelist_order=order,
        tail_lines=tail,
    )


def detect_program_from_namelists(namelist_order: List[str], filename: str = "") -> str:
    s = {n.upper() for n in namelist_order}
    fn = filename.lower()

    # Filename hints
    if "dos" in fn and ("dos.x" in fn or fn.endswith("dos.in")):
        return "dos.x"
    if "projwfc" in fn:
        return "projwfc.x"
    if "bands" in fn and "pw" not in fn:
        return "bands.x"

    # Namelist-based detection
    if any(x in s for x in ["CONTROL", "SYSTEM", "ELECTRONS", "IONS", "CELL"]):
        return "pw.x"
    if "DOS" in s:
        return "dos.x"
    if "PROJWFC" in s:
        return "projwfc.x"
    if "BANDS" in s:
        return "bands.x"
    if "INPUTPH" in s:
        return "ph.x"
    if "INPUTPP" in s:
        return "pp.x"
    if "PATH" in s:
        return "neb.x"
    return "unknown"


def detect_kind_from_parsed(program: str, namelists: Dict[str, Dict[str, str]], filename: str = "") -> str:
    fn = filename.lower()
    if program == "pw.x":
        ctrl = namelists.get("CONTROL", {})
        calc = strip_quotes(ctrl.get("calculation", "")).strip().lower()
        if calc:
            return calc
        # heuristics by filename
        for k in ["vc-relax", "relax", "scf", "nscf", "bands", "md"]:
            if k.replace("-", "") in fn.replace("-", ""):
                return k
        return "pw"
    if program == "dos.x":
        return "dos"
    if program == "projwfc.x":
        return "projwfc"
    if program == "bands.x":
        return "bands_post"
    if program == "ph.x":
        return "ph"
    if program == "neb.x":
        return "neb"
    return "unknown"


def write_qe_parsed_input(parsed: QEParsedInput, out_path: Path) -> None:
    """
    Write a QE input file from parsed structure.
    Cards/tail lines are preserved exactly as read.
    """
    out_lines: List[str] = []
    out_lines.extend(parsed.preamble_lines)

    if out_lines and out_lines[-1].strip():
        out_lines.append("")

    for nl in parsed.namelist_order:
        out_lines.append(f"&{nl}")
        vars_map = parsed.namelists.get(nl, {})
        for var, val in vars_map.items():
            out_lines.append(f"  {var} = {val},")
        out_lines.append("/")
        out_lines.append("")

    # tail (cards etc.)
    out_lines.extend(parsed.tail_lines)
    out_path.write_text("\n".join(out_lines).rstrip() + "\n", encoding="utf-8")


def load_qe_options_db(path: Path) -> Dict[str, Any]:
    """
    Load QE options DB JSON produced by --export-options-db.
    Returns dict with at least {"programs": {...}}.
    """
    if not path.exists():
        return {"programs": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("programs"), dict):
            return data
    except Exception:
        pass
    return {"programs": {}}


def _qe_lookup_db_var(options_db: Dict[str, Any], program: str, varname: str) -> Optional[Dict[str, Any]]:
    prog = (options_db.get("programs") or {}).get(program)
    if not isinstance(prog, dict):
        return None
    # case-insensitive lookup
    target = varname.strip().lower()
    if target in {k.lower(): k for k in prog.keys()}:
        # build mapping once
        pass
    for k, v in prog.items():
        if str(k).strip().lower() == target or str(k).split("(", 1)[0].strip().lower() == target.split("(", 1)[0]:
            if isinstance(v, dict):
                return v
    return None


def _format_value_for_qe_type(vtype: str, val: str) -> str:
    vt = (vtype or "").strip().upper()
    v = val.strip()
    if not v:
        return v

    if vt.startswith("CHARACTER"):
        # ensure single quotes
        if (v.startswith("'") and v.endswith("'")) or (v.startswith('"') and v.endswith('"')):
            return v
        return f"'{v}'"
    if vt.startswith("LOGICAL"):
        vv = v.strip().lower()
        if vv in [".true.", "true", "t", "yes", "y", "1"]:
            return ".true."
        if vv in [".false.", "false", "f", "no", "n", "0"]:
            return ".false."
        return v
    return v


def _options_to_menu(options: Dict[str, str]) -> List[Tuple[str, str]]:
    """
    Convert options dict {value: meaning} into a stable menu list.
    """
    items: List[Tuple[str, str]] = []
    for k in sorted(options.keys(), key=lambda x: (len(str(x)), str(x).lower())):
        meaning = options.get(k, "") or ""
        meaning = " ".join(meaning.split())
        if len(meaning) > 90:
            meaning = meaning[:87] + "..."
        items.append((str(k), meaning))
    return items


def choose_from_options_map(varname: str, options: Dict[str, str]) -> str:
    """
    Interactive chooser with optional filtering for large option maps.
    Returns chosen option value (string).
    """
    menu = _options_to_menu(options)
    if not menu:
        return ""

    while True:
        if len(menu) > 50:
            filt = ask(f"Filter options for {varname} (substring in value/meaning) [blank=first 50]", "", auto=False).strip()
            if filt:
                f = filt.lower()
                filtered = [(v, m) for (v, m) in menu if f in v.lower() or f in (m or "").lower()]
                if not filtered:
                    print("No matches. Try another filter.")
                    continue
                view = filtered[:50]
            else:
                view = menu[:50]
        else:
            view = menu

        opts_display = [f"{v}  —  {m}" if m else v for (v, m) in view]
        opts_display.append("Manual entry")
        choice_idx = choose_index(f"Select value for {varname}", opts_display, default_index=0)
        if choice_idx == len(opts_display) - 1:
            return ask(f"Enter value for {varname}", "", auto=False).strip()
        return view[choice_idx][0]


def choose_index(prompt: str, options: Sequence[str], default_index: int = 0) -> int:
    """
    Like choose(), but returns index.
    """
    if not options:
        raise ValueError("No options provided")
    for i, opt in enumerate(options, start=1):
        print(f"  {i:2d}) {opt}")
    while True:
        raw = ask(prompt, str(default_index + 1), auto=False).strip()
        if not raw:
            return default_index
        try:
            k = int(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if 1 <= k <= len(options):
            return k - 1
        print(f"Please choose 1..{len(options)}")



def qe_edit_input_interactive(
    path: Path,
    docs: QEDocs,
    options_db: Dict[str, Any],
    inplace: bool = False,
    output: Optional[Path] = None,
    auto: bool = False,
) -> None:
    """
    Interactive editor for an existing QE input.

    What you can edit:
      - All namelist variables (&CONTROL, &SYSTEM, &ELECTRONS, &IONS, &CELL, ...)
      - Common cards:
          * ATOMIC_SPECIES   (including UPF selection from pseudo_dir)
          * ATOMIC_POSITIONS
          * K_POINTS
          * CELL_PARAMETERS

    Preference order for suggestions (for namelist variables):
      1) options_db (qe_options_db.json)  [offline, fast, user-maintained]
      2) docs (PDF/local/online)          [fallback only if DB is missing]
    """
    path = path.expanduser().resolve()
    parsed = parse_qe_input_file(path)
    prog = parsed.program

    # Parse cards using the more "QE-like" parser (handles ATOMIC_SPECIES/K_POINTS/etc.)
    geom_for_cards: Optional[QEGeometry] = None
    try:
        geom_for_cards = parse_qe_input(path)
        cards: List[CardBlock] = [CardBlock(header=c.header, lines=list(c.lines)) for c in geom_for_cards.cards]
    except Exception:
        cards = []
        geom_for_cards = None

    print(hr("="))
    print(f"QE input editor: {path}")
    print(f"Detected program: {prog}   kind: {parsed.kind}")
    print("Tip: type 'h' for help. Type 'cards' to edit ATOMIC_SPECIES/K_POINTS/etc.")

    # -------------------------
    # Lazy docs fetch (fallback)
    # -------------------------
    docs_ok = False
    docs_tried = False

    def ensure_docs() -> bool:
        nonlocal docs_ok, docs_tried
        if docs_ok:
            return True
        if docs_tried:
            return False
        docs_tried = True
        if prog == "unknown":
            return False
        try:
            docs.ensure_program_db(prog)
            docs_ok = True
            return True
        except Exception:
            docs_ok = False
            return False

    def get_doc_entry(varname: str) -> Tuple[str, str, str, Dict[str, str], str]:
        """
        Return (namelist, vtype, default, options_map, description)
        """
        # Prefer offline DB
        if prog != "unknown":
            dbv = _qe_lookup_db_var(options_db, prog, varname)
            if dbv:
                namelist = str(dbv.get("namelist", ""))
                vtype = str(dbv.get("type", ""))
                default = str(dbv.get("default", ""))
                desc = str(dbv.get("description", "") or "")[:800]
                opts = dbv.get("options") or {}
                if isinstance(opts, dict):
                    return namelist, vtype, default, {str(k): str(v) for k, v in opts.items()}, desc
                return namelist, vtype, default, {}, desc

        # Fallback to docs (may require online fetch)
        if ensure_docs():
            try:
                dv = docs.get_var(prog, varname)  # type: ignore[arg-type]
            except Exception:
                dv = None
            if dv:
                desc = ""
                try:
                    desc = docs.get_description(prog, varname)  # type: ignore[arg-type]
                except Exception:
                    desc = ""
                return dv.namelist, dv.vtype, dv.default, (dv.options or {}), (desc or "")[:800]

        return "", "", "", {}, ""

    # -------------------------
    # Build editable variable list
    # -------------------------
    entries: List[Tuple[str, str, str]] = []  # (namelist, var, value)
    for nl, kv in parsed.namelists.items():
        for k, v in kv.items():
            entries.append((nl, k, v))
    entries.sort(key=lambda x: (x[0], x[1]))

    dirty = False

    def summarize_entries() -> None:
        print(hr("-"))
        if not entries:
            print("(No namelist variables found.)")
            return
        print("Namelist variables found:")
        for i, (nl, k, v) in enumerate(entries, start=1):
            print(f"  {i:3d}. &{nl:<10} {k:<24} = {v}")

    def list_cards() -> List[CardBlock]:
        return cards[:]  # shallow copy

    def summarize_cards() -> None:
        print(hr("-"))
        if not cards:
            print("(No cards found: ATOMIC_SPECIES / ATOMIC_POSITIONS / K_POINTS / ...)")
            return
        print("Cards found:")
        for i, c in enumerate(cards, start=1):
            h = c.header.strip()
            n = len([x for x in c.lines if x.strip()])
            print(f"  {i:3d}. {h}   ({n} line{'s' if n != 1 else ''})")

    def get_card_by_name(name: str) -> Optional[CardBlock]:
        for c in cards:
            if c.name.upper() == name.upper():
                return c
        return None

    def _card_kind_from_header(header: str) -> str:
        # Extract {kind} or second token
        h = header.strip()
        m = re.search(r"\{([^}]+)\}", h)
        if m:
            return m.group(1).strip().lower()
        parts = h.split()
        if len(parts) >= 2:
            return parts[1].strip().lower()
        return ""

    def _pick_pseudo_file(pseudo_dir: Path, symbol: str, current: str) -> str:
        # List all UPF-like files
        files: List[str] = []
        try:
            for p in pseudo_dir.iterdir():
                if not p.is_file():
                    continue
                if p.suffix.lower() == ".upf" or p.name.lower().endswith(".upf"):
                    files.append(p.name)
        except Exception:
            files = []

        if not files:
            print(f"WARNING: no *.UPF files found in {pseudo_dir}")
            return ask("Enter pseudopotential filename (as in pseudo_dir)", current, auto=False).strip() or current

        sym = symbol.strip().lower()
        preferred = [f for f in files if f.lower().startswith((sym + ".", sym + "_", sym + "-"))]
        others = [f for f in files if f not in preferred]
        menu = preferred + others
        # put current first if present
        if current in menu:
            menu.remove(current)
            menu = [current] + menu

        menu2 = ["<keep current>", "<type manually>"] + menu
        sel = choose(f"Select UPF for {symbol} (pseudo_dir={pseudo_dir})", menu2, 0, auto=False)
        if sel == "<keep current>":
            return current
        if sel == "<type manually>":
            return ask("Enter pseudopotential filename (as in pseudo_dir)", current, auto=False).strip() or current
        return sel

    def edit_atomic_species() -> None:
        nonlocal dirty
        card = get_card_by_name("ATOMIC_SPECIES")
        if not card:
            print("No ATOMIC_SPECIES card found in this input.")
            return

        # get pseudo_dir from &CONTROL if possible
        ctrl = parsed.namelists.get("CONTROL", {})
        pseudo_dir_raw = ctrl.get("pseudo_dir", "")
        pseudo_dir_path: Optional[Path] = None
        if pseudo_dir_raw:
            try:
                pseudo_dir_path = Path(strip_quotes(pseudo_dir_raw)).expanduser()
            except Exception:
                pseudo_dir_path = None

        while True:
            print(hr("="))
            print("ATOMIC_SPECIES editor")
            if pseudo_dir_path:
                print(f"pseudo_dir (from &CONTROL) = {pseudo_dir_path}")
            else:
                print("pseudo_dir is not set (or could not be parsed).")

            # parse species lines
            species: List[Tuple[str, str, str]] = []
            for ln in card.lines:
                if not ln.strip():
                    continue
                parts = ln.split()
                if len(parts) >= 3:
                    species.append((parts[0], parts[1], parts[2]))
                else:
                    species.append((ln.strip(), "", ""))

            for i, (sym, mass, pseudo) in enumerate(species, start=1):
                if mass and pseudo:
                    print(f"  {i:2d}) {sym:<3s}  mass={mass:<10s}  pseudo={pseudo}")
                else:
                    print(f"  {i:2d}) {sym}")

            print("Commands: number=edit species, 'p'=set pseudo_dir, 'q'=back")
            cmd = input("species> ").strip().lower()
            if cmd in ("q", "quit", "back"):
                return
            if cmd == "p":
                new_pd = ask("pseudo_dir path", str(pseudo_dir_path or ""), auto=False).strip()
                if new_pd:
                    pseudo_dir_path = Path(new_pd).expanduser()
                    # store back into &CONTROL (quoted)
                    parsed.namelists.setdefault("CONTROL", {})["pseudo_dir"] = qe_str(str(pseudo_dir_path))
                    # update entries if pseudo_dir exists there
                    for ii, (nl, k, v) in enumerate(entries):
                        if nl.upper() == "CONTROL" and k.lower() == "pseudo_dir":
                            entries[ii] = (nl, k, parsed.namelists["CONTROL"]["pseudo_dir"])
                    dirty = True
                continue
            if not cmd.isdigit():
                print("Enter a number, 'p', or 'q'.")
                continue
            idx = int(cmd)
            if idx < 1 or idx > len(species):
                print("Out of range.")
                continue

            sym, mass, pseudo = species[idx - 1]
            if not (mass and pseudo):
                # free-form edit
                new_line = ask("New ATOMIC_SPECIES line", card.lines[idx - 1], auto=False).strip()
                if new_line:
                    card.lines[idx - 1] = new_line
                    dirty = True
                continue

            print(hr("-"))
            print(f"Editing species: {sym}  mass={mass}  pseudo={pseudo}")
            action = choose("Select what to edit:", ["pseudopotential (UPF)", "mass", "edit whole line", "back"], 0, auto=False)
            if action == "back":
                continue

            if action == "mass":
                new_mass = ask("New mass", mass, auto=False).strip()
                if new_mass:
                    mass = new_mass
                    card.lines[idx - 1] = f"{sym}  {mass}  {pseudo}"
                    dirty = True
                continue

            if action == "pseudopotential (UPF)":
                if not pseudo_dir_path:
                    pd = ask("pseudo_dir path (directory with UPF files)", "", auto=False).strip()
                    if pd:
                        pseudo_dir_path = Path(pd).expanduser()
                        parsed.namelists.setdefault("CONTROL", {})["pseudo_dir"] = qe_str(str(pseudo_dir_path))
                        dirty = True

                if pseudo_dir_path and pseudo_dir_path.exists() and pseudo_dir_path.is_dir():
                    pseudo = _pick_pseudo_file(pseudo_dir_path, sym, pseudo)
                else:
                    pseudo = ask("Enter UPF filename (as in pseudo_dir)", pseudo, auto=False).strip() or pseudo

                card.lines[idx - 1] = f"{sym}  {mass}  {pseudo}"
                dirty = True
                continue

            if action == "edit whole line":
                new_line = ask("New ATOMIC_SPECIES line", card.lines[idx - 1], auto=False).strip()
                if new_line:
                    card.lines[idx - 1] = new_line
                    dirty = True
                continue

    def edit_atomic_positions() -> None:
        nonlocal dirty
        card = get_card_by_name("ATOMIC_POSITIONS")
        if not card:
            print("No ATOMIC_POSITIONS card found in this input.")
            return

        while True:
            print(hr("="))
            print(f"ATOMIC_POSITIONS editor   [{card.header.strip()}]")
            if not card.lines:
                print("(No atomic positions lines.)")
            else:
                for i, ln in enumerate(card.lines, start=1):
                    print(f"  {i:3d}) {ln}")

            print("Commands: number=edit line, 'q'=back")
            cmd = input("pos> ").strip().lower()
            if cmd in ("q", "quit", "back"):
                return
            if not cmd.isdigit():
                print("Enter a line number or 'q'.")
                continue
            idx = int(cmd)
            if idx < 1 or idx > len(card.lines):
                print("Out of range.")
                continue
            old = card.lines[idx - 1]
            new = ask("New ATOMIC_POSITIONS line", old, auto=False).strip()
            if new and new != old:
                card.lines[idx - 1] = new
                dirty = True

    def edit_cell_parameters() -> None:
        nonlocal dirty
        card = get_card_by_name("CELL_PARAMETERS")
        if not card:
            print("No CELL_PARAMETERS card found in this input.")
            return

        while True:
            print(hr("="))
            print(f"CELL_PARAMETERS editor   [{card.header.strip()}]")
            for i, ln in enumerate(card.lines, start=1):
                print(f"  {i:2d}) {ln}")
            print("Commands: 1/2/3=edit line, 'q'=back")
            cmd = input("cell> ").strip().lower()
            if cmd in ("q", "quit", "back"):
                return
            if cmd in ("1", "2", "3"):
                idx = int(cmd) - 1
                if idx >= len(card.lines):
                    print("Line not present; cannot edit.")
                    continue
                old = card.lines[idx]
                new = ask("New CELL_PARAMETERS line", old, auto=False).strip()
                if new and new != old:
                    card.lines[idx] = new
                    dirty = True
                continue
            print("Enter 1/2/3 or 'q'.")

    def edit_k_points() -> None:
        nonlocal dirty, entries
        card = get_card_by_name("K_POINTS")
        if not card:
            print("No K_POINTS card found in this input.")
            return

        def _qe_logical_to_bool(raw: str) -> Optional[bool]:
            t = (raw or "").strip().lower()
            if t in (".true.", "true", "t", "1", "yes", "y"):
                return True
            if t in (".false.", "false", "f", "0", "no", "n"):
                return False
            return None

        def _upsert_var(nl: str, key: str, value: str) -> None:
            """Update/insert a namelist var in both parsed.namelists and the editable entries list."""
            nonlocal dirty, entries
            parsed.namelists.setdefault(nl, {})[key] = value

            for i, (nl0, k0, v0) in enumerate(entries):
                if nl0.upper() == nl.upper() and k0 == key:
                    entries[i] = (nl0, k0, value)
                    dirty = True
                    return
            # Not found -> append
            entries.append((nl, key, value))
            dirty = True

        def _card_kind_from_header(h: str) -> str:
            hl = h.lower()
            if "gamma" in hl:
                return "gamma"
            if "automatic" in hl:
                return "automatic"
            if "crystal_b" in hl or "tpiba_b" in hl:
                return "band"
            return "raw"

        def _guess_system_kind() -> str:
            """Heuristic guess: nk3==1 or 2D settings => slab."""
            # K_POINTS automatic with nk3=1
            kind = _card_kind_from_header(card.header)
            if kind == "automatic" and card.lines:
                parts = card.lines[0].split()
                if len(parts) >= 3:
                    try:
                        kz = int(float(parts[2]))
                        if kz == 1:
                            return "slab"
                    except Exception:
                        pass

            # assume_isolated != none
            sysnl = parsed.namelists.get("SYSTEM", {})
            ai = strip_quotes(str(sysnl.get("assume_isolated", "") or "")).lower()
            if ai and ai != "none":
                return "slab"

            # cell_dofree starts with 2D
            cellnl = parsed.namelists.get("CELL", {})
            cd = strip_quotes(str(cellnl.get("cell_dofree", "") or "")).lower()
            if cd.startswith("2d"):
                return "slab"

            return "bulk"

        def _default_kspacing(step_label: str, system_kind: str) -> float:
            # crude defaults (2*pi/Angstrom)
            sl = (step_label or "").lower()
            if "dos" in sl or "nscf" in sl:
                return 0.02 if system_kind == "bulk" else 0.02
            if "relax" in sl:
                return 0.04 if system_kind == "bulk" else 0.04
            return 0.03 if system_kind == "bulk" else 0.03

        while True:
            kind = _card_kind_from_header(card.header)
            print(hr("="))
            print(f"K_POINTS header: {card.header}")
            if card.lines:
                print("First lines:")
                for ln in card.lines[:4]:
                    print("  " + ln)
                if len(card.lines) > 4:
                    print(f"  ... ({len(card.lines)} lines total)")
            else:
                print("(No lines)")

            menu = [
                "automatic mesh (wizard: scheme + k-spacing)",
                "gamma (K_POINTS {gamma})",
                "band k-path (K_POINTS {crystal_b})",
                "edit header",
                "edit lines (raw)",
                "back",
            ]
            sel = choose("Select action:", menu, 0, auto=False)

            if sel == "back":
                return

            if sel == "edit header":
                newh = ask("New K_POINTS header line", card.header, auto=False)
                card.header = newh
                dirty = True
                continue

            if sel == "edit lines (raw)":
                print("Enter new lines for K_POINTS. Finish with a single '.' line.")
                new_lines: List[str] = []
                while True:
                    ln = input()
                    if ln.strip() == ".":
                        break
                    new_lines.append(ln.rstrip())
                if new_lines:
                    card.lines = new_lines
                    dirty = True
                continue

            if sel.startswith("gamma"):
                card.header = "K_POINTS {gamma}"
                card.lines = []
                dirty = True
                print("Set K_POINTS {gamma}.")
                continue

            if sel.startswith("automatic"):
                # If we cannot parse the structure, fall back to simple manual mesh entry.
                if geom_for_cards is None:
                    print("NOTE: Could not parse structure for k-spacing mesh generation. Using manual nk1 nk2 nk3 entry.")
                    kx = ask_int("nk1", 6, minv=1, auto=False)
                    ky = ask_int("nk2", 6, minv=1, auto=False)
                    kz = ask_int("nk3", 1, minv=1, auto=False)
                    sx = ask_int("shift x (0/1)", 0, minv=0, maxv=1, auto=False)
                    sy = ask_int("shift y (0/1)", 0, minv=0, maxv=1, auto=False)
                    sz = ask_int("shift z (0/1)", 0, minv=0, maxv=1, auto=False)
                    card.header = "K_POINTS {automatic}"
                    card.lines = [f"{kx} {ky} {kz} {sx} {sy} {sz}"]
                    print(f"Estimated k-point count: {describe_kpoint_count((kx,ky,kz), _guess_system_kind())}")
                    warn_if_kmesh_too_dense((kx,ky,kz), _guess_system_kind())
                    dirty = True
                    continue

                sys_guess = _guess_system_kind()
                is_slab = ask_yes_no("Treat as slab/2D system (force nk3=1)?", default=(sys_guess == "slab"), auto=False)
                system_kind = "slab" if is_slab else "bulk"

                # Determine default mesh (from current card if possible)
                default_mesh = (6, 6, 1 if system_kind == "slab" else 6)
                if kind == "automatic" and card.lines:
                    parts = card.lines[0].split()
                    if len(parts) >= 3:
                        try:
                            default_mesh = (int(float(parts[0])), int(float(parts[1])), int(float(parts[2])))
                        except Exception:
                            pass

                # Step label heuristic from file kind (relax/scf/nscf/bands)
                knd = (parsed.kind or "").lower()
                step_label = "scf"
                if "relax" in knd:
                    step_label = "relax"
                elif "nscf" in knd or "dos" in knd:
                    step_label = "dos-nscf"

                # Seed a tiny cfg for the k-mesh wizard
                cfg_tmp = WorkflowConfig(system_kind=system_kind)
                nosym_raw = parsed.namelists.get("SYSTEM", {}).get("nosym", "")
                b = _qe_logical_to_bool(str(nosym_raw))
                if b is not None:
                    cfg_tmp.nosym = b

                dk = _default_kspacing(step_label, system_kind)
                mesh, shift = wizard_choose_kmesh(
                    geom_for_cards,
                    cfg_tmp,
                    step_label=step_label,
                    default_mesh=default_mesh,
                    default_kspacing=dk,
                    auto=False,
                )
                card.header = "K_POINTS {automatic}"
                card.lines = [f"{mesh[0]} {mesh[1]} {mesh[2]} {shift[0]} {shift[1]} {shift[2]}"]
                dirty = True

                # If user picked an IBZ scheme, symmetry must be enabled (nosym=.false.)
                if cfg_tmp.nosym is False:
                    _upsert_var("SYSTEM", "nosym", ".false.")

                print("Updated K_POINTS {automatic}.")
                continue

            if sel.startswith("band k-path"):
                if geom_for_cards is None:
                    print("Cannot auto-generate band k-path: structure could not be parsed.")
                    print("Tip: ensure your input has ATOMIC_POSITIONS {crystal} and valid cell info (ibrav/a,b,c or CELL_PARAMETERS).")
                    continue

                sys_guess = _guess_system_kind()
                is_slab = ask_yes_no("Treat as slab/2D system (kz=0 band path)?", default=(sys_guess == "slab"), auto=False)
                system_kind = "slab" if is_slab else "bulk"

                pts_default = 30 if system_kind == "slab" else 20
                pts = ask_int("Points per segment", pts_default, minv=5, auto=False)

                if system_kind == "slab":
                    modes = [
                        "2D slab path (kz=0, recommended)",
                        "Auto 3D path (seekpath symmetry, if installed)",
                        "Built-in 3D path (heuristic by ibrav)",
                    ]
                    default_mode = 0
                else:
                    modes = [
                        "Auto 3D path (seekpath symmetry, if installed)",
                        "Built-in 3D path (heuristic by ibrav)",
                    ]
                    default_mode = 0

                mode = choose("Band k-path mode:", modes, default_mode, auto=False)

                kpath: Optional[List[Tuple[float, float, float, int, str]]] = None
                if mode.startswith("Auto"):
                    kpath = try_seekpath_kpath(geom_for_cards, points_per_seg=pts, debug=True)
                    if not kpath:
                        print("NOTE: seekpath not available or failed; using built-in heuristic path.")
                        kpath = default_bulk_kpath_heuristic(geom_for_cards, pts)
                elif mode.startswith("2D"):
                    kpath = default_slab_2d_kpath(geom_for_cards, pts)
                else:
                    kpath = default_bulk_kpath_heuristic(geom_for_cards, pts)

                kp_block = make_kpoints_crystal_b(kpath)
                card.header = kp_block.header
                card.lines = list(kp_block.lines)
                dirty = True
                print("Updated K_POINTS {crystal_b} for band path.")
                continue


    def edit_cards_menu() -> None:
        nonlocal dirty
        if not cards:
            print("No cards found in this input.")
            return
        while True:
            summarize_cards()
            cmd = input("cards> (number to edit, 'q' back) ").strip().lower()
            if cmd in ("q", "quit", "back"):
                return
            if not cmd.isdigit():
                print("Enter a number or 'q'.")
                continue
            idx = int(cmd)
            if idx < 1 or idx > len(cards):
                print("Out of range.")
                continue
            c = cards[idx - 1]
            name = c.name.upper()
            if name == "ATOMIC_SPECIES":
                edit_atomic_species()
            elif name == "ATOMIC_POSITIONS":
                edit_atomic_positions()
            elif name == "K_POINTS":
                edit_k_points()
            elif name == "CELL_PARAMETERS":
                edit_cell_parameters()
            else:
                # generic raw card editor
                print(hr("="))
                print(f"Generic card editor: {c.header}")
                print("Current lines:")
                for i, ln in enumerate(c.lines, start=1):
                    print(f"  {i:3d}) {ln}")
                action = choose("Action:", ["edit header", "edit a line", "append line", "delete a line", "back"], 0, auto=False)
                if action == "back":
                    continue
                if action == "edit header":
                    new_h = ask("New header", c.header, auto=False).strip()
                    if new_h and new_h != c.header:
                        c.header = new_h
                        dirty = True
                elif action == "append line":
                    new_l = ask("New line to append", "", auto=False).strip()
                    if new_l:
                        c.lines.append(new_l)
                        dirty = True
                elif action == "edit a line":
                    if not c.lines:
                        print("No lines.")
                        continue
                    j = ask_int("Line number", 1, minv=1, maxv=len(c.lines), auto=False)
                    old = c.lines[j - 1]
                    new = ask("New line", old, auto=False).strip()
                    if new and new != old:
                        c.lines[j - 1] = new
                        dirty = True
                elif action == "delete a line":
                    if not c.lines:
                        print("No lines.")
                        continue
                    j = ask_int("Line number to delete", 1, minv=1, maxv=len(c.lines), auto=False)
                    c.lines.pop(j - 1)
                    dirty = True

    def help_text() -> None:
        print(hr("-"))
        print("Commands:")
        print("  <number>     edit that NAMELIST variable (from the list)")
        print("  s            show NAMELIST variables again")
        print("  cards / c    edit cards (ATOMIC_SPECIES, ATOMIC_POSITIONS, K_POINTS, CELL_PARAMETERS, ...)")
        print("  write / w    save changes")
        print("  q            quit (will ask to save if you changed something)")
        print("  h            show this help")
        print(hr("-"))

    # -------------------------
    # Main interactive loop
    # -------------------------
    summarize_entries()
    if cards:
        summarize_cards()

    help_text()

    save_requested = False

    while True:
        cmd = input("> ").strip()
        if not cmd:
            continue
        low = cmd.lower()

        if low in ("h", "help", "?"):
            help_text()
            continue
        if low in ("s", "show", "ls", "list", "vars"):
            summarize_entries()
            continue
        if low in ("c", "card", "cards"):
            edit_cards_menu()
            continue
        if low in ("w", "write", "save"):
            save_requested = True
            break
        if low in ("q", "quit", "exit"):
            if dirty:
                save_requested = ask_yes_no("Save changes before quitting?", default=True, auto=False)
            else:
                save_requested = False
            break

        if not low.isdigit():
            print("Enter a variable number, or 'cards', 's', 'w', 'q', 'h'.")
            continue

        idx = int(low)
        if idx < 1 or idx > len(entries):
            print("Out of range.")
            continue

        nl, k, v = entries[idx - 1]
        namelist_meta, vtype, default, opts, desc = get_doc_entry(k)

        print(hr("="))
        print(f"Editing: &{nl}  {k} = {v}")
        if namelist_meta and namelist_meta.upper() != nl.upper():
            print(f"(Docs/DB say this usually appears in &{namelist_meta})")
        if vtype or default:
            print(f"Type: {vtype or '?'}   Default: {default or '?'}")
        if desc:
            print("Description:")
            print(textwrap.fill(desc, width=88))

        # Build option menu
        if opts:
            opt_keys = list(opts.keys())
            cur_strip = strip_quotes(v.strip())
            if cur_strip in opt_keys:
                opt_keys.remove(cur_strip)
                opt_keys = [cur_strip] + opt_keys

            menu = ["<keep current>", "<type manually>", "<delete var>", "<set to default>"] + opt_keys
            descs = [
                "Leave unchanged",
                "Type a new value in QE syntax",
                "Remove this variable from its namelist",
                f"Set to default ({default or 'unknown'})",
            ] + [opts.get(x, "") for x in opt_keys]

            sel = choose("Select option:", menu, 0, auto=False, descriptions=descs)
            if sel == "<keep current>":
                continue
            if sel == "<delete var>":
                try:
                    del parsed.namelists[nl][k]
                except Exception:
                    pass
                entries.pop(idx - 1)
                dirty = True
                print(f"Deleted: &{nl} {k}")
                continue
            if sel == "<type manually>":
                newv = ask(f"New value for {k} (QE syntax)", v, auto=False)
                if newv != v:
                    parsed.namelists[nl][k] = newv
                    entries[idx - 1] = (nl, k, newv)
                    dirty = True
                print(f"Updated: &{nl} {k} = {parsed.namelists[nl][k]}")
                continue
            if sel == "<set to default>":
                if default:
                    parsed.namelists[nl][k] = default
                    entries[idx - 1] = (nl, k, default)
                    dirty = True
                    print(f"Updated: &{nl} {k} = {default}")
                else:
                    print("No default known; leaving unchanged.")
                continue

            # Selected a known option value
            chosen = sel
            # If the current value is quoted, preserve quoting for strings.
            if v.strip().startswith(("'", '"')) and not chosen.strip().startswith(("'", '"')):
                chosen = qe_str(chosen)

            parsed.namelists[nl][k] = chosen
            entries[idx - 1] = (nl, k, chosen)
            dirty = True
            print(f"Updated: &{nl} {k} = {chosen}")
            continue

        # No options known -> free-form edit
        newv = ask(f"New value for {k} (QE syntax)", v, auto=False)
        if newv.strip().lower() in ("<delete>", "delete", "rm"):
            try:
                del parsed.namelists[nl][k]
            except Exception:
                pass
            entries.pop(idx - 1)
            dirty = True
            print(f"Deleted: &{nl} {k}")
        else:
            if newv != v:
                parsed.namelists[nl][k] = newv
                entries[idx - 1] = (nl, k, newv)
                dirty = True
            print(f"Updated: &{nl} {k} = {parsed.namelists.get(nl, {}).get(k, '')}")

    # -------------------------
    # Write out updated input
    # -------------------------
    if not save_requested:
        print(hr("="))
        print("No changes written.")
        return

    if inplace:
        out_path = path
    else:
        out_path = output if output else (path.parent / (path.stem + "_edited.in"))

    # Compose output: preamble + namelists (in original order) + cards
    out_parts: List[str] = []
    out_parts.extend(parsed.preamble_lines)
    if out_parts and out_parts[-1].strip():
        out_parts.append("")

    for nl in parsed.namelist_order:
        params = parsed.namelists.get(nl, {})
        if not params:
            continue
        out_parts.append(render_namelist(nl, params).rstrip())
        out_parts.append("")

    if cards:
        out_parts.append(render_cards(cards).rstrip())
    elif parsed.tail_lines:
        # fallback: preserve any tail lines we read
        out_parts.extend(parsed.tail_lines)

    out_text = "\n".join(out_parts).rstrip() + "\n"
    out_path.write_text(out_text, encoding="utf-8")

    print(hr("="))
    print(f"Wrote: {out_path}")


def qe_edit_mode(
    target: Path,
    docs: QEDocs,
    options_db: Dict[str, Any],
    inplace: bool = False,
    auto: bool = False,
) -> None:
    """
    Entry for --edit mode. If target is directory, scan for *.in and let user choose.
    """
    target = target.expanduser().resolve()
    if target.is_file():
        qe_edit_input_interactive(target, docs, options_db, inplace=inplace, auto=auto)
        return

    if not target.is_dir():
        print(f"ERROR: --edit target not found: {target}")
        return

    # scan
    cand: List[Path] = []
    for ext in [".in", ".inp"]:
        cand.extend(sorted(target.rglob(f"*{ext}")))
    # keep only reasonable size files (<2MB)
    files: List[Path] = []
    for p in cand:
        try:
            if p.stat().st_size < 2_000_000:
                files.append(p)
        except Exception:
            continue

    if not files:
        print("No *.in/*.inp files found.")
        return

    entries: List[Tuple[Path, str, str]] = []
    for p in files[:200]:
        try:
            parsed = parse_qe_input_file(p)
            entries.append((p, parsed.program, parsed.kind))
        except Exception:
            entries.append((p, "unknown", "unknown"))

    print(hr("="))
    print(f"Found {len(entries)} input files under {target} (showing up to 200).")
    print(hr("="))
    for i, (p, prog, kind) in enumerate(entries, start=1):
        rel = str(p.relative_to(target))
        print(f"{i:3d}) {rel:45s}  [{prog:7s}]  {kind}")

    idx = ask_int("Choose file number to edit (0=cancel)", 1, minv=0, maxv=len(entries))
    if idx == 0:
        return
    chosen = entries[idx - 1][0]
    qe_edit_input_interactive(chosen, docs, options_db, inplace=inplace, auto=auto)



def qe_launcher_menu(
    *,
    docs: 'QEDocs',
    options_db: Dict[str, Any],
    presets: Optional[List['QEPreset']] = None,
) -> None:
    """Interactive QE launcher (no CLI args).

    Menu:
      1) Docs   : search/read QE variable docs (offline PDF/local docs/online cache)
      2) Run    : generate a multi-step workflow (relax/SCF/DOS/bands + optional extras)
      3) Edit   : open an existing QE input file and edit variables with suggestions
      4) Config : set where your offline docs/options DB/presets live (saved to ~/.qe_wizard_config.json)

    If you are still seeing only options (1/2/q), you are running an OLD copy of this script.
    """
    presets = presets or []
    cfg = load_qe_launcher_config()

    while True:
        print(hr("="))
        print("QE launcher")

        # Print the running script path/version (helps debugging PATH/alias issues)
        try:
            print(f"Running: {Path(__file__).resolve()}  (v{QE_WIZARD_VERSION})")
        except Exception:
            print(f"Running: (v{QE_WIZARD_VERSION})")

        # Show where suggestions are coming from (helps avoid confusion on clusters)
        try:
            pdf_disp = str(docs.doc_pdf_path) if getattr(docs, "doc_pdf_path", None) else ""
        except Exception:
            pdf_disp = ""
        try:
            local_dirs_disp = ", ".join(str(p) for p in (getattr(docs, "local_docs_dirs", None) or []))
        except Exception:
            local_dirs_disp = ""

        db_disp = str(cfg.get("options_db_path", "") or "").strip()
        if not db_disp:
            # just show the default path (the wizard also auto-searches cwd/script dir)
            db_disp = str(QE_OPTIONS_DB_PATH_DEFAULT)

        print(f"Docs PDF: {pdf_disp or '(not set)'}")
        print(f"Local docs dirs: {local_dirs_disp or '(not set)'}")
        print(f"Options DB: {db_disp}")
        print(f"Offline: {bool(cfg.get('offline', False))}")
        if presets:
            print(f"Presets loaded: {len(presets)}")

        print("1) Docs   (Doc Explorer)")
        print("2) Run    (Workflow wizard: relax/SCF/DOS/bands templates)")
        print("3) Edit   (Edit an existing *.in/*.inp file interactively)")
        print("4) Config (Set docs/DB/presets paths + offline toggle)")
        print("q) Quit")
        sel = input("Select [1/2/3/4/q]: ").strip().lower()

        if sel in ("1", "d", "docs"):
            doc_explorer(docs)
            continue

        if sel in ("2", "r", "run"):
            geom = ask("Geometry/base input (.in/.inp) or CIF (.cif)", "espresso.geom.in", auto=False)
            outp = ask("Output directory prefix", "qe_run", auto=False)
            gpath = Path(geom).expanduser().resolve()
            if not gpath.exists():
                print(f"ERROR: file not found: {gpath}")
                continue
            out_dir = Path(outp).expanduser().resolve()
            wizard_main(gpath, out_dir, docs, options_db, presets, auto=False)
            # Optional: open workflow runner immediately
            if ask_yes_no("Open workflow runner now?", default=True, auto=False):
                workflow_runner_interactive(default_root=Path(out_dir))
            continue

        if sel in ("3", "e", "edit"):
            target = ask("Path to input file OR directory", str(Path.cwd()), auto=False)
            tpath = Path(target).expanduser().resolve()
            inplace = ask_yes_no("Edit in-place? (otherwise writes *_edited.in)", default=False, auto=False)
            qe_edit_mode(tpath, docs, options_db, inplace=inplace, auto=False)
            continue

        if sel in ("4", "c", "cfg", "config"):
            cfg = qe_configure_launcher_interactive(cfg, auto=False)
            save_qe_launcher_config(cfg)
            # Rebuild docs/options_db/presets from the updated config
            docs, options_db, presets = _qe_build_runtime_from_cfg(cfg)
            continue

        if sel in ("q", "quit", "exit"):
            return

        print("Please select 1, 2, 3, 4, or q.")



def main() -> None:
    # If run with no CLI args, show a small interactive launcher menu.
    # This avoids failing when the default geometry file doesn't exist.
    if len(sys.argv) == 1:
        cfg = load_qe_launcher_config()

        # Build docs/options DB/presets (prefers cfg, and auto-detects All_input.pdf in cwd/script dir)
        docs, options_db, presets = _qe_build_runtime_from_cfg(cfg)

        # If nothing is configured (no PDF/local docs/options DB), offer to configure now.
        try:
            has_pdf = bool(docs.doc_pdf_path and docs.doc_pdf_path.exists())
        except Exception:
            has_pdf = False
        try:
            has_local = bool(getattr(docs, "local_docs_dirs", None))
        except Exception:
            has_local = False
        try:
            progs = options_db.get("programs") or {}
            has_db = bool(progs) and any(bool(v) for v in progs.values())
        except Exception:
            has_db = False

        if not (has_pdf or has_local or has_db):
            print(hr("-"))
            print("NOTE: I could not find any offline QE docs (All_input.pdf / INPUT_*.html) or qe_options_db.json.")
            print("      You can still run, but interactive suggestions will be limited.")
            print("      Use option 4) Config in the launcher menu to set your docs/DB paths.")

        qe_launcher_menu(docs=docs, options_db=options_db, presets=presets)
        return

    ap = argparse.ArgumentParser(description="Interactive QE workflow input generator (pw.x + DOS + bands + phonons/NEB/TDDFT templates)")
    ap.add_argument("--geom", default="espresso.geom.in", help="Base structure file: QE input (.in/.inp/...) OR CIF (.cif)")
    ap.add_argument("--out", default="qe_run", help="Output directory")
    ap.add_argument("--offline", action="store_true", help="Do not download QE docs (use cache only)")
    ap.add_argument("--refresh-cache", action="store_true", help="Force re-download QE docs")
    ap.add_argument("--local-docs-dir", action="append", default=None,
                    help="Path to local QE INPUT_*.html docs (can be given multiple times).")
    ap.add_argument("--doc-pdf", default=None,
                    help="Path to a merged QE docs PDF (e.g., All_input.pdf) for offline tag/options lookup.")
    ap.add_argument("--auto", action="store_true", help="Accept defaults for all prompts (non-interactive)")
    ap.add_argument("--docs", action="store_true", help="Open QE Doc Explorer and exit")
    ap.add_argument("--export-options-db", default=None, help="Export QE docs option maps to JSON and exit")
    ap.add_argument("--export-programs", default=None, help="Comma-separated programs to export (e.g., pw.x,ph.x)")
    ap.add_argument("--edit", default=None, help="Edit an existing QE input file or a directory of inputs interactively")
    ap.add_argument("--edit-inplace", action="store_true", help="Overwrite input file in-place when saving edits (default writes *.edited)")
    ap.add_argument("--options-db", default=str(QE_OPTIONS_DB_PATH_DEFAULT), help="QE options DB JSON (from --export-options-db) for offline suggestions")
    ap.add_argument("--presets-file", default="", help="Optional presets file (.txt/.pdf) containing PRESET:/STEP: blocks to import")
    args = ap.parse_args()

    # Prefer a merged docs PDF if available (offline-friendly).
    doc_pdf = args.doc_pdf
    if not doc_pdf:
        # Auto-detect common name in the current directory or alongside this script
        candidates = [Path.cwd() / "All_input.pdf", Path(__file__).resolve().parent / "All_input.pdf"]
        for c in candidates:
            if c.exists():
                doc_pdf = str(c)
                break
    if doc_pdf:
        eprint(f"[docs] using PDF: {doc_pdf}")

    docs = QEDocs(offline=args.offline, refresh=args.refresh_cache, local_docs_dirs=args.local_docs_dir, doc_pdf_path=doc_pdf)

    # Load QE options DB (preferred source for offline suggestions)
    options_db_path = Path(args.options_db).expanduser()
    # If the user didn't explicitly point to a DB, also try a local qe_options_db.json
    if str(options_db_path) == str(QE_OPTIONS_DB_PATH_DEFAULT) and not options_db_path.exists():
        for cand in [Path.cwd() / "qe_options_db.json", Path(__file__).resolve().parent / "qe_options_db.json"]:
            if cand.exists():
                options_db_path = cand
                break
    options_db = load_qe_options_db(options_db_path.resolve())

    # Optional presets (txt/pdf) -> selectable presets inside the wizard
    presets: List[QEPreset] = []
    if args.presets_file:
        try:
            presets = load_qe_presets_from_file(Path(args.presets_file))
        except Exception as e:
            eprint(f"[presets] failed to load presets from {args.presets_file}: {e}")
            presets = []


    # Modes that don't require a geometry file
    if args.export_options_db:
        out_json = Path(args.export_options_db).expanduser().resolve()
        progs = [p.strip() for p in (args.export_programs.split(',') if args.export_programs else []) if p.strip()]
        export_options_db(docs, out_json, programs=progs or None)
        return

    if args.docs:
        doc_explorer(docs)
        return

    # Edit mode: load and interactively edit existing QE input files
    if args.edit:
        qe_edit_mode(Path(args.edit), docs, options_db, inplace=bool(args.edit_inplace), auto=bool(args.auto))
        return

    # Wizard mode: requires geometry
    geom_path = Path(args.geom).expanduser().resolve()
    if not geom_path.exists():
        eprint(f"ERROR: geometry file not found: {geom_path}")
        sys.exit(2)

    out_dir = Path(args.out).expanduser().resolve()

    wizard_main(geom_path, out_dir, docs, options_db, presets, auto=args.auto)


if __name__ == "__main__":
    main()
