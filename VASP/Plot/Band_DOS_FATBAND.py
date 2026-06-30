#!/usr/bin/env python3
"""
plot_band_dos_interactive_v5.py

Interactive band / DOS plotting for VASP-style projected data tables (PBAND_*.dat, PDOS_*.dat, etc.).

Key features (requested):
  - Ask: Bands only / DOS only / Bands+DOS
  - Search for data files in a chosen folder
  - Fixed, user-chosen colors per element (shared between Bands & DOS)
  - Per-element orbital selection via direct expressions (e.g. tot, s, p, d, spd, s+p, p+d, px+py, p=px+py+pz)
  - For *element-based DOS* plots, always use the 'tot' column if present
  - DOS-only mode plots Energy on X (eV) and DOS on Y
  - Exports a GNUplot template + data files for later manual tweaking

Data formats expected
---------------------
PBAND files (band structure along a k-path, with projections):
  #K-Path  Energy  <orb1> <orb2> ... (or <El1> <El2> ... for PBAND_ELEMENTS)
  # NKPTS & NBANDS: nk nb
  # Band-Index: i
  k  E  w1 w2 ...
  ...

PDOS / IPDOS files (DOS vs energy, with orbital columns and 'tot'):
  #Energy  s  py  pz  px  ...  tot
  E  ...
  ...

Optional:
  KLABELS (for x-axis labels in bands). Format:
    GAMMA 0.0
    M     0.5
    ...
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

# ---------------------------
# Friendly input helpers
# ---------------------------

def _input(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        print("\n! Input stream ended.")
        raise SystemExit(1)

def ask_yes_no(prompt: str, default: bool = True) -> bool:
    d = "Y/n" if default else "y/N"
    while True:
        ans = _input(f"{prompt} [{d}] : ").strip().lower()
        if not ans:
            return default
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("  ! Please answer y or n.")

def ask_choice(prompt: str, choices: Dict[str, str], default_key: str) -> str:
    """
    choices: {key: description}
    """
    keys = list(choices.keys())
    if default_key not in choices:
        default_key = keys[0]
    print(f"\n{prompt}")
    for k, v in choices.items():
        mark = " (default)" if k == default_key else ""
        print(f"  {k:>6s} : {v}{mark}")
    while True:
        ans = _input(f"Select [{default_key}] : ").strip()
        if not ans:
            return default_key
        if ans in choices:
            return ans
        print(f"  ! Please choose one of: {', '.join(keys)}")

def ask_float(prompt: str, default: float) -> float:
    while True:
        ans = _input(f"{prompt} [{default}] : ").strip()
        if not ans:
            return float(default)
        try:
            return float(ans)
        except ValueError:
            print("  ! Please enter a number.")

def ask_range(prompt: str, default: Tuple[float, float]) -> Tuple[float, float]:
    while True:
        ans = _input(f"{prompt} (min max) [default {default[0]} {default[1]}] : ").strip()
        if not ans:
            return default
        parts = ans.replace(",", " ").split()
        if len(parts) != 2:
            print("  ! Enter two numbers: min max")
            continue
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            print("  ! Enter two numbers: min max")
            continue
        if a == b:
            print("  ! min and max cannot be equal.")
            continue
        return (min(a, b), max(a, b))

def choose_from_list(options: List[str], prompt: str, default_index: int = 0) -> str:
    if not options:
        raise ValueError("No options to choose from.")
    for i, opt in enumerate(options, start=1):
        mark = " (default)" if (i - 1) == default_index else ""
        print(f"  {i:2d}) {opt}{mark}")
    while True:
        ans = _input(f"{prompt} [default {default_index+1}] : ").strip()
        if not ans:
            return options[default_index]
        if ans.isdigit():
            idx = int(ans) - 1
            if 0 <= idx < len(options):
                return options[idx]
        # allow exact match
        if ans in options:
            return ans
        print("  ! Please type a number from the list (or the exact string).")

def ask_elements(available: List[str], prompt: str, default: str = "all") -> List[str]:
    if not available:
        return []
    avail_set = set(available)
    print(f"Available: {', '.join(available)}")
    while True:
        ans = _input(f"{prompt} (comma-separated or 'all') [default {default}] : ").strip()
        if not ans:
            ans = default
        if ans.lower() == "all":
            return list(available)
        parts = [p.strip() for p in ans.replace(";", ",").split(",") if p.strip()]
        if not parts:
            print("  ! Enter at least one element or 'all'.")
            continue
        bad = [p for p in parts if p not in avail_set]
        if bad:
            print(f"  ! Unknown: {', '.join(bad)}")
            continue
        return parts

def ask_folder() -> Path:
    while True:
        ans = _input("Folder with *.dat files [.] : ").strip()
        if not ans:
            ans = "."
        p = Path(ans).expanduser().resolve()
        if p.is_dir():
            return p
        print(f"  ! Not a directory: {p}")

# ---------------------------
# Color selection
# ---------------------------

COLOR_OPTIONS = [
    ("blue",    "#1f77b4"),
    ("orange",  "#ff7f0e"),
    ("green",   "#2ca02c"),
    ("red",     "#d62728"),
    ("purple",  "#9467bd"),
    ("brown",   "#8c564b"),
    ("pink",    "#e377c2"),
    ("gray",    "#7f7f7f"),
    ("olive",   "#bcbd22"),
    ("cyan",    "#17becf"),
]

def choose_color_for_element(elem: str, default_hex: str) -> str:
    print(f"\nChoose color for {elem}:")
    for i, (name, hx) in enumerate(COLOR_OPTIONS, start=1):
        mark = " (default)" if hx.lower() == default_hex.lower() else ""
        print(f"  {i:2d}) {name:8s} {hx}{mark}")
    print("  99) custom (type matplotlib color name or #RRGGBB)")
    while True:
        ans = _input("Select color number [default] : ").strip()
        if not ans:
            return default_hex
        if ans.isdigit():
            k = int(ans)
            if 1 <= k <= len(COLOR_OPTIONS):
                return COLOR_OPTIONS[k - 1][1]
            if k == 99:
                custom = _input("Type custom color: ").strip()
                if not custom:
                    continue
                try:
                    to_rgb(custom)
                    return custom
                except ValueError:
                    print("  ! Not a valid matplotlib color.")
                    continue
        # direct string
        try:
            to_rgb(ans)
            return ans
        except ValueError:
            print("  ! Pick a number or type a valid color.")

# ---------------------------
# File discovery
# ---------------------------

def _norm_element(label: str) -> str:
    """
    Normalize element names from filename suffixes like:
      Bi_SOC -> Bi
      Te-up  -> Te
    """
    m = re.match(r"^\s*([A-Z][a-z]?)", label.strip())
    return m.group(1) if m else label.strip()

def _suffix_after_prefix(stem: str, prefix: str) -> str:
    """
    'PDOS_Bi_SOC' -> 'Bi_SOC' for prefix='PDOS'
    """
    up = stem.upper()
    pre = prefix.upper()
    if up.startswith(pre):
        rest = stem[len(prefix):]
        if rest.startswith("_") or rest.startswith("-"):
            rest = rest[1:]
        return rest
    return stem

@dataclass
class Discovered:
    pband_elements_files: List[Path]                 # PBAND*ELEMENT*.dat
    pband_orbital_by_element: Dict[str, List[Path]]  # element -> [PBAND_<...>.dat]
    pdos_by_element: Dict[str, List[Path]]           # element -> [PDOS_<...>.dat]
    ipdos_by_element: Dict[str, List[Path]]          # element -> [IPDOS_<...>.dat]
    tdos_files: List[Path]                           # TDOS*.dat
    itdos_files: List[Path]                          # ITDOS*.dat (integrated total DOS)
    klabels: Optional[Path]                          # KLABELS

def discover(folder: Path) -> Discovered:
    pband_elements_files: List[Path] = []
    pband_orbital_by_element: Dict[str, List[Path]] = {}
    pdos_by_element: Dict[str, List[Path]] = {}
    ipdos_by_element: Dict[str, List[Path]] = {}
    tdos_files: List[Path] = []
    itdos_files: List[Path] = []

    klabels = folder / "KLABELS"
    if not klabels.exists():
        klabels = None

    # Regex patterns (more strict -> fewer false positives)
    re_pband = re.compile(r"^PBAND.*\.DAT$", re.IGNORECASE)
    re_pband_elem = re.compile(r"^PBAND.*ELEMENT.*\.DAT$", re.IGNORECASE)
    re_pdos = re.compile(r"^PDOS[_-].*\.DAT$", re.IGNORECASE)
    re_ipdos = re.compile(r"^IPDOS[_-].*\.DAT$", re.IGNORECASE)
    re_tdos = re.compile(r"^TDOS.*\.DAT$", re.IGNORECASE)
    re_itdos = re.compile(r"^ITDOS.*\.DAT$", re.IGNORECASE)

    for p in folder.iterdir():
        if not p.is_file():
            continue
        name = p.name

        if re_pband_elem.match(name):
            pband_elements_files.append(p)
            continue

        if re_pband.match(name) and name.upper().endswith(".DAT"):
            # exclude element file already captured above
            if re.search(r"ELEMENT", name, re.IGNORECASE):
                continue
            stem = p.stem
            raw = _suffix_after_prefix(stem, "PBAND")
            base = _norm_element(raw)
            pband_orbital_by_element.setdefault(base, []).append(p)
            continue

        if re_pdos.match(name):
            stem = p.stem
            raw = _suffix_after_prefix(stem, "PDOS")
            base = _norm_element(raw)
            pdos_by_element.setdefault(base, []).append(p)
            continue

        if re_ipdos.match(name):
            stem = p.stem
            raw = _suffix_after_prefix(stem, "IPDOS")
            base = _norm_element(raw)
            ipdos_by_element.setdefault(base, []).append(p)
            continue

        if re_tdos.match(name):
            tdos_files.append(p)
            continue

        if re_itdos.match(name):
            itdos_files.append(p)
            continue

    # unique + sort
    pband_elements_files = sorted(set(pband_elements_files))
    tdos_files = sorted(set(tdos_files))
    itdos_files = sorted(set(itdos_files))
    for d in (pband_orbital_by_element, pdos_by_element, ipdos_by_element):
        for k in list(d.keys()):
            d[k] = sorted(set(d[k]))

    return Discovered(
        pband_elements_files=pband_elements_files,
        pband_orbital_by_element=pband_orbital_by_element,
        pdos_by_element=pdos_by_element,
        ipdos_by_element=ipdos_by_element,
        tdos_files=tdos_files,
        itdos_files=itdos_files,
        klabels=klabels,
    )

# ---------------------------
# Parsing
# ---------------------------

def parse_klabels(path: Optional[Path]) -> List[Tuple[float, str]]:
    """
    KLABELS format:
      GAMMA 0.000
      M     0.500
    """
    if not path or not path.exists():
        return []
    out: List[Tuple[float, str]] = []
    for line in path.read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("*"):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        lab = parts[0]
        try:
            x = float(parts[1])
        except ValueError:
            continue
        if lab.upper() == "GAMMA":
            lab = r"$\Gamma$"
        out.append((x, lab))
    return out

def parse_pband_generic(path: Path):
    """
    Read PBAND-like file.

    Returns:
      cols: list[str]  (columns after Energy)
      nkpts: int
      nbands: int
      bands: list[dict] with keys: x, E, W (W shape nkpts x ncols)
    """
    lines = path.read_text(errors="ignore").splitlines()

    header_line = None
    for l in lines:
        if l.strip().startswith("#K-Path"):
            header_line = l
            break
    if header_line is None:
        raise ValueError(f"{path}: missing '#K-Path' header")

    tokens = header_line.strip().lstrip("#").split()
    # Find the "Energy" token; everything after that are columns
    try:
        e_idx = tokens.index("Energy")
    except ValueError:
        e_idx = 1
    cols = tokens[e_idx + 1 :]

    nkpts = nbands = None
    for l in lines:
        if "NKPTS" in l and "NBANDS" in l:
            m = re.search(r"NKPTS\s*&\s*NBANDS:\s*(\d+)\s+(\d+)", l)
            if m:
                nkpts = int(m.group(1))
                nbands = int(m.group(2))
            break
    if nkpts is None or nbands is None:
        raise ValueError(f"{path}: cannot parse NKPTS/NBANDS")

    band_starts = [i for i, l in enumerate(lines) if "Band-Index" in l]
    if band_starts and len(band_starts) != nbands:
        # trust file blocks
        nbands = len(band_starts)

    ncol = len(cols)
    bands = []
    for start in band_starts:
        data = []
        j = start + 1
        while j < len(lines) and len(data) < nkpts:
            s = lines[j].strip()
            if s and (not s.startswith("#")):
                parts = s.split()
                if len(parts) >= 2 + ncol:
                    row = [float(x) for x in parts[: 2 + ncol]]
                    data.append(row)
            j += 1
        if len(data) != nkpts:
            raise ValueError(f"{path}: band block parse error (expected {nkpts} rows, got {len(data)})")
        arr = np.array(data, dtype=float)
        bands.append({"x": arr[:, 0], "E": arr[:, 1], "W": arr[:, 2:]})

    return cols, nkpts, nbands, bands

def parse_table_with_header(path: Path) -> Tuple[List[str], np.ndarray]:
    header = None
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.strip().startswith("#"):
                header = line.strip().lstrip("#").split()
                break
    data = np.loadtxt(str(path), comments="#")
    if header is None:
        header = [f"col{i}" for i in range(data.shape[1])]
    return header, data

def parse_dos_columns(path: Path) -> Tuple[List[str], Dict[str, np.ndarray]]:
    header, data = parse_table_with_header(path)
    cols: Dict[str, np.ndarray] = {}
    for i, name in enumerate(header):
        cols[name] = data[:, i]
    if "Energy" not in cols:
        cols["Energy"] = data[:, 0]
    return header, cols

# ---------------------------
# Orbital selection
# ---------------------------

def list_orbitals_from_header(header: List[str]) -> List[str]:
    """
    Remove obvious non-orbital columns like Energy, k-path etc.
    """
    bad = {"Energy", "K-Path", "KPATH", "k", "K"}
    return [c for c in header if c not in bad]

def resolve_group(group: str, available: List[str]) -> List[str]:
    """
    Resolve common orbital/group shorthands into a list of column names that exist in `available`.

    Supported shorthands (case-insensitive):
      - tot / total
      - s
      - p / pxyz   -> px+py+pz (if present)
      - pxy, pxz, pyz
      - d          -> dxy+dyz+dz2+dxz+dx2-y2 (if present)
      - f          -> any columns starting with f
      - sp, sd, pd, spd (combinations of the above)

    Notes
    -----
    - If only a single-column aggregate exists (e.g. 'p' or 'd'), this function will fall back to it.
    - The returned list preserves a sensible canonical ordering.
    """
    g = group.lower().strip()
    avail_set = set(available)

    def _has_p() -> bool:
        return any(o in avail_set for o in ("px", "py", "pz")) or ("p" in avail_set)

    def _has_d() -> bool:
        return any(o.startswith("d") for o in avail_set) or ("d" in avail_set)

    # Atomic groups
    if g in ("tot", "total"):
        return ["tot"] if "tot" in avail_set else []
    if g == "s":
        return ["s"] if "s" in avail_set else []
    if g in ("p", "pxyz"):
        picks = [o for o in ("px", "py", "pz") if o in avail_set]
        if picks:
            return picks
        return ["p"] if "p" in avail_set else sorted([o for o in avail_set if o.startswith("p")])
    if g == "pxy":
        return [o for o in ("px", "py") if o in avail_set]
    if g == "pyz":
        return [o for o in ("py", "pz") if o in avail_set]
    if g == "pxz":
        return [o for o in ("px", "pz") if o in avail_set]
    if g == "d":
        canonical = ["dxy", "dyz", "dz2", "dxz", "dx2-y2"]
        picks = [o for o in canonical if o in avail_set]
        if picks:
            return picks
        return ["d"] if "d" in avail_set else sorted([o for o in avail_set if o.startswith("d")])
    if g == "f":
        return sorted([o for o in avail_set if o.startswith("f")])

    # Combinations
    if g == "sp":
        return resolve_group("s", available) + resolve_group("p", available) if _has_p() else resolve_group("s", available)
    if g == "sd":
        return resolve_group("s", available) + resolve_group("d", available) if _has_d() else resolve_group("s", available)
    if g == "pd":
        return resolve_group("p", available) + resolve_group("d", available) if (_has_p() and _has_d()) else (resolve_group("p", available) if _has_p() else resolve_group("d", available))
    if g in ("spd", "s+p+d", "sdp", "psd", "pds", "dsp", "dps"):
        out = []
        out += resolve_group("s", available)
        out += resolve_group("p", available) if _has_p() else []
        out += resolve_group("d", available) if _has_d() else []
        # de-dup preserve order
        seen = set()
        uniq = []
        for o in out:
            if o not in seen:
                uniq.append(o); seen.add(o)
        return uniq

    return []

def _normalize_orbital_token(tok: str) -> str:
    """Normalize a token for robust matching (keeps '-' for dx2-y2)."""
    return tok.strip()

def _find_orbital_by_normalized_name(token: str, available: List[str]) -> Optional[str]:
    """
    Try to match token to available orbital columns even if user omits punctuation.
    Examples:
      dx2y2  -> dx2-y2
      DX2-Y2 -> dx2-y2
    """
    token_l = token.lower()
    avail_map = {a.lower(): a for a in available}
    if token_l in avail_map:
        return avail_map[token_l]

    # Remove non-alnum for fuzzy match (keep none)
    norm = re.sub(r"[^a-z0-9]", "", token_l)
    for al, orig in avail_map.items():
        if re.sub(r"[^a-z0-9]", "", al) == norm:
            return orig
    return None

def parse_orbital_expression(expr: str, available_orbs: List[str], default_expr: str = "tot") -> Tuple[List[str], str]:
    """
    Parse a user expression into a list of orbitals to sum.

    The user may type:
      - tot
      - s, p, d, f
      - sp, pd, spd
      - pxy, pxz, pyz
      - px, py, pz, dxy, dz2, dx2-y2, ...
      - expressions like:  s+p, p+d, s+p+d, px+py, px,py
      - alias forms like:  p=px+py+pz (label will become 'p')

    Returns
    -------
    (orbitals, label)
      orbitals : list of actual column names present in available_orbs
      label    : short label used in legend (best-effort)
    """
    expr_in = (expr or "").strip()
    if not expr_in:
        expr_in = default_expr

    label = None
    if "=" in expr_in:
        left, right = expr_in.split("=", 1)
        left = left.strip()
        if left:
            label = re.sub(r"\s+", "", left)
        expr_in = right.strip() or default_expr

    # split by + , whitespace (do NOT split '-' because of dx2-y2)
    tokens = [t for t in re.split(r"[,+\s]+", expr_in) if t.strip()]
    if not tokens:
        tokens = [default_expr]

    chosen: List[str] = []
    seen = set()

    def _add(orbs: List[str]) -> None:
        for o in orbs:
            if o not in seen:
                chosen.append(o)
                seen.add(o)

    for tok in tokens:
        t = _normalize_orbital_token(tok)
        t_low = t.lower()

        # direct group keywords
        grp = resolve_group(t_low, available_orbs)
        if grp:
            _add(grp)
            continue

        # direct orbital column name (with fuzzy punctuation handling)
        found = _find_orbital_by_normalized_name(t, available_orbs)
        if found is not None:
            _add([found])
            continue

        # special: allow "all" to mean sum all orbital columns (excluding Energy-like)
        if t_low == "all":
            _add([o for o in available_orbs if o.lower() not in ("energy", "k-path", "kpath", "k")])
            continue

        # If user entered something like "p-orb" or "p_orb", try trimming non letters
        trimmed = re.sub(r"[^a-z0-9\-]", "", t_low)
        grp2 = resolve_group(trimmed, available_orbs)
        if grp2:
            _add(grp2)
            continue

        return [], ""

    if not chosen:
        return [], ""

    if label is None:
        label = re.sub(r"\s+", "", expr_in) if expr_in else default_expr
    if not label:
        label = default_expr
    return chosen, label

def _orbital_help_text(available_orbs: List[str]) -> str:
    avail_set = set([o.lower() for o in available_orbs])
    has_p = any(o in avail_set for o in ("px","py","pz","p"))
    has_d = any(o.startswith("d") for o in avail_set)

    parts = []
    parts.append("Type one of:  tot, s, p, d, sp, pd, spd, pxy, pxz, pyz")
    parts.append("Or type orbitals directly: px, py, pz, dxy, dz2, dx2-y2, ...")
    parts.append("Or expressions:  s+p, p+d, s+p+d, px+py, px,py")
    if has_p and has_d and ("s" in avail_set):
        parts.append("Example for Si (s+p+d together):  spd  or  s+p+d")
    if has_p:
        parts.append("Example for Te p-orbital:  p  or  px  or  px+py")
    return "\n  ".join(parts)

def ask_orbitals_for_element(element: str, available_orbs: List[str],
                             default_mode: str = "tot") -> Tuple[List[str], str]:
    """
    Interactive orbital selection for a single element.

    This version is intentionally permissive and supports direct expressions so you can do:
      Bi: p
      Sb: d
      Te: px+py
      Si: spd

    Returns
    -------
    (orbitals_to_sum, label_for_legend)
    """
    # Preserve header order and uniqueness
    available_orbs = list(dict.fromkeys(available_orbs))

    default_expr = "tot" if default_mode in ("tot", "one", "sum") else "tot"

    print(f"\n--- Orbital selection for {element} ---")
    print("Available columns:")
    print("  " + ", ".join(available_orbs))
    print("  " + _orbital_help_text(available_orbs))

    while True:
        ans = _input(f"{element}: select orbitals [default {default_expr}] : ").strip()
        if ans in ("?", "help"):
            print("  " + _orbital_help_text(available_orbs))
            continue
        orbs, lab = parse_orbital_expression(ans, available_orbs, default_expr=default_expr)
        if not orbs:
            print("  ! Could not parse your selection. Type '?' for help and try again.")
            continue
        # Ensure all selected columns exist
        missing = [o for o in orbs if o not in available_orbs]
        if missing:
            print(f"  ! Some resolved orbitals are not available: {', '.join(missing)}")
            continue

        # Nice legend label
        if lab == "tot":
            label = "tot"
        else:
            label = lab

        print(f"  -> {element}: using '{label}' = {', '.join(orbs)}")
        return orbs, label

def sum_selected_orbitals_from_pband_block(block: Dict[str, np.ndarray],
                                          all_cols: List[str],
                                          orb_cols: List[str]) -> np.ndarray:
    """
    block["W"] columns correspond to all_cols.
    Return weight per k-point by summing orb_cols.
    """
    idx = [all_cols.index(o) for o in orb_cols if o in all_cols]
    if not idx:
        # if user asked for tot but not present, fallback to sum all columns
        if "tot" in orb_cols and all_cols:
            idx = list(range(len(all_cols)))
        else:
            return np.zeros_like(block["x"])
    return np.sum(block["W"][:, idx], axis=1)

def build_bands_from_orbital_pbands(pband_file_by_element: Dict[str, Path],
                                   elements: List[str],
                                   orbsel: Dict[str, List[str]]):
    """
    Build combined band list with W shape (nkpts, nelems) using orbital sums per element.
    """
    parsed = {}
    nkpts = nbands = None
    for el in elements:
        cols, nk, nb, bands_el = parse_pband_generic(pband_file_by_element[el])
        parsed[el] = (cols, bands_el)
        if nkpts is None:
            nkpts, nbands = nk, nb
        else:
            if nk != nkpts or nb != nbands:
                raise ValueError(f"PBAND mismatch: {el} has NKPTS/NBANDS={nk}/{nb}, expected {nkpts}/{nbands}")

    combined = []
    for ib in range(nbands):
        # reference x, E from first element
        el0 = elements[0]
        cols0, bands0 = parsed[el0]
        x = bands0[ib]["x"]
        E = bands0[ib]["E"]

        Wcols = []
        for el in elements:
            cols_el, bands_el = parsed[el]
            w = sum_selected_orbitals_from_pband_block(bands_el[ib], cols_el, orbsel[el])
            Wcols.append(w)
        W = np.column_stack(Wcols)
        combined.append({"x": x, "E": E, "W": W})

    return elements, nkpts, nbands, combined

# ---------------------------
# DOS loading and orbital summation
# ---------------------------

def sum_selected_orbitals_from_dos(cols: Dict[str, np.ndarray], orb_cols: List[str]) -> np.ndarray:
    if not orb_cols:
        return np.zeros_like(cols["Energy"])
    y = None
    for o in orb_cols:
        if o not in cols:
            continue
        y = cols[o].copy() if y is None else (y + cols[o])
    if y is None:
        # tot fallback: sum all columns except Energy
        if "tot" in orb_cols:
            keys = [k for k in cols.keys() if k != "Energy"]
            y = np.zeros_like(cols["Energy"])
            for k in keys:
                y = y + cols[k]
        else:
            y = np.zeros_like(cols["Energy"])
    return y

def load_and_sum_dos(files: List[Path], orb_cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sum multiple DOS files (e.g., SOC/up/down) for an element.

    Interpolates onto the first file's energy grid if needed.
    """
    e0 = None
    ysum = None
    for fp in files:
        _, cols = parse_dos_columns(fp)
        E = cols["Energy"]
        y = sum_selected_orbitals_from_dos(cols, orb_cols)
        if e0 is None:
            e0 = E.copy()
            ysum = y.copy()
        else:
            if not np.allclose(e0, E):
                ysum = ysum + np.interp(e0, E, y)
            else:
                ysum = ysum + y
    assert e0 is not None and ysum is not None
    return e0, ysum

def load_total_dos_from_file(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    header, cols = parse_dos_columns(path)
    # Prefer 'tot' if present, else last column besides Energy
    if "tot" in cols:
        return cols["Energy"], cols["tot"]
    keys = [k for k in header if k != "Energy"]
    if keys:
        return cols["Energy"], cols[keys[-1]]
    # fallback: second column
    data = np.loadtxt(str(path), comments="#")
    return data[:, 0], data[:, 1]

# ---------------------------
# Band plotting styles
# ---------------------------

def band_weight_stats(bands, idx: List[int], e_shift: float, energy_range: Tuple[float, float]) -> Tuple[np.ndarray, float]:
    """
    Returns per-element max weights (for idx order) and global max.
    """
    ymin, ymax = energy_range
    max_elem = np.zeros(len(idx), dtype=float)
    for band in bands:
        E = band["E"] - e_shift
        if E.max() < ymin or E.min() > ymax:
            continue
        W = band["W"][:, idx]
        for j in range(len(idx)):
            max_elem[j] = max(max_elem[j], float(np.max(W[:, j])))
    global_max = float(np.max(max_elem)) if float(np.max(max_elem)) > 1e-12 else 1.0
    return max_elem, global_max

def plot_bands_fatband(ax,
                       bands,
                       elem_names_all: List[str],
                       band_elements: List[str],
                       elem_colors: Dict[str, str],
                       label_map: Dict[str, str],
                       e_shift: float,
                       energy_range: Tuple[float, float],
                       klabels: List[Tuple[float, str]],
                       norm_mode: str = "global",
                       lw_min: float = 0.35,
                       lw_max: float = 3.0,
                       gamma: float = 1.0,
                       alpha: float = 0.85,
                       base_color: str = "#444444",
                       base_lw: float = 0.6,
                       base_alpha: float = 0.25):
    idx = [elem_names_all.index(e) for e in band_elements]
    ymin, ymax = energy_range

    max_elem, global_max = band_weight_stats(bands, idx, e_shift, energy_range)

    all_segs = []
    wsegs = [[] for _ in range(len(idx))]

    for band in bands:
        x = band["x"]
        E = band["E"] - e_shift
        if E.max() < ymin or E.min() > ymax:
            continue
        W = band["W"][:, idx]

        pts = np.column_stack([x, E])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        all_segs.append(segs)

        for j in range(len(idx)):
            wj = W[:, j]
            wseg = 0.5 * (wj[:-1] + wj[1:])
            wsegs[j].append(wseg)

    if not all_segs:
        print("! No band data in the chosen energy window.")
        return

    segs = np.concatenate(all_segs, axis=0)
    wsegs = [np.concatenate(ws) for ws in wsegs]

    # Base thin lines (all bands)
    ax.add_collection(LineCollection(segs, colors=base_color, linewidths=base_lw, alpha=base_alpha, zorder=1))

    # Draw element overlays sorted by max weight (strongest on top)
    wmax = np.array([float(np.max(w)) if w.size else 0.0 for w in wsegs])
    order = sorted(range(len(idx)), key=lambda j: wmax[j], reverse=True)

    for rank, j in enumerate(order):
        denom = global_max if norm_mode == "global" else float(max_elem[j])
        denom = denom if denom > 1e-12 else 1.0
        wnorm = np.clip(wsegs[j] / denom, 0.0, 1.0)
        lw = lw_min + (lw_max - lw_min) * (wnorm ** gamma)

        el = band_elements[j]
        col = elem_colors[el]
        ax.add_collection(LineCollection(segs, colors=col, linewidths=lw, alpha=alpha, zorder=2 + rank))

    ax.set_xlim(float(np.min(bands[0]["x"])), float(np.max(bands[0]["x"])))
    ax.set_ylim(ymin, ymax)
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_xlabel("Wavevector $k$")
    ax.set_ylabel(r"$E-E_F$ (eV)")

    if klabels:
        ax.set_xticks([x for x, _ in klabels])
        ax.set_xticklabels([lab for _, lab in klabels])
        for x, _ in klabels:
            ax.axvline(x, color="k", lw=0.6, alpha=0.5)

    # Force y tick labels ON (some styles may disable)
    ax.tick_params(axis="y", which="both", labelleft=True)

    handles = [Patch(color=elem_colors[e], label=label_map.get(e, e)) for e in band_elements]
    ax.legend(handles=handles, loc="upper left", frameon=True)

def plot_bands_blend(ax,
                     bands,
                     elem_names_all: List[str],
                     band_elements: List[str],
                     elem_colors: Dict[str, str],
                     label_map: Dict[str, str],
                     e_shift: float,
                     energy_range: Tuple[float, float],
                     klabels: List[Tuple[float, str]],
                     linewidth: float = 2.0,
                     alpha: float = 0.9):
    idx = [elem_names_all.index(e) for e in band_elements]
    ymin, ymax = energy_range

    rgb = np.array([to_rgb(elem_colors[e]) for e in band_elements], dtype=float)

    for band in bands:
        x = band["x"]
        E = band["E"] - e_shift
        if E.max() < ymin or E.min() > ymax:
            continue
        W = band["W"][:, idx]
        s = np.sum(W, axis=1)
        s_safe = np.where(s > 1e-12, s, 1.0)
        frac = W / s_safe[:, None]
        rgb_pts = frac @ rgb

        seg_colors = 0.5 * (rgb_pts[:-1] + rgb_pts[1:])
        pts = np.column_stack([x, E])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        ax.add_collection(LineCollection(segs, colors=seg_colors, linewidths=linewidth, alpha=alpha, zorder=2))

    ax.set_xlim(float(np.min(bands[0]["x"])), float(np.max(bands[0]["x"])))
    ax.set_ylim(ymin, ymax)
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_xlabel("Wavevector $k$")
    ax.set_ylabel(r"$E-E_F$ (eV)")

    if klabels:
        ax.set_xticks([x for x, _ in klabels])
        ax.set_xticklabels([lab for _, lab in klabels])
        for x, _ in klabels:
            ax.axvline(x, color="k", lw=0.6, alpha=0.5)

    ax.tick_params(axis="y", which="both", labelleft=True)

    handles = [Patch(color=elem_colors[e], label=label_map.get(e, e)) for e in band_elements]
    ax.legend(handles=handles, loc="upper left", frameon=True)

def plot_bands_dominant(ax,
                        bands,
                        elem_names_all: List[str],
                        band_elements: List[str],
                        elem_colors: Dict[str, str],
                        label_map: Dict[str, str],
                        e_shift: float,
                        energy_range: Tuple[float, float],
                        klabels: List[Tuple[float, str]],
                        linewidth: float = 2.0):
    idx = [elem_names_all.index(e) for e in band_elements]
    ymin, ymax = energy_range

    # base thin lines
    for band in bands:
        x = band["x"]
        E = band["E"] - e_shift
        if E.max() < ymin or E.min() > ymax:
            continue
        ax.plot(x, E, color="#555555", lw=0.7, alpha=0.25, zorder=1)

    for band in bands:
        x = band["x"]
        E = band["E"] - e_shift
        if E.max() < ymin or E.min() > ymax:
            continue
        W = band["W"][:, idx]
        dom = np.argmax(W, axis=1)
        rgb_pts = np.array([to_rgb(elem_colors[band_elements[i]]) for i in dom])
        seg_colors = 0.5 * (rgb_pts[:-1] + rgb_pts[1:])

        pts = np.column_stack([x, E])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        ax.add_collection(LineCollection(segs, colors=seg_colors, linewidths=linewidth, zorder=2))

    ax.set_xlim(float(np.min(bands[0]["x"])), float(np.max(bands[0]["x"])))
    ax.set_ylim(ymin, ymax)
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_xlabel("Wavevector $k$")
    ax.set_ylabel(r"$E-E_F$ (eV)")

    if klabels:
        ax.set_xticks([x for x, _ in klabels])
        ax.set_xticklabels([lab for _, lab in klabels])
        for x, _ in klabels:
            ax.axvline(x, color="k", lw=0.6, alpha=0.5)

    ax.tick_params(axis="y", which="both", labelleft=True)

    handles = [Patch(color=elem_colors[e], label=label_map.get(e, e)) for e in band_elements]
    ax.legend(handles=handles, loc="upper left", frameon=True)

# ---------------------------
# DOS plotting
# ---------------------------

def plot_dos_vertical(ax,
                      pdos_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
                      dos_elements: List[str],
                      elem_colors: Dict[str, str],
                      label_map: Dict[str, str],
                      e_shift: float,
                      energy_range: Tuple[float, float],
                      total_dos: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                      fill_total: bool = True,
                      fill_alpha: float = 0.35,
                      lw: float = 1.6,
                      show_y_ticks: bool = False):
    """
    Vertical DOS panel (for Bands+DOS figure):
      x = DOS
      y = Energy - E_F
    """
    ymin, ymax = energy_range
    if not dos_elements:
        return

    # build a common energy grid from first element
    E0 = pdos_data[dos_elements[0]][0]

    if total_dos is None:
        tot = np.zeros_like(E0)
        for el in dos_elements:
            E, y = pdos_data[el]
            tot += np.interp(E0, E, y) if not np.allclose(E0, E) else y
        total_dos = (E0, tot)

    Et, tot = total_dos
    Es = Et - e_shift
    mask = (Es >= ymin) & (Es <= ymax)

    if fill_total:
        ax.fill_betweenx(Es[mask], 0.0, tot[mask], color="#999999", alpha=fill_alpha, label="total")

    for el in dos_elements:
        E, y = pdos_data[el]
        if not np.allclose(E, Et):
            yy = np.interp(Et, E, y)
        else:
            yy = y
        ax.plot(yy[mask], Es[mask], color=elem_colors[el], lw=lw, label=label_map.get(el, el))

    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("DOS")
    ax.grid(True, which="both", axis="both", alpha=0.25)

    if show_y_ticks:
        ax.tick_params(axis="y", which="both", labelleft=True)
    else:
        ax.tick_params(axis="y", which="both", labelleft=False, length=0)

    ax.legend(loc="center right", frameon=True)

def plot_dos_horizontal(ax,
                        pdos_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
                        dos_elements: List[str],
                        elem_colors: Dict[str, str],
                        label_map: Dict[str, str],
                        e_shift: float,
                        energy_range: Tuple[float, float],
                        total_dos: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                        fill_total: bool = True,
                        fill_alpha: float = 0.35,
                        lw: float = 1.8):
    """
    Horizontal DOS plot (DOS-only mode):
      x = Energy - E_F (eV)
      y = DOS
    """
    ymin, ymax = energy_range
    if not dos_elements:
        return

    # Common energy grid from first element
    E0 = pdos_data[dos_elements[0]][0]
    if total_dos is None:
        tot = np.zeros_like(E0)
        for el in dos_elements:
            E, y = pdos_data[el]
            tot += np.interp(E0, E, y) if not np.allclose(E0, E) else y
        total_dos = (E0, tot)

    Et, tot = total_dos
    Es = Et - e_shift
    mask = (Es >= ymin) & (Es <= ymax)

    if fill_total:
        ax.fill_between(Es[mask], 0.0, tot[mask], color="#999999", alpha=fill_alpha, label="total")

    for el in dos_elements:
        E, y = pdos_data[el]
        yy = np.interp(Et, E, y) if not np.allclose(E, Et) else y
        ax.plot(Es[mask], yy[mask], color=elem_colors[el], lw=lw, label=label_map.get(el, el))

    ax.axvline(0.0, color="k", lw=1.0)
    ax.set_xlim(ymin, ymax)
    ax.set_xlabel(r"$E-E_F$ (eV)")
    ax.set_ylabel("DOS")
    ax.grid(True, which="both", axis="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    ax.tick_params(axis="y", which="both", labelleft=True)

# ---------------------------
# GNUplot export
# ---------------------------

def write_gnuplot_export(folder: Path,
                         png_name: str,
                         plot_mode: str,
                         bands,
                         elem_names_all: List[str],
                         band_elements: List[str],
                         band_label_map: Dict[str, str],
                         pdos_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
                         dos_elements: List[str],
                         dos_label_map: Dict[str, str],
                         total_dos: Optional[Tuple[np.ndarray, np.ndarray]],
                         elem_colors: Dict[str, str],
                         e_shift: float,
                         energy_range: Tuple[float, float],
                         klabels: List[Tuple[float, str]],
                         x_band_range: Optional[Tuple[float, float]],
                         dos_range: Optional[Tuple[float, float]]):
    """
    Writes:
      - bands_gnu.dat: k, E-EF, w_el1, w_el2, ...
      - dos_gnu.dat  : E-EF, DOS_total, DOS_el1, DOS_el2, ...
      - plot_band_dos.gnu: a template (edit as you like)
    """
    ymin, ymax = energy_range

    # bands_gnu.dat
    if plot_mode in ("b", "bd") and bands:
        outb = folder / "bands_gnu.dat"
        idx = [elem_names_all.index(e) for e in band_elements]
        with outb.open("w") as f:
            f.write("# k  E_EF  " + "  ".join([f"w_{e}" for e in band_elements]) + "\n")
            for band in bands:
                x = band["x"]
                E = band["E"] - e_shift
                W = band["W"][:, idx]
                for i in range(len(x)):
                    f.write(f"{x[i]:.8f}  {E[i]:.8f}  " + "  ".join(f"{W[i,j]:.6f}" for j in range(W.shape[1])) + "\n")
                f.write("\n")

    # dos_gnu.dat
    if plot_mode in ("d", "bd") and dos_elements:
        outd = folder / "dos_gnu.dat"
        # build total if missing
        if total_dos is None:
            E0 = pdos_data[dos_elements[0]][0]
            tot = np.zeros_like(E0)
            for el in dos_elements:
                E, y = pdos_data[el]
                tot += np.interp(E0, E, y) if not np.allclose(E0, E) else y
            total_dos = (E0, tot)

        Et, tot = total_dos
        Es = Et - e_shift
        with outd.open("w") as f:
            f.write("# E_EF  DOS_total  " + "  ".join([f"DOS_{e}" for e in dos_elements]) + "\n")
            for i in range(len(Et)):
                row = [Es[i], tot[i]]
                for el in dos_elements:
                    E, y = pdos_data[el]
                    yi = np.interp(Et[i], E, y) if not np.allclose(E, Et) else y[i]
                    row.append(yi)
                f.write("  ".join(f"{v:.8f}" for v in row) + "\n")

    # gnuplot script
    script = folder / "plot_band_dos.gnu"
    xtics_str = ""
    if klabels:
        xtics_parts = [f'"{lab}" {x:.6f}' for x, lab in klabels]
        xtics_str = ", ".join(xtics_parts)

    xr_band_cmd = ""
    if x_band_range:
        xr_band_cmd = f"set xrange [{x_band_range[0]}:{x_band_range[1]}]"

    # For DOS ranges:
    #   - in bands+dos: DOS is x-range
    #   - in dos-only : DOS is y-range (we'll still store in dos_range and use it)
    dos_range_cmd = ""
    if dos_range:
        dos_range_cmd = f"set xrange [{dos_range[0]}:{dos_range[1]}]"

    # DOS plot strings
    # dos_gnu.dat columns: 1=E_EF, 2=total, 3.. elements
    dos_plot_vertical = ""
    dos_plot_horizontal = ""
    if plot_mode in ("d", "bd") and dos_elements:
        parts_v = ['"dos_gnu.dat" u 2:1 w filledcurves x1 lc rgb "#bbbbbb" title "total"']
        parts_h = ['"dos_gnu.dat" u 1:2 w filledcurves y1 lc rgb "#bbbbbb" title "total"']
        for i, el in enumerate(dos_elements, start=3):
            col = elem_colors.get(el, "#000000")
            lab = dos_label_map.get(el, el)
            parts_v.append(f'"dos_gnu.dat" u {i}:1 w l lw 2 lc rgb "{col}" title "{lab}"')
            parts_h.append(f'"dos_gnu.dat" u 1:{i} w l lw 2 lc rgb "{col}" title "{lab}"')
        dos_plot_vertical = "plot " + ", \\\n     ".join(parts_v)
        dos_plot_horizontal = "plot " + ", \\\n     ".join(parts_h)

    band_plot = ""
    if plot_mode in ("b", "bd"):
        band_plot = 'plot for [i=0:*] "bands_gnu.dat" index i u 1:2 w l lw 1 lc rgb "#666666" notitle'

    out = f"""
# ---------- GNUplot script generated by plot_band_dos_interactive_v5.py ----------
# Edit freely.

set terminal pngcairo size 1600,900 enhanced font "Arial,18"
set output "{png_name}"

# Common
set yrange [{ymin}:{ymax}]
set arrow 1 from graph 0, first 0 to graph 1, first 0 nohead lc rgb "black" lw 1

"""
    if plot_mode == "bd":
        out += f"""
set multiplot layout 1,2

# --- Left: Bands ---
set xlabel "Wavevector k"
set ylabel "E - E_F (eV)"
{xr_band_cmd}
"""
        if xtics_str:
            out += f"set xtics ({xtics_str})\n"
            out += "set grid xtics lc rgb '#808080'\n"
        out += f"""
{band_plot}

# --- Right: DOS (vertical panel) ---
unset ylabel
unset xtics
set xlabel "DOS"
set grid xtics ytics lc rgb '#808080'
set key inside right center
{dos_range_cmd}

{dos_plot_vertical}

unset multiplot
"""
    elif plot_mode == "b":
        out += f"""
set xlabel "Wavevector k"
set ylabel "E - E_F (eV)"
{xr_band_cmd}
"""
        if xtics_str:
            out += f"set xtics ({xtics_str})\n"
            out += "set grid xtics lc rgb '#808080'\n"
        out += f"""
{band_plot}
"""
    else:
        # DOS-only horizontal (Energy on X, DOS on Y)
        # For this mode, dos_range is y-range, so we use set yrange.
        dos_yr_cmd = ""
        if dos_range:
            dos_yr_cmd = f"set yrange [{dos_range[0]}:{dos_range[1]}]"
        out += f"""
set xlabel "E - E_F (eV)"
set ylabel "DOS"
set xrange [{ymin}:{ymax}]
{dos_yr_cmd}
set arrow 2 from 0, graph 0 to 0, graph 1 nohead lc rgb "black" lw 1
set key inside right top
set grid xtics ytics lc rgb '#808080'

{dos_plot_horizontal}
"""
    script.write_text(out.strip() + "\n")

# ---------------------------
# Main
# ---------------------------

def main():
    folder = ask_folder()
    disc = discover(folder)

    if not disc.pband_elements_files and not disc.pband_orbital_by_element:
        print("! No PBAND*.dat files found (bands plotting may be unavailable).")
    if not disc.pdos_by_element and not disc.ipdos_by_element:
        print("! No PDOS/IPDOS*.dat files found (DOS plotting may be unavailable).")

    plot_mode = ask_choice(
        "Plot what?",
        {"b": "Bands only", "d": "DOS only", "bd": "Bands + DOS"},
        default_key="bd",
    )

    # DOS source (if needed)
    dos_source = None
    dos_groups: Dict[str, List[Path]] = {}
    tdos_candidates: List[Path] = []
    if plot_mode in ("d", "bd"):
        avail = {}
        if disc.pdos_by_element:
            avail["p"] = "PDOS (normal DOS)"
        if disc.ipdos_by_element:
            avail["i"] = "IPDOS (integrated DOS)"
        if not avail:
            raise RuntimeError("DOS requested but no PDOS/IPDOS files found.")
        key = ask_choice("DOS source", avail, default_key=("p" if "p" in avail else "i"))
        dos_source = "pdos" if key == "p" else "ipdos"
        dos_groups = disc.pdos_by_element if dos_source == "pdos" else disc.ipdos_by_element
        tdos_candidates = disc.tdos_files if dos_source == "pdos" else disc.itdos_files

    # Bands data source (if needed)
    band_source = None
    bands = []
    elem_names_all: List[str] = []
    nkpts = nbands = 0

    if plot_mode in ("b", "bd"):
        have_elem = bool(disc.pband_elements_files)
        have_orb = bool(disc.pband_orbital_by_element)

        if have_elem and have_orb:
            band_source = ask_choice(
                "Band projection data",
                {
                    "elem": "Use PBAND*ELEMENT*.dat (element totals, fastest)",
                    "orb": "Use PBAND_<Element>.dat (orbital-resolved, allows s/p/px+py selection)",
                },
                default_key="elem",
            )
        elif have_elem:
            band_source = "elem"
        elif have_orb:
            band_source = "orb"
        else:
            raise RuntimeError("Bands requested but no PBAND files found.")

        if band_source == "elem":
            pb_opts = [str(p) for p in disc.pband_elements_files]
            pb_choice = Path(choose_from_list(pb_opts, "Select PBAND element file", default_index=0))
            cols, nkpts, nbands, bands = parse_pband_generic(pb_choice)
            elem_names_all = list(cols)  # elements in the file
        else:
            # element names from available PBAND_<Element> files
            elem_names_all = sorted(disc.pband_orbital_by_element.keys())

    # Decide element list to plot (intersection/union depending on plot_mode)
    band_elems_available = elem_names_all if plot_mode in ("b", "bd") else []
    dos_elems_available = sorted(dos_groups.keys()) if plot_mode in ("d", "bd") else []

    if plot_mode == "b":
        elements_to_plot = ask_elements(sorted(band_elems_available), "Elements to plot", default="all")
    elif plot_mode == "d":
        elements_to_plot = ask_elements(sorted(dos_elems_available), "Elements to plot", default="all")
    else:
        union = sorted(set(band_elems_available) | set(dos_elems_available))
        elements_to_plot = ask_elements(union, "Elements to plot (used for BOTH bands and DOS)", default="all")

    band_elements = [e for e in elements_to_plot if e in band_elems_available] if plot_mode in ("b", "bd") else []
    dos_elements = [e for e in elements_to_plot if e in dos_elems_available] if plot_mode in ("d", "bd") else []

    if plot_mode in ("b", "bd") and not band_elements:
        raise RuntimeError("No selected elements have band data.")
    if plot_mode in ("d", "bd") and not dos_elements:
        raise RuntimeError("No selected elements have DOS data.")

    # -----------------
    # Orbital selection per element
    # -----------------
    band_orbsel: Dict[str, List[str]] = {e: ["tot"] for e in band_elements}
    dos_orbsel: Dict[str, List[str]] = {e: ["tot"] for e in dos_elements}

    band_label_map: Dict[str, str] = {e: e for e in band_elements}
    dos_label_map: Dict[str, str] = {e: e for e in dos_elements}

    # Bands orbital selection (only if band_source == orb)
    if plot_mode in ("b", "bd") and band_source == "orb":
        print("\nYou selected orbital-resolved PBAND_<Element>.dat.")
        print("Now choose orbitals for EACH element (examples: tot, s, p, d, spd, s+p, p+d, px+py).")
        for el in band_elements:
            # pick which PBAND file for this element if multiple exist
            pb_files = disc.pband_orbital_by_element[el]
            if len(pb_files) == 1:
                pb_path = pb_files[0]
            else:
                print(f"\nMultiple PBAND files found for {el}:")
                pb_path = Path(choose_from_list([str(p) for p in pb_files], f"Choose PBAND file for {el}", default_index=0))
                # overwrite to the chosen one
                disc.pband_orbital_by_element[el] = [pb_path]

            cols, _, _, _ = parse_pband_generic(pb_path)
            available_orbs = list_orbitals_from_header(["Energy"] + cols)
            # default for orbital-resolved bands is 'tot' (safe)
            orbs, lab = ask_orbitals_for_element(el, available_orbs, default_mode="tot")
            band_orbsel[el] = orbs
            if lab != "tot":
                band_label_map[el] = f"{el} ({lab})"

    # DOS selection:
    if plot_mode in ("d", "bd"):
        # For element-based DOS, always use tot (requirement).
        dos_proj = ask_choice(
            "\nDOS projection mode",
            {
                "elem": "Element totals only (force 'tot' column for each element)",
                "orb": "Orbital-resolved (choose orbitals per element)",
                "same": "Use SAME orbital choices as bands (only if bands are orbital-resolved)",
            },
            default_key=("same" if (plot_mode == "bd" and band_source == "orb") else "elem"),
        )

        if dos_proj == "elem":
            # force tot, keep plain element labels
            for el in dos_elements:
                dos_orbsel[el] = ["tot"]
                dos_label_map[el] = el
        elif dos_proj == "same":
            if not (plot_mode == "bd" and band_source == "orb"):
                print("! 'same' requested but bands are not orbital-resolved. Falling back to element totals (tot).")
                for el in dos_elements:
                    dos_orbsel[el] = ["tot"]
                    dos_label_map[el] = el
            else:
                for el in dos_elements:
                    if el in band_orbsel:
                        dos_orbsel[el] = band_orbsel[el]
                        # reuse band labels
                        dos_label_map[el] = band_label_map.get(el, el)
                    else:
                        dos_orbsel[el] = ["tot"]
                        dos_label_map[el] = el
        else:
            # orbital-resolved DOS per element
            print("\nChoose DOS orbitals for EACH element (examples: tot, s, p, d, spd, s+p, p+d, px+py).")
            for el in dos_elements:
                # Use first DOS file to get header
                sample_path = dos_groups[el][0]
                header, _ = parse_dos_columns(sample_path)
                available_orbs = list_orbitals_from_header(header)
                orbs, lab = ask_orbitals_for_element(el, available_orbs, default_mode="tot")
                dos_orbsel[el] = orbs
                if lab != "tot":
                    dos_label_map[el] = f"{el} ({lab})"
                else:
                    dos_label_map[el] = el

    # -----------------
    # (Re)build bands if needed
    # -----------------
    if plot_mode in ("b", "bd") and band_source == "orb":
        # chosen PBAND file per element (disc lists were updated above if multiple existed)
        pband_file_by_element = {el: disc.pband_orbital_by_element[el][0] for el in band_elements}
        elem_names_all, nkpts, nbands, bands = build_bands_from_orbital_pbands(
            pband_file_by_element,
            elements=band_elements,
            orbsel=band_orbsel,
        )

    # -----------------
    # Load DOS data
    # -----------------
    pdos_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    total_dos: Optional[Tuple[np.ndarray, np.ndarray]] = None

    if plot_mode in ("d", "bd"):
        # Handle multiple DOS files per element
        multi = {el: files for el, files in dos_groups.items() if el in dos_elements and len(files) > 1}
        sum_multi = True
        if multi:
            print("\nMultiple DOS files found for some elements:")
            for el, files in multi.items():
                # show stems
                stems = [f.stem for f in files]
                print(f"  {el}: {', '.join(stems)}")
            sum_multi = ask_yes_no("Sum all variants into ONE curve per element?", default=True)

        for el in dos_elements:
            files = dos_groups[el]
            if len(files) == 1 or sum_multi:
                E, y = load_and_sum_dos(files, dos_orbsel[el])
            else:
                choice = Path(choose_from_list([str(p) for p in files], f"Choose DOS file for {el}", default_index=0))
                E, y = load_and_sum_dos([choice], dos_orbsel[el])
            pdos_data[el] = (E, y)

        # Total DOS shading: use TDOS/ITDOS if available
        if tdos_candidates:
            use_total = ask_yes_no("Total DOS file detected (TDOS/ITDOS). Use it for shading?", default=True)
            if use_total:
                tchoice = Path(choose_from_list([str(p) for p in tdos_candidates], "Choose total DOS file", default_index=0))
                total_dos = load_total_dos_from_file(tchoice)

    # -----------------
    # Colors (fixed across plots)
    # -----------------
    elements_needed = sorted(set(band_elements) | set(dos_elements))
    elem_colors: Dict[str, str] = {}
    print("\n--- Choose FIXED colors (same for DOS and Bands) ---")
    for i, el in enumerate(elements_needed):
        default_hex = COLOR_OPTIONS[i % len(COLOR_OPTIONS)][1]
        elem_colors[el] = choose_color_for_element(el, default_hex=default_hex)

    # -----------------
    # Energy shift and ranges
    # -----------------
    e_shift = ask_float("\nEnergy shift to subtract (E_F), so we plot E-E_F", default=0.0)
    energy_range = ask_range("Energy window (eV)", default=(-3.0, 3.0))

    # band x-range
    x_band_range = None
    if plot_mode in ("b", "bd"):
        x_band_range = ask_range(
            "Band k-range",
            default=(float(np.min(bands[0]["x"])), float(np.max(bands[0]["x"]))),
        )

    # DOS range:
    #   - bd: x-range (DOS axis)
    #   - d : y-range (DOS axis)
    dos_range = None
    if plot_mode in ("d", "bd") and dos_elements:
        # estimate a sensible max from total in energy window
        if total_dos is not None:
            Et, tot = total_dos
        else:
            # sum from elements on first grid
            Et = pdos_data[dos_elements[0]][0]
            tot = np.zeros_like(Et)
            for el in dos_elements:
                E, y = pdos_data[el]
                tot += np.interp(Et, E, y) if not np.allclose(Et, E) else y
        Es = Et - e_shift
        mask = (Es >= energy_range[0]) & (Es <= energy_range[1])
        vmax = float(np.max(tot[mask])) if np.any(mask) else float(np.max(tot))
        if plot_mode == "bd":
            dos_range = ask_range("DOS x-range (for the DOS panel)", default=(0.0, vmax * 1.05))
        else:
            dos_range = ask_range("DOS y-range (for DOS-only plot)", default=(0.0, vmax * 1.05))

    # -----------------
    # Plot style (bands)
    # -----------------
    klabels = parse_klabels(disc.klabels)

    band_style = "fat"
    norm_mode = "global"
    if plot_mode in ("b", "bd"):
        default_style = "fat" if len(band_elements) >= 2 else "blend"
        band_style = ask_choice(
            "Band plot style",
            {"fat": "Fatbands (recommended)", "blend": "RGB blend", "dom": "Dominant element"},
            default_key=default_style,
        )
        if band_style == "fat":
            nm = ask_choice(
                "Fatband linewidth normalization",
                {"global": "global (physical magnitude)", "per": "per-element (visibility boost)"},
                default_key="global",
            )
            norm_mode = "per-element" if nm == "per" else "global"

    # Show y ticks on DOS panel in combined plot?
    show_dos_y_ticks = False
    if plot_mode == "bd":
        show_dos_y_ticks = ask_yes_no("Show Energy tick labels on DOS panel too?", default=False)

    # -----------------
    # Output config
    # -----------------
    png_name = _input("\nOutput PNG filename [band_dos.png] : ").strip() or "band_dos.png"
    dpi = int(ask_float("PNG DPI (300 recommended)", default=300.0))
    show_fig = ask_yes_no("Show interactive window after saving?", default=True)

    # -----------------
    # Create figure
    # -----------------
    if plot_mode == "b":
        fig, ax = plt.subplots(figsize=(10.5, 7.0))
        if band_style == "fat":
            plot_bands_fatband(ax, bands, elem_names_all, band_elements, elem_colors, band_label_map,
                               e_shift=e_shift, energy_range=energy_range, klabels=klabels,
                               norm_mode=norm_mode)
        elif band_style == "blend":
            plot_bands_blend(ax, bands, elem_names_all, band_elements, elem_colors, band_label_map,
                             e_shift=e_shift, energy_range=energy_range, klabels=klabels)
        else:
            plot_bands_dominant(ax, bands, elem_names_all, band_elements, elem_colors, band_label_map,
                                e_shift=e_shift, energy_range=energy_range, klabels=klabels)
        if x_band_range:
            ax.set_xlim(*x_band_range)
        fig.tight_layout()

    elif plot_mode == "d":
        # DOS-only: Energy on X, DOS on Y
        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        plot_dos_horizontal(ax, pdos_data, dos_elements, elem_colors, dos_label_map,
                            e_shift=e_shift, energy_range=energy_range, total_dos=total_dos)
        if dos_range:
            ax.set_ylim(*dos_range)
        fig.tight_layout()

    else:
        fig = plt.figure(figsize=(13.5, 7.0))
        gs = fig.add_gridspec(1, 2, width_ratios=[3.4, 1.1], wspace=0.06)
        ax_b = fig.add_subplot(gs[0, 0])
        ax_d = fig.add_subplot(gs[0, 1], sharey=ax_b)

        if band_style == "fat":
            plot_bands_fatband(ax_b, bands, elem_names_all, band_elements, elem_colors, band_label_map,
                               e_shift=e_shift, energy_range=energy_range, klabels=klabels,
                               norm_mode=norm_mode)
        elif band_style == "blend":
            plot_bands_blend(ax_b, bands, elem_names_all, band_elements, elem_colors, band_label_map,
                             e_shift=e_shift, energy_range=energy_range, klabels=klabels)
        else:
            plot_bands_dominant(ax_b, bands, elem_names_all, band_elements, elem_colors, band_label_map,
                                e_shift=e_shift, energy_range=energy_range, klabels=klabels)

        plot_dos_vertical(ax_d, pdos_data, dos_elements, elem_colors, dos_label_map,
                          e_shift=e_shift, energy_range=energy_range, total_dos=total_dos,
                          show_y_ticks=show_dos_y_ticks)
        if x_band_range:
            ax_b.set_xlim(*x_band_range)
        if dos_range:
            ax_d.set_xlim(*dos_range)

        # Ensure left axis shows y tick labels
        ax_b.tick_params(axis="y", which="both", labelleft=True)

        fig.tight_layout()

    fig.savefig(png_name, dpi=dpi, bbox_inches="tight")
    print(f"\nSaved: {png_name} (dpi={dpi})")

    # GNUplot export
    if ask_yes_no("Write GNUplot export (bands_gnu.dat, dos_gnu.dat, plot_band_dos.gnu)?", default=True):
        write_gnuplot_export(folder, png_name, plot_mode, bands, elem_names_all, band_elements, band_label_map,
                             pdos_data, dos_elements, dos_label_map, total_dos, elem_colors,
                             e_shift, energy_range, klabels, x_band_range, dos_range)
        print("Wrote GNUplot files in the same folder.")

    if show_fig:
        try:
            plt.show()
        except Exception as e:
            print(f"! Could not open interactive window: {e}")

if __name__ == "__main__":
    main()


