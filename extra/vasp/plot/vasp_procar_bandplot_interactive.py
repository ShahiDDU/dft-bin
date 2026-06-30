#!/usr/bin/env python3
"""
vasp_procar_bandplot_interactive.py

Interactive projected band-structure plotter for VASP using PROCAR (+ optional OUTCAR/POSCAR/KPOINTS).
Produces publication-style plots similar to "Atom : Pt  Orbital : s/d  Spin : Up" examples:
  - total band structure
  - single-selection projected bands with a colormap + colorbar (0..1)
  - multi-selection "fatband" (bubble) overlays (e.g., Bi(p) vs Sb(d), or Si(spd), etc.)

Requirements: numpy, matplotlib

Typical VASP inputs to generate needed data:
  - Bandstructure run (non-self-consistent along k-line)
  - PROCAR written by setting LORBIT=11 (or 10/12) in INCAR (and running VASP).
    PROCAR format described on VASP Wiki (PROCAR). (See script README printed at runtime.)

Usage:
  python3 vasp_procar_bandplot_interactive.py
"""

from __future__ import annotations
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


# ----------------------------- helpers -----------------------------

def _prompt(msg: str, default: Optional[str] = None) -> str:
    if default is None:
        s = input(msg)
        return s.strip()
    s = input(f"{msg} [{default}] : ")
    s = s.strip()
    return s if s else default


def _prompt_yesno(msg: str, default_yes: bool = True) -> bool:
    d = "Y/n" if default_yes else "y/N"
    s = input(f"{msg} ({d}) : ").strip().lower()
    if not s:
        return default_yes
    return s.startswith("y")


def _parse_range(s: str) -> Optional[Tuple[float, float]]:
    s = s.strip()
    if not s:
        return None
    parts = s.replace(",", " ").split()
    if len(parts) != 2:
        raise ValueError("Expected two numbers")
    return float(parts[0]), float(parts[1])


def _choose_from_list(title: str, options: Sequence[str], default_idx: int = 0) -> str:
    print(f"\n{title}")
    for i, opt in enumerate(options, start=1):
        print(f"  {i:2d}) {opt}")
    while True:
        s = _prompt("Select option number", str(default_idx + 1))
        try:
            idx = int(s) - 1
            if 0 <= idx < len(options):
                return options[idx]
        except Exception:
            pass
        print("  ! Invalid choice. Try again.")


def _dedup_preserve(seq: Sequence[str]) -> List[str]:
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


# ----------------------------- POSCAR -----------------------------

@dataclass
class PoscarInfo:
    symbols: List[str]          # species names, e.g., ['Pt', 'Se']
    counts: List[int]           # counts per species
    atom_symbols: List[str]     # per-atom mapping length NIONS
    lattice: np.ndarray         # 3x3 real-space lattice vectors (Angstrom)
    recip_lattice: np.ndarray   # 3x3 reciprocal lattice vectors (1/Angstrom), WITHOUT 2*pi


def read_poscar(path: Path) -> PoscarInfo:
    """
    Minimal POSCAR/CONTCAR reader sufficient for:
      - element symbols and counts
      - lattice vectors for reciprocal metric (for k-distance)
    """
    lines = path.read_text().splitlines()
    if len(lines) < 8:
        raise ValueError(f"{path} too short to be POSCAR/CONTCAR")

    scale = float(lines[1].split()[0])
    lat = []
    for i in range(2, 5):
        vec = [float(x) for x in lines[i].split()[:3]]
        lat.append(vec)
    lattice = np.array(lat, dtype=float) * scale

    # detect "symbols line" vs VASP 4 format
    tokens5 = lines[5].split()
    tokens6 = lines[6].split()

    def _is_int_list(tokens: List[str]) -> bool:
        try:
            [int(x) for x in tokens]
            return True
        except Exception:
            return False

    if _is_int_list(tokens5):
        # VASP4 format: no symbols line; assume unknown species
        counts = [int(x) for x in tokens5]
        symbols = [f"X{i+1}" for i in range(len(counts))]
        coord_start = 6
    else:
        symbols = tokens5
        counts = [int(x) for x in tokens6]
        coord_start = 7

    # account for Selective dynamics
    if lines[coord_start].strip().lower().startswith("s"):
        coord_start += 1

    # Direct/Cartesian line
    coord_type = lines[coord_start].strip().lower()
    if not (coord_type.startswith("d") or coord_type.startswith("c")):
        # sometimes missing, but we don't need coords here
        pass

    atom_symbols: List[str] = []
    for sym, cnt in zip(symbols, counts):
        atom_symbols.extend([sym] * cnt)

    # reciprocal lattice without 2*pi: b = inv(A)^T
    A = lattice.T  # columns are lattice vectors
    recip = np.linalg.inv(A).T

    return PoscarInfo(symbols=symbols, counts=counts, atom_symbols=atom_symbols,
                      lattice=lattice, recip_lattice=recip)


# ----------------------------- OUTCAR -----------------------------

def read_fermi_from_outcar(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    pat = re.compile(r"E-fermi\s*:\s*([+-]?\d+(\.\d+)?([Ee][+-]?\d+)?)")
    try:
        with path.open("r", errors="ignore") as f:
            for line in f:
                m = pat.search(line)
                if m:
                    return float(m.group(1))
    except Exception:
        return None
    return None


# ----------------------------- KPOINTS labels -----------------------------

@dataclass
class KPathInfo:
    tick_positions: List[float]
    tick_labels: List[str]
    vline_positions: List[float]


def parse_kpoints_line_mode(path: Path, kdist: np.ndarray) -> Optional[KPathInfo]:
    """
    Parse VASP KPOINTS in Line-mode to obtain tick labels.
    Works best if KPOINTS is line-mode (used for band structures).
    If parsing fails, return None and caller can fall back.
    """
    if not path.exists():
        return None
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    if len(lines) < 5:
        return None
    try:
        nline = int(lines[1].split()[0])
    except Exception:
        return None
    if "line" not in lines[2].lower():
        return None

    # After the coordinate-system line, the remaining lines are endpoints pairs.
    # Typical format:
    #   kx ky kz Label
    #   kx ky kz Label
    #   kx ky kz Label
    #   kx ky kz Label
    # ...
    # where (1,2) is segment1, (3,4) is segment2, ...
    pts = lines[4:]
    # Keep only lines with at least 3 numbers
    parsed = []
    for ln in pts:
        parts = ln.split()
        if len(parts) < 3:
            continue
        # label is optional
        label = parts[3] if len(parts) >= 4 else ""
        parsed.append(label)

    if len(parsed) < 2:
        return None
    # segments = len(parsed)//2
    segs = len(parsed) // 2
    labels = []
    # first start label
    labels.append(parsed[0] if parsed[0] else "")
    for s in range(segs):
        end_label = parsed[2*s + 1] if parsed[2*s + 1] else ""
        labels.append(end_label)

    # tick positions based on nline and segments
    # total points expected = segs * nline
    expected = segs * nline
    if expected == len(kdist):
        tick_idx = [0] + [(i+1)*nline - 1 for i in range(segs)]
        tick_positions = [float(kdist[i]) for i in tick_idx]
        tick_labels = labels
        vline_positions = tick_positions
        # Clean labels: 'G' -> Γ if user wrote G; also handle '\Gamma'
        tick_labels = [lab.replace("G", "Γ").replace("\\Gamma", "Γ") for lab in tick_labels]
        return KPathInfo(tick_positions=tick_positions, tick_labels=tick_labels, vline_positions=vline_positions)

    # fallback: can't reconcile count
    return None


def _format_klabel(label: str) -> str:
    """Pretty formatting for high-symmetry labels."""
    lab = label.strip()
    if not lab:
        return lab
    # Common conventions
    if lab.lower() in {"g", "gamma", "\\gamma", "\\Gamma".lower()}:
        lab = "Γ"
    lab = lab.replace("\\Gamma", "Γ").replace("Gamma", "Γ").replace("G", "Γ")

    # Convert underscores with digits to subscripts for matplotlib, e.g. X_1 -> X$_1$
    lab = re.sub(r"_(\d+)", r"$_\1$", lab)
    return lab


def parse_klabels_file(path: Path, kdist: np.ndarray) -> Tuple[Optional[KPathInfo], np.ndarray]:
    """
    Parse VASPKIT-style KLABELS file (label + cumulative k-distance). Returns:
      (KPathInfo or None, kdist_used)

    KLABELS typically stores distances that may differ from our computed kdist by a constant
    scale factor (often 2π). If so, we rescale kdist to match KLABELS.
    """
    if not path.exists():
        return None, kdist

    raw_pos: List[float] = []
    raw_lab: List[str] = []
    for ln in path.read_text().splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        # last token should be a float coordinate
        try:
            x = float(parts[-1])
        except Exception:
            continue
        lab = parts[0]
        raw_pos.append(x)
        raw_lab.append(_format_klabel(lab))

    if len(raw_pos) < 2 or kdist.size < 2:
        return None, kdist

    # Rescale kdist if KLABELS uses a different scale (commonly 2π)
    kmax = float(kdist[-1])
    lmax = float(raw_pos[-1])
    scale = 1.0
    if kmax > 0 and lmax > 0:
        scale = lmax / kmax
        # If scale is pathological, ignore it
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0

    kdist_used = kdist * scale

    # Snap tick positions to the nearest actual k-point distance to avoid small mismatches
    tick_pos: List[float] = []
    tick_lab: List[str] = []
    for x, lab in zip(raw_pos, raw_lab):
        idx = int(np.argmin(np.abs(kdist_used - x)))
        xs = float(kdist_used[idx])
        if tick_pos and abs(xs - tick_pos[-1]) < 1e-7:
            continue
        tick_pos.append(xs)
        tick_lab.append(lab)

    return KPathInfo(tick_positions=tick_pos, tick_labels=tick_lab, vline_positions=tick_pos), kdist_used


# ----------------------------- PROCAR parsing -----------------------------

@dataclass
class ProcarData:
    nkpts: int
    nbands: int
    nions: int
    spin_channels: List[str]           # e.g. ['up'] or ['up','down']
    orbital_labels: List[str]          # e.g. ['s','py',...,'tot']
    kvecs: np.ndarray                  # (nkpts,3)
    energies: np.ndarray               # (nspin,nkpts,nbands)
    proj_elem: np.ndarray              # (nspin,nkpts,nbands,nelems,norb) aggregated by element
    elements: List[str]                # element symbols (nelems)


_HEADER_RE = re.compile(r"#\s*of\s*k-points:\s*(\d+)\s*#\s*of\s*bands:\s*(\d+)\s*#\s*of\s*ions:\s*(\d+)", re.I)
_KPOINT_RE = re.compile(r"k-point\s+(\d+)\s*:\s*([+-]?\d+(\.\d+)?([Ee][+-]?\d+)?)\s+([+-]?\d+(\.\d+)?([Ee][+-]?\d+)?)\s+([+-]?\d+(\.\d+)?([Ee][+-]?\d+)?)", re.I)
_BAND_RE = re.compile(r"band\s+(\d+)\s*#\s*energy\s*([+-]?\d+(\.\d+)?([Ee][+-]?\d+)?)\s*#\s*occ\.\s*([+-]?\d+(\.\d+)?([Ee][+-]?\d+)?)", re.I)
_SPIN_RE = re.compile(r"spin\s+component\s+(\d+)", re.I)


def parse_procar_aggregate_by_element(
    procar_path: Path,
    atom_symbols: List[str],
    elements: List[str],
    skip_noncollinear_magnetization_blocks: bool = True,
) -> ProcarData:
    """
    Parse PROCAR and aggregate projections by element symbol and orbital.

    - Supports:
        * ISPIN=1 (single channel)
        * ISPIN=2 (two channels), detected via "spin component" lines or by k-point reset
        * LNONCOLLINEAR output: we keep ONLY the first (wavefunction projection) block and skip
          the additional three magnetization blocks (x,y,z) by default.

    Returns arrays suitable for building arbitrary orbital combinations later without re-reading PROCAR.
    """
    if not procar_path.exists():
        raise FileNotFoundError(f"PROCAR not found: {procar_path}")

    nelems = len(elements)
    elem_to_idx = {e: i for i, e in enumerate(elements)}
    atom_to_elem_idx = [elem_to_idx[sym] for sym in atom_symbols]

    nkpts = nbands = nions = None
    orbital_labels: List[str] = []
    norb = None

    # We'll allocate for up to 2 spin channels; if only one exists, second remains zero.
    max_spin = 2
    energies = None
    proj_elem = None
    kvecs = None

    spin = 0
    spin_seen_explicit = False
    last_kpoint_num = 0
    parsed_any_band = False
    noncollinear_detected = False

    # We'll run a line-buffered parser because we need "lookahead" after 'tot' line in noncollinear.
    with procar_path.open("r", errors="ignore") as f:
        pending: Optional[str] = None

        def _next_line() -> Optional[str]:
            nonlocal pending
            if pending is not None:
                ln = pending
                pending = None
                return ln
            return f.readline()

        while True:
            line = _next_line()
            if not line:
                break
            line_stripped = line.strip()

            if not line_stripped:
                continue

            # header
            if nkpts is None:
                m = _HEADER_RE.search(line)
                if m:
                    nkpts = int(m.group(1))
                    nbands = int(m.group(2))
                    nions = int(m.group(3))
                    kvecs = np.zeros((nkpts, 3), dtype=float)
                    continue

            # explicit spin component lines (often present for ISPIN=2)
            mspin = _SPIN_RE.match(line_stripped)
            if mspin:
                spin_seen_explicit = True
                sp = int(mspin.group(1)) - 1
                spin = 0 if sp < 0 else sp
                spin = min(spin, max_spin - 1)
                continue

            # k-point
            mk = _KPOINT_RE.match(line_stripped)
            if mk:
                k_num = int(mk.group(1))
                # infer spin down if no explicit spin markers and k-point counter resets
                if (not spin_seen_explicit) and parsed_any_band and spin == 0 and k_num == 1 and last_kpoint_num == nkpts:
                    spin = 1  # spin-down
                last_kpoint_num = k_num
                kidx = k_num - 1
                if 0 <= kidx < nkpts:
                    kvecs[kidx, 0] = float(mk.group(2))
                    kvecs[kidx, 1] = float(mk.group(5))
                    kvecs[kidx, 2] = float(mk.group(8))
                continue

            # band line
            mb = _BAND_RE.match(line_stripped)
            if mb:
                parsed_any_band = True
                bidx = int(mb.group(1)) - 1
                E = float(mb.group(2))

                # We need to know current kidx; infer from last_kpoint_num
                kidx = last_kpoint_num - 1
                if kidx < 0 or kidx >= nkpts or bidx < 0 or bidx >= nbands:
                    # skip malformed
                    continue

                # Next non-empty line is header 'ion ...'
                header = _next_line()
                while header and not header.strip():
                    header = _next_line()
                if not header:
                    break
                header_str = header.strip()

                if header_str.lower().startswith("ion"):
                    cols = header_str.split()
                    # cols[0] == 'ion'
                    orbital_labels = cols[1:]
                    norb = len(orbital_labels)

                    # allocate arrays on first encounter
                    if energies is None:
                        energies = np.zeros((max_spin, nkpts, nbands), dtype=np.float32)
                        proj_elem = np.zeros((max_spin, nkpts, nbands, nelems, norb), dtype=np.float32)

                    energies[spin, kidx, bidx] = E

                    # read ion lines until 'tot'
                    for _ in range(nions + 1):  # includes tot line
                        ln = _next_line()
                        if not ln:
                            break
                        if not ln.strip():
                            continue
                        parts = ln.split()
                        if not parts:
                            continue
                        if parts[0].lower() == "tot":
                            # end of first (projection) block
                            # optionally skip noncollinear magnetization blocks
                            if skip_noncollinear_magnetization_blocks:
                                # lookahead: if next line is an ion-index line, we are in noncollinear mode:
                                # there are 3 additional blocks of (nions+1) lines each.
                                peek = _next_line()
                                if peek:
                                    pk = peek.strip().split()
                                    if pk and pk[0].isdigit() and len(pk) >= (norb + 1):
                                        noncollinear_detected = True
                                        # skip remaining lines of 3 blocks, including this peek line
                                        # total lines to skip in extra blocks = 3*(nions+1)
                                        remaining = 3 * (nions + 1) - 1
                                        for _skip in range(remaining):
                                            _ = _next_line()
                                        # after skipping, continue normal parsing
                                    else:
                                        # not noncollinear; keep peek for main loop
                                        pending = peek
                            break

                        # ion line
                        if parts[0].isdigit() and len(parts) >= (norb + 1):
                            ion = int(parts[0]) - 1
                            if 0 <= ion < len(atom_to_elem_idx):
                                eidx = atom_to_elem_idx[ion]
                                vals = parts[1:1+norb]
                                # accumulate
                                try:
                                    proj_elem[spin, kidx, bidx, eidx, :] += np.array([float(x) for x in vals], dtype=np.float32)
                                except Exception:
                                    pass
                    continue

    if nkpts is None or nbands is None or nions is None or energies is None or proj_elem is None or kvecs is None:
        raise RuntimeError("Failed to parse PROCAR (missing header or data). Ensure PROCAR is complete and LORBIT>=10.")

    # decide spin_channels label
    # If spin==1 ever got filled, treat as ISPIN=2.
    has_spin2 = bool(np.any(energies[1, :, :] != 0.0))
    if has_spin2:
        spin_channels = ["up", "down"]
    else:
        # In non-collinear/SOC runs, PROCAR prints 3 extra magnetization blocks (x,y,z).
        # In that case, there is no spin-up/spin-down decomposition; treat it as a single 'tot' channel.
        spin_channels = ["tot"] if noncollinear_detected else ["up"]

    return ProcarData(
        nkpts=nkpts,
        nbands=nbands,
        nions=nions,
        spin_channels=spin_channels,
        orbital_labels=orbital_labels,
        kvecs=kvecs,
        energies=energies[: (2 if has_spin2 else 1), :, :],
        proj_elem=proj_elem[: (2 if has_spin2 else 1), :, :, :, :],
        elements=elements,
    )


# ----------------------------- orbital expression -----------------------------

def available_orbitals_summary(orb_labels: List[str]) -> str:
    return ", ".join(orb_labels)


def resolve_orbital_expr(expr: str, orb_labels: List[str]) -> Tuple[str, List[str]]:
    """
    Resolve an orbital expression into a list of orbital columns to sum.
    Accepts:
      - tot
      - s, p, d, f (expands if px/py/pz etc exist)
      - sp, pd, spd
      - pxy (=px+py)
      - px+py+pz (custom)
      - p=px+py+pz (label override)
    Returns: (label, orbitals_list)
    """
    expr0 = expr.strip()
    if not expr0:
        return "tot", ["tot"]

    label = expr0
    expr_clean = expr0.strip().lower().replace(" ", "")

    if "=" in expr_clean:
        left, right = expr_clean.split("=", 1)
        if left:
            label = left
        expr_clean = right

    # helper: expand group if possible
    orb_set = set([o.lower() for o in orb_labels])

    def has(*names: str) -> bool:
        return all(n in orb_set for n in names)

    def expand_token(tok: str) -> List[str]:
        if tok == "tot":
            return ["tot"] if "tot" in orb_set else ["tot"]
        if tok == "s":
            return ["s"] if "s" in orb_set else []
        if tok == "p":
            if has("px", "py", "pz"):
                return ["px", "py", "pz"]
            if "p" in orb_set:
                return ["p"]
            # sometimes only px,py,pz exist; already handled; else empty
            return []
        if tok == "d":
            d5 = ["dxy", "dyz", "dz2", "dxz", "dx2-y2"]
            if all(d in orb_set for d in d5):
                return d5
            if "d" in orb_set:
                return ["d"]
            return []
        if tok == "f":
            if "f" in orb_set:
                return ["f"]
            # full f not handled
            return []
        if tok in ("sp", "ps"):
            return expand_token("s") + expand_token("p")
        if tok in ("pd", "dp"):
            return expand_token("p") + expand_token("d")
        if tok in ("sd", "ds"):
            return expand_token("s") + expand_token("d")
        if tok == "spd" or tok == "sdp" or tok == "psd" or tok == "pds" or tok == "dsp" or tok == "dps":
            return expand_token("s") + expand_token("p") + expand_token("d")
        if tok in ("pxy", "p_xy"):
            if has("px", "py"):
                return ["px", "py"]
            return []
        # raw orbital
        return [tok] if tok in orb_set else []

    # parse by '+'
    tokens = [t for t in expr_clean.split("+") if t]
    out: List[str] = []
    for t in tokens:
        out.extend(expand_token(t))

    # dedup while keeping order
    out = _dedup_preserve(out)

    if not out:
        raise ValueError(f"Could not resolve orbital expression '{expr0}'. Available: {available_orbitals_summary(orb_labels)}")

    # If label was default (no '='), keep pretty label like 'p' or 'px+py'
    if "=" not in expr0:
        label = expr0.strip()

    return label, out


# ----------------------------- selection / weights -----------------------------

@dataclass
class Selection:
    name: str               # e.g., "Pt(d)" or "Bi(p)"
    elements: List[str]     # element symbols to sum
    orbitals: List[str]     # orbital columns to sum
    spin: str               # 'up'/'down' (collinear) or 'up' for non-spin
    color: Optional[str] = None  # for fatband overlays


def compute_selection_weight(data: ProcarData, sel: Selection) -> np.ndarray:
    """
    Returns weights array shape (nkpts, nbands) for the selection, summed over elements+orbitals.
    """
    if sel.spin not in data.spin_channels:
        raise ValueError(f"Spin '{sel.spin}' not available. Available: {data.spin_channels}")

    spin_idx = data.spin_channels.index(sel.spin)
    elem_idx = [data.elements.index(e) for e in sel.elements]
    orb_idx = [data.orbital_labels.index(o) for o in sel.orbitals]

    # proj_elem shape: (nspin,nkpts,nbands,nelems,norb)
    w = data.proj_elem[spin_idx, :, :, :, :][:, :, elem_idx, :][:, :, :, orb_idx].sum(axis=(2, 3))
    return w  # (nkpts, nbands)


# ----------------------------- k-distance -----------------------------

def compute_kdistance(kvecs: np.ndarray, recip_lattice: Optional[np.ndarray]) -> np.ndarray:
    """
    Compute cumulative distance along k-path.
    If recip_lattice is provided (3x3), convert fractional k to cart and use Euclidean distance.
    """
    if recip_lattice is not None:
        kcart = kvecs @ recip_lattice  # (nkpts,3)
    else:
        kcart = kvecs

    dk = np.diff(kcart, axis=0)
    step = np.linalg.norm(dk, axis=1)
    kdist = np.concatenate([[0.0], np.cumsum(step)])
    return kdist


# ----------------------------- plotting -----------------------------

def plot_total_bands(ax, kdist, energies, color="red", lw=2.0, alpha=1.0):
    nk, nb = energies.shape
    for b in range(nb):
        ax.plot(kdist, energies[:, b], color=color, lw=lw, alpha=alpha)


def plot_projected_colormap(ax, kdist, energies, weights, cmap_name="plasma", lw=2.2, vmin=0.0, vmax=1.0):
    """
    Plot band lines where line color follows weights using a colormap.
    weights shape (nkpts, nbands) in [0,1] preferred.
    """
    cmap = plt.get_cmap(cmap_name)

    nk, nb = energies.shape
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    # Build one LineCollection per band (fast enough for typical sizes)
    collections = []
    for b in range(nb):
        x = kdist
        y = energies[:, b]
        w = weights[:, b]
        # segments
        points = np.column_stack([x, y]).reshape(-1, 1, 2)
        segs = np.concatenate([points[:-1], points[1:]], axis=1)
        # color per segment: average endpoint weights
        seg_w = 0.5 * (w[:-1] + w[1:])
        lc = LineCollection(segs, array=seg_w, cmap=cmap, norm=norm, linewidth=lw, alpha=1.0)
        ax.add_collection(lc)
        collections.append(lc)

    # return representative collection for colorbar
    return collections[0] if collections else None


def plot_fatband_overlay(ax, kdist, energies, weights, color="red", size_scale=80.0, alpha=0.85, label=None):
    """
    Scatter fatband overlay: marker size ~ weights.
    """
    nk, nb = energies.shape
    xs = np.repeat(kdist[:, None], nb, axis=1).ravel()
    ys = energies.ravel()
    ws = weights.ravel()
    # normalize sizes for visibility
    sizes = (ws * size_scale).clip(0.0, None)
    ax.scatter(xs, ys, s=sizes, c=color, alpha=alpha, edgecolors="none", label=label)


def style_band_axes(ax, kinfo: Optional[KPathInfo], ylab="E - E$_f$ (eV)", xlab="Wavevector k",
                    fermi_line_at=0.0, vlines: bool = True, grid: bool = True):
    ax.set_ylabel(ylab)
    ax.set_xlabel(xlab)
    ax.axhline(fermi_line_at, color="k", lw=1.0, ls="-", alpha=0.9)

    if kinfo is not None:
        ax.set_xticks(kinfo.tick_positions)
        ax.set_xticklabels(kinfo.tick_labels)
        if vlines:
            for xv in kinfo.vline_positions:
                ax.axvline(xv, color="k", lw=1.0, alpha=0.5)
    if grid:
        ax.grid(True, which="major", axis="both", alpha=0.25)


def export_gnuplot_colormap(path: Path, kdist: np.ndarray, energies: np.ndarray, weights01: np.ndarray):
    """
    Export a gnuplot-friendly file:
      columns: kdist  energy  weight
    with blank lines between bands.
    """
    nk, nb = energies.shape
    with path.open("w") as f:
        f.write("# kdist  energy(eV)  weight(0..1)\n")
        for b in range(nb):
            for i in range(nk):
                f.write(f"{kdist[i]:.10f} {energies[i,b]:.10f} {weights01[i,b]:.10f}\n")
            f.write("\n")


def write_gnuplot_script(path: Path, datafile: str, outpng: str, title: str, xlabel: str, ylabel: str,
                         xtics: Optional[List[Tuple[float, str]]] = None,
                         yrange: Optional[Tuple[float, float]] = None,
                         palette: str = "defined (0 'black', 0.2 'blue', 0.5 'red', 0.8 'orange', 1 'yellow')"):
    """
    Simple gnuplot script for colormap lines:
      plot 'data' u 1:2:3 w l lc palette
    """
    with path.open("w") as f:
        f.write("set terminal pngcairo size 1200,900 enhanced font ',20'\n")
        f.write(f"set output '{outpng}'\n")
        f.write("set border lw 2\n")
        f.write("set tics out\n")
        f.write(f"set title '{title}'\n")
        f.write(f"set xlabel '{xlabel}'\n")
        f.write(f"set ylabel '{ylabel}'\n")
        if yrange is not None:
            f.write(f"set yrange [{yrange[0]}:{yrange[1]}]\n")
        if xtics is not None and len(xtics) > 0:
            # format: ("G" 0.0, "K" 1.0, ...)
            tstr = ", ".join([f"'{lab}' {pos}" for pos, lab in xtics])
            f.write(f"set xtics ({tstr})\n")
        f.write("set cblabel 'Projection weight'\n")
        f.write("set cbrange [0:1]\n")
        f.write(f"set palette {palette}\n")
        f.write("set key off\n")
        f.write(f"plot '{datafile}' using 1:2:3 with lines lc palette lw 2\n")


# ----------------------------- main interactive -----------------------------

def find_default_vasp_files(folder: Path) -> Dict[str, Path]:
    candidates = {
        "PROCAR": folder / "PROCAR",
        "OUTCAR": folder / "OUTCAR",
        "POSCAR": folder / "POSCAR",
        "CONTCAR": folder / "CONTCAR",
        "KPOINTS": folder / "KPOINTS",
        "KLABELS": folder / "KLABELS",
    }
    return candidates


def main() -> int:
    print("\nVASP PROCAR projected band plotter (interactive)")
    print("------------------------------------------------")
    print("This script reads: PROCAR (+ POSCAR/CONTCAR + optional OUTCAR/KPOINTS).")
    print("To have PROCAR projections, run VASP with LORBIT=11 (or 10/12).")
    print("For ISPIN=2, PROCAR contains both spin channels; for LNONCOLLINEAR it contains extra magnetization blocks.\n")

    folder = Path(_prompt("Folder with VASP files", ".")).expanduser().resolve()
    if not folder.exists():
        print(f"ERROR: folder not found: {folder}")
        return 2

    files = find_default_vasp_files(folder)

    # POSCAR/CONTCAR
    poscar_path = files["CONTCAR"] if files["CONTCAR"].exists() else files["POSCAR"]
    if not poscar_path.exists():
        print("ERROR: POSCAR/CONTCAR not found. Needed to map atoms -> elements.")
        return 2
    pos = read_poscar(poscar_path)
    print(f"POSCAR: elements = {pos.symbols} counts = {pos.counts} (NIONS={len(pos.atom_symbols)})")

    # PROCAR
    procar_path = files["PROCAR"]
    if not procar_path.exists():
        print("ERROR: PROCAR not found in folder. Put PROCAR here or run with LORBIT=11.")
        return 2

    # OUTCAR fermi
    ef = read_fermi_from_outcar(files["OUTCAR"])
    if ef is None:
        ef_str = _prompt("Fermi energy not found in OUTCAR. Enter E_F (eV) to shift (or 0)", "0.0")
        ef = float(ef_str)
    else:
        print(f"OUTCAR: detected E_F = {ef:.6f} eV")

    # Parse PROCAR (aggregate)
    print("\nParsing PROCAR (this can take time for large files)...")
    data = parse_procar_aggregate_by_element(procar_path, pos.atom_symbols, pos.symbols)
    print(f"PROCAR: NKPTS={data.nkpts}, NBANDS={data.nbands}, NIONS={data.nions}, spins={data.spin_channels}")
    print(f"Orbitals available: {available_orbitals_summary(data.orbital_labels)}")

    # Quick sanity check: do element-projected weights look normalized?
    if "tot" in data.orbital_labels:
        itot = data.orbital_labels.index("tot")
        # sum over elements, keep (nkpts,nbands)
        totw = data.proj_elem[0, :, :, :, itot].sum(axis=2)
        print(
            "PROCAR weight sanity (sum over elements of 'tot' column): "
            f"min={float(np.min(totw)):.3f}, mean={float(np.mean(totw)):.3f}, max={float(np.max(totw)):.3f}"
        )

    # k-distance + labels
    kdist = compute_kdistance(data.kvecs, pos.recip_lattice)
    kinfo: Optional[KPathInfo] = None

    # Prefer VASPKIT-style KLABELS if present (often gives nicer labels + consistent tick positions)
    if files.get("KLABELS") is not None and files["KLABELS"].exists():
        kinfo, kdist = parse_klabels_file(files["KLABELS"], kdist)
        if kinfo is not None:
            print(f"Using k-path labels from KLABELS ({files['KLABELS'].name})")

    # Fallback: parse Line-mode KPOINTS (if it contains labels)
    if kinfo is None:
        kinfo = parse_kpoints_line_mode(files["KPOINTS"], kdist)
        if kinfo is not None:
            print(f"Using k-path labels from KPOINTS ({files['KPOINTS'].name})")
        else:
            print("No k-path labels found (KLABELS or line-mode KPOINTS). x-axis will be k-distance only.")

    # Choose plot mode
    plot_mode = _choose_from_list("What do you want to plot?", [
        "Total band structure",
        "Projected bands (single selection, colormap + colorbar)",
        "Projected bands (multi-selection fatband overlays)",
    ], default_idx=1)

    # Choose spin channel
    spin = data.spin_channels[0]
    if len(data.spin_channels) > 1:
        spin = _choose_from_list("Select spin channel", data.spin_channels, default_idx=0)

    # shift energy
    shift = _prompt_yesno("Shift energies so that E_F = 0 ?", default_yes=True)

    # y-range
    yr = None
    try:
        yr = _parse_range(_prompt("Energy window ymin ymax (eV). Blank = auto", ""))
    except Exception:
        print("  ! Invalid range; using auto.")

    # x-range (k-distance)
    xr = None
    try:
        xr = _parse_range(_prompt("k-distance window xmin xmax. Blank = full", ""))
    except Exception:
        print("  ! Invalid range; using full.")

    # figure styling
    dpi = int(_prompt("PNG DPI", "250"))
    out_prefix = _prompt("Output prefix (without extension)", "band_proj")

    # energies selection
    e = data.energies[data.spin_channels.index(spin)].copy()
    if shift:
        e = e - ef

    if plot_mode == "Total band structure":
        fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
        plot_total_bands(ax, kdist, e, color="red", lw=2.4, alpha=0.95)
        style_band_axes(ax, kinfo, fermi_line_at=0.0 if shift else ef)
        ax.set_title("Total Band Structure")
        if yr: ax.set_ylim(*yr)
        if xr: ax.set_xlim(*xr)
        out_png = folder / f"{out_prefix}_total.png"
        fig.savefig(out_png, dpi=dpi)
        print(f"Saved: {out_png}")
        plt.show() if _prompt_yesno("Show plot window now?", default_yes=True) else None
        return 0

    # element selection
    print("\nAvailable elements:", ", ".join(data.elements))
    if plot_mode == "Projected bands (single selection, colormap + colorbar)":
        elem = _prompt("Element to project (e.g., Pt)", data.elements[0])
        if elem not in data.elements:
            print(f"ERROR: element '{elem}' not in POSCAR. Available: {data.elements}")
            return 2
        expr = _prompt("Orbital expression (e.g., s, d, p, spd, px+py, tot)", "tot")
        try:
            lab, orbs = resolve_orbital_expr(expr, data.orbital_labels)
        except Exception as ex:
            print(f"ERROR: {ex}")
            return 2
        sel_name = f"{elem}({lab})"
        sel = Selection(name=sel_name, elements=[elem], orbitals=orbs, spin=spin)

        w = compute_selection_weight(data, sel)  # (nkpts,nbands)

        # PROCAR weights are typically already in the 0..1 range (per band), because they are projections.
        # Users sometimes want the *absolute* weight (0..1) instead of re-scaling by the maximum.
        wmax = float(np.max(w))
        wmin = float(np.min(w))
        likely_normalized = (wmax <= 1.05) and (wmin >= -1e-6)
        if likely_normalized:
            print(f"Detected projection weights already ~normalized (min={wmin:.3g}, max={wmax:.3g}).")

        if wmax <= 0:
            print("WARNING: all weights are zero for this selection.")
            w01 = w
            vmin, vmax = 0.0, 1.0
        else:
            norm_mode = _choose_from_list(
                "Weight handling for colorbar",
                [
                    "Use raw weights (recommended if already 0..1)",
                    "Clamp raw weights to 0..1",
                    "Normalize by max (0..1) [relative scaling]",
                    "Use raw weights, auto colorbar [0..max]",
                ],
                default_idx=0 if likely_normalized else 2,
            )
            if norm_mode.startswith("Use raw weights (recommended"):
                w01 = w
                vmin, vmax = 0.0, 1.0 if likely_normalized else wmax
            elif norm_mode.startswith("Clamp raw"):
                w01 = np.clip(w, 0.0, 1.0)
                vmin, vmax = 0.0, 1.0
            elif norm_mode.startswith("Normalize"):
                w01 = w / wmax
                vmin, vmax = 0.0, 1.0
            else:
                w01 = w
                vmin, vmax = 0.0, wmax
        cmap = _choose_from_list("Colormap", ["plasma", "inferno", "magma", "viridis", "cividis"], default_idx=0)
        lw = float(_prompt("Band line width", "2.4"))

        fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
        mappable = plot_projected_colormap(ax, kdist, e, w01, cmap_name=cmap, lw=lw, vmin=vmin, vmax=vmax)
        style_band_axes(ax, kinfo, fermi_line_at=0.0 if shift else ef)
        ax.set_title(f"Atom : {elem}    Orbital : {lab}    Spin : {spin.capitalize()}")
        if yr: ax.set_ylim(*yr)
        if xr: ax.set_xlim(*xr)

        if mappable is not None:
            cb = fig.colorbar(mappable, ax=ax, pad=0.02)
            cb.set_label("Projection weight")
        out_png = folder / f"{out_prefix}_{elem}_{lab}_{spin}.png"
        fig.savefig(out_png, dpi=dpi)
        print(f"Saved: {out_png}")

        # export gnuplot
        if _prompt_yesno("Export GNUplot data + script for this plot?", default_yes=True):
            gdir = folder / f"{out_prefix}_gnu"
            gdir.mkdir(exist_ok=True)
            datafile = gdir / "bands_proj.dat"
            export_gnuplot_colormap(datafile, kdist, e, w01 if isinstance(w01, np.ndarray) else w)
            xtics = None
            if kinfo is not None:
                xtics = [(pos, lab) for pos, lab in zip(kinfo.tick_positions, kinfo.tick_labels)]
            gnu = gdir / "plot_projected.gnu"
            write_gnuplot_script(
                gnu,
                datafile=str(datafile.name),
                outpng="projected.png",
                title=f"{sel_name} spin {spin}",
                xlabel="Wavevector k",
                ylabel="E - Ef (eV)" if shift else "Energy (eV)",
                xtics=xtics,
                yrange=yr,
            )
            print(f"GNUplot export written to: {gdir}")
            print(f"  Run: cd {gdir} && gnuplot plot_projected.gnu")
        plt.show() if _prompt_yesno("Show plot window now?", default_yes=True) else None
        return 0

    # multi-selection fatband overlays
    if plot_mode == "Projected bands (multi-selection fatband overlays)":
        # Base bands
        base_color = _prompt("Base band line color", "black")
        base_lw = float(_prompt("Base band line width", "1.2"))
        nsel = int(_prompt("How many projections to overlay (e.g., 2)", "2"))
        sels: List[Selection] = []
        print("\nFor each selection, choose element and orbital expression (different per element allowed).")
        print("Examples:")
        print("  Si spd    -> type: spd or s+p+d")
        print("  Bi p      -> type: p")
        print("  Sb d      -> type: d")
        print("  Te px+py  -> type: px+py\n")

        # color options
        color_opts = ["red", "green", "blue", "orange", "purple", "magenta", "cyan", "brown", "tab:blue", "tab:orange", "tab:green", "tab:red"]
        for i in range(nsel):
            print(f"\n--- Selection {i+1}/{nsel} ---")
            elem = _prompt("Element", data.elements[min(i, len(data.elements)-1)])
            if elem not in data.elements:
                print(f"  ! '{elem}' not in elements; try again.")
                elem = _choose_from_list("Pick element", data.elements, default_idx=0)
            expr = _prompt("Orbital expression (tot/s/p/d/spd/px+py/etc)", "tot")
            lab, orbs = resolve_orbital_expr(expr, data.orbital_labels)
            color = _choose_from_list("Color", color_opts, default_idx=i % len(color_opts))
            name = f"{elem}({lab})"
            sels.append(Selection(name=name, elements=[elem], orbitals=orbs, spin=spin, color=color))

        size_scale = float(_prompt("Fatband marker size scale (bigger = thicker bubbles)", "80"))

        # Decide default normalization behavior:
        # If weights already lie in ~[0,1], per-selection normalization removes absolute meaning (but can improve visibility).
        maxes = []
        for _sel in sels:
            try:
                _wtmp = compute_selection_weight(data, _sel)
                maxes.append(float(np.max(_wtmp)))
            except Exception:
                pass
        likely_normalized_all = (len(maxes) > 0) and all((m <= 1.05) for m in maxes if m > 0)
        if likely_normalized_all:
            print("Detected fatband weights already ~normalized (<=1). Default: NO per-selection normalization (keeps absolute meaning).")
        norm_each = _prompt_yesno(
            "Normalize each selection by its own max? (visibility boost; breaks absolute comparison)",
            default_yes=(not likely_normalized_all),
        )

        size_power = float(_prompt("Fatband size exponent (1=linear, 0.5=sqrt for visibility)", "1"))

        fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
        plot_total_bands(ax, kdist, e, color=base_color, lw=base_lw, alpha=0.75)

        for sel in sels:
            w = compute_selection_weight(data, sel)
            if norm_each and np.max(w) > 0:
                w = w / float(np.max(w))
            # Optional non-linear scaling for visibility (e.g. sqrt)
            w_plot = np.clip(w, 0.0, None)
            if abs(size_power - 1.0) > 1e-12:
                w_plot = w_plot ** size_power
            plot_fatband_overlay(ax, kdist, e, w_plot, color=sel.color or "red", size_scale=size_scale, alpha=0.85, label=sel.name)

        style_band_axes(ax, kinfo, fermi_line_at=0.0 if shift else ef)
        ax.set_title(f"Projected fatbands (spin: {spin})")
        ax.legend(frameon=True, fontsize=12, loc="best")
        if yr: ax.set_ylim(*yr)
        if xr: ax.set_xlim(*xr)

        out_png = folder / f"{out_prefix}_fatbands_{spin}.png"
        fig.savefig(out_png, dpi=dpi)
        print(f"Saved: {out_png}")
        plt.show() if _prompt_yesno("Show plot window now?", default_yes=True) else None
        return 0

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)


