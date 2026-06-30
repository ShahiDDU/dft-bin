#!/usr/bin/env python3
"""qe_effective_mass.py

Effective mass from Quantum ESPRESSO band energies.

What this script can do
-----------------------
1) **1D effective mass along a band path** (default)
   - Uses a QE `bands.x` output file (`filband`, e.g. `espresso.bands.dat`)
   - Fits a parabola E(s) near an extremum (CBM / VBM / manual)
   - Returns curvature and m*/m0 along the **path coordinate** s (Å⁻¹)

2) **Effective mass tensor (2D or 3D) from a k-point cloud** (fit mode: tensor)
   - Uses the same `bands.x` `filband` file, but requires k-points that span
     a **plane** (rank=2) or a **volume** (rank=3) around the chosen k-point.
   - Fits a quadratic form E(Δk) and extracts the Hessian H = ∂²E/∂kᵢ∂kⱼ.
   - Converts to effective mass(es):  m*(u) = ħ² / (uᵀ H u).
   - Reports principal masses (eigen-directions) and (for rank=3) the full tensor.

Input files
-----------
Required:
  --bands   bands.x output (filband), the file read by plotband.x

Strongly recommended:
  --pwout   a pw.x output (SCF or BANDS) that contains lattice parameter (alat)
           and reciprocal lattice vectors b(1..3). This lets us convert k to Å⁻¹.

Optional:
  --dos     dos.x output file to read EFermi (supports: "EFermi = 6.327 eV")

Notes / limitations
-------------------
- QE band paths (high-symmetry lines) are typically **1D**, so tensor mode will
  usually detect rank=1 and fall back to a 1D directional mass.
- For a true 3D tensor, run a "bands" calculation on a small k-grid around your
  extremum (e.g., Γ-centered) so that k-points span 3D.

Examples
--------
1) 1D effective mass along your band path, manual selection
  python qe_effective_mass.py --bands espresso.bands.dat --pwout espresso.log.scf --band-in espresso.band.in

2) Automatic CBM mass (needs EFermi from DOS or pwout)
  python qe_effective_mass.py --bands espresso.bands.dat --pwout espresso.log.scf --dos espresso.dos --mode cbm

3) Tensor fit using the N nearest k-points (if your k-points form a cloud)
  python qe_effective_mass.py --fit tensor --tensor-npts 60 --mode cbm \
      --bands cloud.bands.dat --pwout scf.out --dos espresso.dos

"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

BOHR_TO_ANG = 0.52917721092
EV_TO_J = 1.602176634e-19
HBAR = 1.054571817e-34  # J*s
M0 = 9.1093837015e-31   # kg


@dataclass
class BandsBlock:
    nbnd: int
    nks: int
    k_raw: np.ndarray  # (nks,3)
    e_ev: np.ndarray   # (nks,nbnd)


def _first_existing(cands: List[str]) -> Optional[Path]:
    for c in cands:
        p = Path(c)
        if p.exists():
            return p
    return None


def _prompt_path(prompt: str, default: Optional[Path] = None) -> Path:
    while True:
        if default is not None:
            ans = input(f"{prompt} [{default}]: ").strip()
            p = default if ans == "" else Path(ans)
        else:
            ans = input(f"{prompt}: ").strip()
            p = Path(ans)
        if p.exists():
            return p
        print(f"[error] File not found: {p}")


# -----------------------------
# Parse QE bands.x filband file
# -----------------------------

def parse_bands_dat(path: Path) -> List[BandsBlock]:
    """Parse QE bands.x output file (filband) that plotband.x reads.

    Supports multiple &plot blocks (e.g., spin-up/spin-down files).
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    hdr_re = re.compile(r"&plot\s+nbnd\s*=\s*(\d+)\s*,\s*nks\s*=\s*(\d+)", re.IGNORECASE)

    blocks: List[BandsBlock] = []
    i = 0
    nlines = len(lines)

    def next_nonempty(idx: int) -> int:
        while idx < nlines and lines[idx].strip() == "":
            idx += 1
        return idx

    while i < nlines:
        m = hdr_re.search(lines[i])
        if not m:
            i += 1
            continue

        nbnd = int(m.group(1))
        nks = int(m.group(2))
        i += 1

        k_list: List[List[float]] = []
        e_list: List[List[float]] = []

        for _ in range(nks):
            i = next_nonempty(i)
            if i >= nlines:
                raise ValueError("Unexpected EOF while reading k-points")

            parts = lines[i].split()
            if len(parts) < 3:
                raise ValueError(f"Bad k-point line: {lines[i]}")
            k = [float(parts[0]), float(parts[1]), float(parts[2])]
            k_list.append(k)
            i += 1

            energies: List[float] = []
            while len(energies) < nbnd:
                i = next_nonempty(i)
                if i >= nlines:
                    raise ValueError("Unexpected EOF while reading energies")
                energies.extend([float(x) for x in lines[i].split()])
                i += 1
            e_list.append(energies[:nbnd])

        blocks.append(BandsBlock(nbnd=nbnd, nks=nks, k_raw=np.array(k_list), e_ev=np.array(e_list)))

    if not blocks:
        raise ValueError(
            f"Could not find any '&plot nbnd=..., nks=...' blocks in {path}. "
            "Make sure this is the bands.x 'filband' output file."
        )

    return blocks


# ----------------------------------------
# Parse lattice and reciprocal vectors (Å)
# ----------------------------------------

def parse_pwout_reciprocal(path: Path) -> Tuple[float, np.ndarray]:
    """Parse alat (Å) and reciprocal lattice vectors b1,b2,b3 in Å^-1.

    QE prints reciprocal axes b(1..3) in units of 2π/alat.
    We convert to Å^-1.
    """
    text = path.read_text(encoding="utf-8", errors="replace")

    m_alat = re.search(r"lattice\s+parameter\s*\(alat\)\s*=\s*([-+0-9.]+)\s*a\.u\.", text, re.IGNORECASE)
    if not m_alat:
        raise ValueError(f"Could not find 'lattice parameter (alat)' in {path}")
    alat_bohr = float(m_alat.group(1))
    alat_ang = alat_bohr * BOHR_TO_ANG
    scale = 2.0 * math.pi / alat_ang  # Å^-1

    b_re = re.compile(
        r"b\(\s*([123])\s*\)\s*=\s*\(\s*([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s*\)",
        re.IGNORECASE,
    )

    b: List[Tuple[int, List[float]]] = []
    for m in b_re.finditer(text):
        idx = int(m.group(1))
        vec = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
        b.append((idx, vec))

    if len(b) < 3:
        raise ValueError(
            f"Could not find reciprocal vectors b(1..3) in {path}. "
            "Try giving a pw.x SCF/BANDS output that prints reciprocal axes."
        )

    b_sorted = [vec for _, vec in sorted(b, key=lambda t: t[0])][:3]
    b_dimless = np.array(b_sorted, dtype=float)  # in units of 2π/alat
    b_ang = b_dimless * scale

    return alat_ang, b_ang


# -----------------
# EFermi extraction
# -----------------

def parse_ef_from_dos(path: Path) -> Optional[float]:
    """Extract EFermi from a QE dos.x output file (e.g., espresso.dos).

    Supports header like:
      #  E (eV)   dos(E)     Int dos(E) EFermi =    6.327 eV

    Returns the **last** match in the file.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    vals: List[float] = []
    for m in re.finditer(r"EFermi\s*=\s*([-+0-9.]+)\s*eV", text, re.IGNORECASE):
        try:
            vals.append(float(m.group(1)))
        except Exception:
            pass
    return vals[-1] if vals else None


def parse_ef_from_pwout(path: Path) -> Optional[float]:
    """Extract Fermi energy (eV) from pw.x output."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    pats = [
        r"the\s+Fermi\s+energy\s+is\s+([-+0-9.]+)\s*ev",
        r"Fermi\s+energy\s*[:=]\s*([-+0-9.]+)\s*ev",
    ]
    vals: List[float] = []
    for pat in pats:
        for m in re.finditer(pat, text, re.IGNORECASE):
            try:
                vals.append(float(m.group(1)))
            except Exception:
                pass
    return vals[-1] if vals else None


# -----------------
# Utility / prompts
# -----------------

def choose_block(blocks: List[BandsBlock]) -> int:
    if len(blocks) == 1:
        return 0

    print("\nMultiple band blocks detected in the bands file:")
    for i, b in enumerate(blocks):
        print(f"  {i+1}) block {i+1}: nks={b.nks}, nbnd={b.nbnd}")

    while True:
        ans = input(f"Choose block [1-{len(blocks)}] (default 1): ").strip()
        if ans == "":
            return 0
        try:
            idx = int(ans) - 1
            if 0 <= idx < len(blocks):
                return idx
        except Exception:
            pass
        print("Invalid selection.")


def guess_k_mode_from_band_in(band_in: Optional[Path]) -> Optional[str]:
    if band_in is None or not band_in.exists():
        return None

    txt = band_in.read_text(encoding="utf-8", errors="replace")
    for line in txt.splitlines():
        if re.match(r"^\s*K_POINTS\b", line, re.IGNORECASE):
            m = re.search(r"K_POINTS\s*\{?\s*([A-Za-z_]+)", line, re.IGNORECASE)
            if m:
                return m.group(1).lower()
    return None


def pick_k_mode(guess: Optional[str]) -> str:
    """Return one of: 'crystal', 'tpiba', 'ang'."""
    if guess:
        if "crystal" in guess:
            return "crystal"
        if "tpiba" in guess or "cart" in guess:
            return "tpiba"

    print("\nHow are the k-points in your bands.dat file expressed?")
    print("  1) crystal (fractional along b1,b2,b3)        [K_POINTS crystal_b]")
    print("  2) tpiba   (cartesian in units of 2π/alat)    [K_POINTS tpiba_b]")
    print("  3) ang     (already cartesian in Å^-1)")

    while True:
        ans = input("Choose 1/2/3 (default 1): ").strip()
        if ans == "" or ans == "1":
            return "crystal"
        if ans == "2":
            return "tpiba"
        if ans == "3":
            return "ang"
        print("Invalid selection.")


def k_to_cart(k_raw: np.ndarray, *, mode: str, b_ang: np.ndarray, alat_ang: float) -> np.ndarray:
    """Convert k points to cartesian Å^-1."""
    if mode == "crystal":
        return k_raw @ b_ang
    if mode == "tpiba":
        scale = 2.0 * math.pi / alat_ang
        return k_raw * scale
    if mode == "ang":
        return k_raw
    raise ValueError(f"Unknown k mode: {mode}")


def build_path_distance(k_cart: np.ndarray) -> np.ndarray:
    dk = np.linalg.norm(np.diff(k_cart, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(dk)])


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


# -----------------------
# 1D effective mass (fit)
# -----------------------

def fit_effective_mass_1d(x: np.ndarray, e: np.ndarray, x0: float) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Quadratic fit E(x) around x0.

    x in Å^-1, E in eV. Returns:
      curvature (eV·Å^2), m*/m0 (signed), R2, (x_fit, e_fit)

    curvature is d²E/dx².
    """
    # shift for stability
    xs = x - x0
    a, b, c = np.polyfit(xs, e, deg=2)
    e_hat = a * xs**2 + b * xs + c
    r2 = r2_score(e, e_hat)

    curvature = 2.0 * a  # eV·Å^2

    curvature_si = curvature * EV_TO_J * (1e-10 ** 2)
    m_eff = float("inf") if curvature_si == 0 else (HBAR**2) / curvature_si
    m_eff_m0 = m_eff / M0

    xs_fit = np.linspace(xs.min(), xs.max(), 200)
    e_fit = a * xs_fit**2 + b * xs_fit + c
    x_fit = xs_fit + x0

    return curvature, m_eff_m0, r2, x_fit, e_fit


# -----------------------------
# ND (2D/3D) quadratic form fit
# -----------------------------

def _design_matrix_3d(dk: np.ndarray, include_linear: bool) -> Tuple[np.ndarray, List[str]]:
    dx = dk[:, 0]
    dy = dk[:, 1]
    dz = dk[:, 2]
    if include_linear:
        A = np.column_stack(
            [
                np.ones_like(dx),
                dx,
                dy,
                dz,
                dx * dx,
                dy * dy,
                dz * dz,
                dx * dy,
                dx * dz,
                dy * dz,
            ]
        )
        names = ["c0", "cx", "cy", "cz", "cxx", "cyy", "czz", "cxy", "cxz", "cyz"]
    else:
        A = np.column_stack(
            [
                np.ones_like(dx),
                dx * dx,
                dy * dy,
                dz * dz,
                dx * dy,
                dx * dz,
                dy * dz,
            ]
        )
        names = ["c0", "cxx", "cyy", "czz", "cxy", "cxz", "cyz"]
    return A, names


def _hessian_3d(coeff: np.ndarray, include_linear: bool) -> np.ndarray:
    if include_linear:
        # [c0,cx,cy,cz,cxx,cyy,czz,cxy,cxz,cyz]
        cxx, cyy, czz = coeff[4], coeff[5], coeff[6]
        cxy, cxz, cyz = coeff[7], coeff[8], coeff[9]
    else:
        # [c0,cxx,cyy,czz,cxy,cxz,cyz]
        cxx, cyy, czz = coeff[1], coeff[2], coeff[3]
        cxy, cxz, cyz = coeff[4], coeff[5], coeff[6]

    H = np.array(
        [
            [2.0 * cxx, cxy, cxz],
            [cxy, 2.0 * cyy, cyz],
            [cxz, cyz, 2.0 * czz],
        ],
        dtype=float,
    )
    return H


def _design_matrix_2d(uv: np.ndarray, include_linear: bool) -> Tuple[np.ndarray, List[str]]:
    u = uv[:, 0]
    v = uv[:, 1]
    if include_linear:
        A = np.column_stack([np.ones_like(u), u, v, u * u, v * v, u * v])
        names = ["c0", "cu", "cv", "cuu", "cvv", "cuv"]
    else:
        A = np.column_stack([np.ones_like(u), u * u, v * v, u * v])
        names = ["c0", "cuu", "cvv", "cuv"]
    return A, names


def _hessian_2d(coeff: np.ndarray, include_linear: bool) -> np.ndarray:
    if include_linear:
        cuu, cvv, cuv = coeff[3], coeff[4], coeff[5]
    else:
        cuu, cvv, cuv = coeff[1], coeff[2], coeff[3]
    H = np.array([[2.0 * cuu, cuv], [cuv, 2.0 * cvv]], dtype=float)
    return H


def fit_quadratic_form(
    coords: np.ndarray,
    e: np.ndarray,
    *,
    dim: int,
    include_linear: bool,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Fit a quadratic form in 2D or 3D.

    coords: (N,dim) in Å^-1 (Δk)
    e: (N,) energies in eV

    Returns: (coeff, H, R2, e_hat)
      - H is Hessian in eV·Å^2 in the chosen coordinate basis
    """
    if dim == 3:
        A, _ = _design_matrix_3d(coords, include_linear)
        coeff, *_ = np.linalg.lstsq(A, e, rcond=None)
        e_hat = A @ coeff
        H = _hessian_3d(coeff, include_linear)
    elif dim == 2:
        A, _ = _design_matrix_2d(coords, include_linear)
        coeff, *_ = np.linalg.lstsq(A, e, rcond=None)
        e_hat = A @ coeff
        H = _hessian_2d(coeff, include_linear)
    else:
        raise ValueError("dim must be 2 or 3")

    r2 = r2_score(e, e_hat)
    return coeff, H, r2, e_hat


def masses_from_hessian(H_eVA2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (curvatures, masses_m0) along eigen-directions of H.

    H in eV·Å^2.
    """
    # Symmetrize (numerical safety)
    H = 0.5 * (H_eVA2 + H_eVA2.T)
    vals, vecs = np.linalg.eigh(H)

    masses = np.empty_like(vals)
    for i, lam in enumerate(vals):
        lam_si = lam * EV_TO_J * (1e-10 ** 2)
        if lam_si == 0:
            masses[i] = np.inf
        else:
            masses[i] = (HBAR**2) / lam_si / M0

    return vals, masses


# -----------------
# Target selection
# -----------------

def pick_target(
    e_ev: np.ndarray,
    *,
    ef: Optional[float],
    mode: str,
    band: Optional[int],
    kindex: Optional[int],
    nbnd: int,
    nks: int,
    window: int,
) -> Tuple[int, int, str]:
    """Return (k0, b0, label). Indices are 0-based."""
    e = e_ev

    if mode in {"cbm", "vbm"} and ef is None:
        print("\n[warn] mode cbm/vbm requires EFermi. Falling back to manual mode.")
        mode = "manual"

    if mode == "manual":
        band_idx = band
        if band_idx is None:
            while True:
                ans = input(f"Band index (1..{nbnd}): ").strip()
                try:
                    band_idx = int(ans)
                    if 1 <= band_idx <= nbnd:
                        break
                except Exception:
                    pass
                print("Invalid band index.")
        b0 = int(band_idx) - 1

        if kindex is None:
            print("Choose center k-point index for fit:")
            print("  - Enter a number 1..nks")
            print("  - Or press Enter to auto-pick the minimum of this band")
            ans = input(f"k-point index (1..{nks}) [auto=min]: ").strip()
            if ans == "":
                k0 = int(np.argmin(e[:, b0]))
            else:
                k0 = int(ans) - 1
        else:
            k0 = int(kindex) - 1

        label = f"band {b0+1} at k#{k0+1}"
        return k0, b0, label

    if mode == "cbm":
        above = np.where(e > ef, e, np.inf)
        flat = int(np.argmin(above))
        k0, b0 = np.unravel_index(flat, above.shape)
        label = f"CBM: band {b0+1} at k#{k0+1}"
        return int(k0), int(b0), label

    if mode == "vbm":
        below = np.where(e < ef, e, -np.inf)
        flat = int(np.argmax(below))
        k0, b0 = np.unravel_index(flat, below.shape)
        label = f"VBM: band {b0+1} at k#{k0+1}"
        return int(k0), int(b0), label

    raise ValueError(f"Unknown mode: {mode}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Effective mass from QE bands.x output")
    ap.add_argument("--bands", help="bands.x filband output (e.g., espresso.bands.dat)")
    ap.add_argument("--pwout", help="pw.x output to read reciprocal lattice (e.g., espresso.log.scf)")
    ap.add_argument("--band-in", help="pw.x band input file (to guess K_POINTS type), e.g. espresso.band.in")
    ap.add_argument("--dos", help="dos.x output file (to read EFermi), e.g. espresso.dos")

    ap.add_argument("--fit", choices=["1d", "tensor"], default="1d", help="Fit mode: 1d (band path) or tensor (k-cloud)")

    ap.add_argument("--mode", choices=["manual", "cbm", "vbm"], default="manual", help="Target selection mode")
    ap.add_argument("--band", type=int, help="Band index (1-based) for manual mode")
    ap.add_argument("--kindex", type=int, help="k-point index (1-based) for manual mode (center)")

    # 1D fit control
    ap.add_argument("--window", type=int, default=5, help="# points on each side of center (1D path fit). Default 5")

    # Tensor fit control
    ap.add_argument("--tensor-radius", type=float, default=None, help="Radius (Å^-1) around center for tensor fit")
    ap.add_argument("--tensor-npts", type=int, default=60, help="If radius not given, use N nearest k-points (default 60)")
    ap.add_argument(
        "--no-linear",
        action="store_true",
        help="Disable linear terms in tensor quadratic fit (assume exact extremum at center)",
    )

    # Plotting
    ap.add_argument("--plot", action="store_true", help="Show plot interactively")
    ap.add_argument("--savefig", help="Save plot to this file (png/pdf). If omitted, uses a default name")
    ap.add_argument("--no-plot", action="store_true", help="Do not plot")

    args = ap.parse_args(argv)

    # ---- Locate bands file ----
    bands_path = Path(args.bands) if args.bands else _first_existing(
        ["espresso.bands.dat", "bands.dat"] + [p.name for p in Path(".").glob("*.bands.dat")]
    )
    if bands_path is None or not bands_path.exists():
        bands_path = _prompt_path("Path to bands.x output file (filband), e.g. espresso.bands.dat")

    blocks = parse_bands_dat(bands_path)
    iblk = choose_block(blocks)
    blk = blocks[iblk]

    print(f"\nLoaded bands file: {bands_path}")
    print(f"Using block {iblk+1}: nks={blk.nks}, nbnd={blk.nbnd}")

    # ---- Locate pw.x output for reciprocal lattice ----
    pwout_path = Path(args.pwout) if args.pwout else _first_existing(
        [
            "espresso.log.scf",
            "espresso.scf.out",
            "scf.out",
            "espresso.log.bands",
            "espresso.band.out",
        ]
    )
    if pwout_path is None or not pwout_path.exists():
        print("\n[warn] Could not auto-find a pw.x output to read reciprocal lattice vectors.")
        pwout_path = _prompt_path("Path to pw.x output with lattice info (SCF or BANDS output)")

    alat_ang, b_ang = parse_pwout_reciprocal(pwout_path)

    # ---- Determine k coordinate mode ----
    band_in_path = Path(args.band_in) if args.band_in else _first_existing(["espresso.band.in", "band.in"])
    k_guess = guess_k_mode_from_band_in(band_in_path)
    k_mode = pick_k_mode(k_guess)

    k_cart = k_to_cart(blk.k_raw, mode=k_mode, b_ang=b_ang, alat_ang=alat_ang)
    s_path = build_path_distance(k_cart)

    # ---- EFermi (optional) ----
    ef: Optional[float] = None
    if args.dos:
        ef = parse_ef_from_dos(Path(args.dos))
    else:
        dos_path = _first_existing(["espresso.dos", "dos.dat"])
        if dos_path is not None:
            ef = parse_ef_from_dos(dos_path)

    if ef is None:
        ef = parse_ef_from_pwout(pwout_path)

    if ef is not None:
        print(f"EFermi (detected) = {ef:.6f} eV")
    else:
        print("EFermi not detected (OK for manual selection).")

    # ---- Choose target band + k index ----
    k0, b0, target_label = pick_target(
        blk.e_ev,
        ef=ef,
        mode=args.mode,
        band=args.band,
        kindex=args.kindex,
        nbnd=blk.nbnd,
        nks=blk.nks,
        window=args.window,
    )

    band_trace = blk.e_ev[:, b0]

    # If cbm/vbm: refine center within local window (1D sense)
    if args.mode in {"cbm", "vbm"}:
        hw = int(args.window)
        lo = max(0, k0 - hw)
        hi = min(blk.nks, k0 + hw + 1)
        seg = band_trace[lo:hi]
        if args.mode == "cbm":
            k0 = lo + int(np.argmin(seg))
        else:
            k0 = lo + int(np.argmax(seg))
        target_label += f" (refined center k#{k0+1})"

    # --------------------
    # Fit mode: 1D (path)
    # --------------------
    if args.fit == "1d":
        half_window = int(args.window)
        lo = max(0, k0 - half_window)
        hi = min(blk.nks, k0 + half_window + 1)
        if hi - lo < 3:
            print("[error] Need at least 3 k-points for a quadratic fit. Increase --window.")
            return 2

        x = s_path[lo:hi]
        e = band_trace[lo:hi]
        x0 = float(s_path[k0])

        curvature, m_eff_m0, r2, x_fit, e_fit = fit_effective_mass_1d(x, e, x0=x0)

        print("\n" + "=" * 72)
        print("Effective mass fit (1D along band path)")
        print("=" * 72)
        print(f"Target              : {target_label}")
        print(f"Center k-point       : #{k0+1}")
        print(f"Fit window           : {lo+1}..{hi} (total {hi-lo} points)")
        print(f"s(k0)                : {s_path[k0]:.6f} Å^-1")
        print(f"E(k0)                : {band_trace[k0]:.6f} eV")
        print(f"d²E/dk²              : {curvature:.6e} eV·Å²")
        print(f"m* (signed)          : {m_eff_m0:.6f} m0")
        if curvature < 0:
            print(f"hole mass |m*|       : {abs(m_eff_m0):.6f} m0")
        print(f"Fit R²               : {r2:.6f}")

        if args.no_plot:
            return 0

        try:
            import matplotlib.pyplot as plt
        except Exception:
            if args.plot or args.savefig:
                print("[warn] matplotlib not available; cannot plot.")
            return 0

        fig, ax = plt.subplots()
        ax.plot(s_path, band_trace, label=f"band {b0+1}")
        ax.scatter(x, e, label="fit window")
        ax.plot(x_fit, e_fit, label="quadratic fit")
        ax.set_xlabel(r"k-path distance $|k|$ (Å$^{-1}$)")
        ax.set_ylabel("Energy (eV)")
        ax.set_title(f"Effective mass (1D): {target_label}\n m*={m_eff_m0:.3f} m0, R²={r2:.3f}")
        ax.legend()
        fig.tight_layout()

        out = args.savefig or f"mstar_1d_band{b0+1}_k{k0+1}.png"
        fig.savefig(out, dpi=300)
        print(f"\nSaved figure: {out}")
        if args.plot:
            plt.show()
        else:
            plt.close(fig)

        return 0

    # ---------------------
    # Fit mode: tensor/ND
    # ---------------------

    include_linear = not args.no_linear

    # Choose point cloud around k0
    k0_cart = k_cart[k0]
    d = np.linalg.norm(k_cart - k0_cart, axis=1)

    if args.tensor_radius is not None:
        sel = np.where(d <= float(args.tensor_radius))[0]
        if len(sel) < 10:
            # fallback to nearest points
            n = max(int(args.tensor_npts), 10)
            sel = np.argsort(d)[:n]
    else:
        n = max(int(args.tensor_npts), 10)
        sel = np.argsort(d)[:n]

    sel = np.unique(sel)
    # Always include center
    if k0 not in sel:
        sel = np.sort(np.append(sel, k0))

    dk = k_cart[sel] - k0_cart
    e_sel = band_trace[sel]

    # Remove exact duplicates (can happen if k lists repeat endpoints)
    # Use rounding to avoid floating artifacts.
    key = np.round(dk, decimals=12)
    _, uniq_idx = np.unique(key, axis=0, return_index=True)
    uniq_idx = np.sort(uniq_idx)
    dk = dk[uniq_idx]
    e_sel = e_sel[uniq_idx]
    sel = sel[uniq_idx]

    # Rank of point set (exclude the origin row for rank test)
    nonzero = np.linalg.norm(dk, axis=1) > 1e-12
    dk_nz = dk[nonzero]
    if dk_nz.shape[0] < 3:
        print("[error] Not enough distinct k-points around the center for tensor fit.")
        return 2

    rank = int(np.linalg.matrix_rank(dk_nz, tol=1e-10))

    print("\n" + "=" * 72)
    print("Effective mass (tensor / k-cloud fit)")
    print("=" * 72)
    print(f"Target              : {target_label}")
    print(f"Center k-point       : #{k0+1}")
    print(f"Selected points       : {len(sel)}")
    print(f"Point-set rank        : {rank} (1=line, 2=plane, 3=3D)")

    # If rank=1: do 1D directional fit along the dominant direction
    if rank == 1:
        # dominant direction from SVD
        U, S, Vt = np.linalg.svd(dk_nz, full_matrices=False)
        u_dir = Vt[0]
        # coordinate along direction
        x = dk @ u_dir
        curvature, m_eff_m0, r2, x_fit, e_fit = fit_effective_mass_1d(x, e_sel, x0=0.0)

        print("\n[warn] k-points span only a line (rank=1). Full tensor not possible.")
        print("Computed 1D effective mass along the dominant direction of the k-cloud.")
        print(f"Direction (cart Å^-1) : [{u_dir[0]: .6f}, {u_dir[1]: .6f}, {u_dir[2]: .6f}]")
        print(f"d²E/dk²               : {curvature:.6e} eV·Å²")
        print(f"m* (signed)           : {m_eff_m0:.6f} m0")
        if curvature < 0:
            print(f"hole mass |m*|        : {abs(m_eff_m0):.6f} m0")
        print(f"Fit R²                : {r2:.6f}")

        if args.no_plot:
            return 0

        try:
            import matplotlib.pyplot as plt
        except Exception:
            return 0

        fig, ax = plt.subplots()
        ax.scatter(x, e_sel, label="data")
        ax.plot(x_fit, e_fit, label="fit")
        ax.set_xlabel(r"$\Delta k$ along dominant direction (Å$^{-1}$)")
        ax.set_ylabel("Energy (eV)")
        ax.set_title(f"Effective mass (rank-1): m*={m_eff_m0:.3f} m0, R²={r2:.3f}")
        ax.legend()
        fig.tight_layout()
        out = args.savefig or f"mstar_rank1_band{b0+1}_k{k0+1}.png"
        fig.savefig(out, dpi=300)
        print(f"Saved figure: {out}")
        if args.plot:
            plt.show()
        else:
            plt.close(fig)
        return 0

    # Rank=2: plane fit
    if rank == 2:
        # plane basis from SVD
        U, S, Vt = np.linalg.svd(dk_nz, full_matrices=False)
        Q = Vt[:2].T  # 3x2
        uv = dk @ Q   # Nx2

        coeff, H2, r2, e_hat = fit_quadratic_form(uv, e_sel, dim=2, include_linear=include_linear)
        curv, masses = masses_from_hessian(H2)

        print("\n[info] Plane basis vectors (cartesian Å^-1):")
        print(f"  u = [{Q[0,0]: .6f}, {Q[1,0]: .6f}, {Q[2,0]: .6f}]")
        print(f"  v = [{Q[0,1]: .6f}, {Q[1,1]: .6f}, {Q[2,1]: .6f}]")
        print("\nHessian in (u,v) basis (eV·Å²):")
        print(H2)

        # principal masses in plane
        vals, vecs = np.linalg.eigh(0.5 * (H2 + H2.T))
        masses2 = np.array([(HBAR**2) / (v * EV_TO_J * (1e-10**2)) / M0 if v != 0 else np.inf for v in vals])

        print("\nPrincipal curvatures (plane):", " ".join(f"{v:.3e}" for v in vals))
        print("Principal masses (signed, plane) [m0]:", " ".join(f"{m:.4f}" for m in masses2))
        if np.any(vals < 0):
            print("Hole masses (abs, plane) [m0]      :", " ".join(f"{abs(m):.4f}" for m in masses2))
        print(f"Fit R²                             : {r2:.6f}")

        if args.no_plot:
            return 0

        try:
            import matplotlib.pyplot as plt
        except Exception:
            return 0

        # parity plot
        fig, ax = plt.subplots()
        ax.scatter(e_sel, e_hat)
        lo_e = float(min(e_sel.min(), e_hat.min()))
        hi_e = float(max(e_sel.max(), e_hat.max()))
        ax.plot([lo_e, hi_e], [lo_e, hi_e])
        ax.set_xlabel("E (data) [eV]")
        ax.set_ylabel("E (fit) [eV]")
        ax.set_title(f"Quadratic fit (rank-2 plane): R²={r2:.3f}")
        fig.tight_layout()
        out = args.savefig or f"mstar_rank2_band{b0+1}_k{k0+1}.png"
        fig.savefig(out, dpi=300)
        print(f"Saved figure: {out}")
        if args.plot:
            plt.show()
        else:
            plt.close(fig)
        return 0

    # Rank>=3: full 3D tensor
    coeff, H3, r2, e_hat = fit_quadratic_form(dk, e_sel, dim=3, include_linear=include_linear)

    H3 = 0.5 * (H3 + H3.T)
    curvatures, m_principal = masses_from_hessian(H3)

    # mass tensor (3x3)
    H_si = H3 * EV_TO_J * (1e-10 ** 2)
    try:
        M_tensor = (HBAR**2) * np.linalg.inv(H_si) / M0
        inv_note = "inv"
    except np.linalg.LinAlgError:
        M_tensor = (HBAR**2) * np.linalg.pinv(H_si) / M0
        inv_note = "pinv"

    print("\nHessian H (eV·Å²) in cartesian coordinates:")
    print(H3)

    print(f"\nMass tensor m* (m0) using {inv_note}(H):")
    print(M_tensor)

    # Principal axes of H
    vals, vecs = np.linalg.eigh(H3)
    masses = np.array([(HBAR**2) / (v * EV_TO_J * (1e-10**2)) / M0 if v != 0 else np.inf for v in vals])

    print("\nPrincipal curvatures (eV·Å²):")
    for i, v in enumerate(vals):
        vv = vecs[:, i]
        print(f"  {i+1}: {v: .6e}   dir=[{vv[0]: .6f}, {vv[1]: .6f}, {vv[2]: .6f}]")

    print("\nPrincipal masses (signed) [m0]:")
    for i, m in enumerate(masses):
        vv = vecs[:, i]
        print(f"  {i+1}: {m: .6f}   dir=[{vv[0]: .6f}, {vv[1]: .6f}, {vv[2]: .6f}]")

    if np.any(vals < 0):
        print("\nHole masses (abs) [m0]:")
        for i, m in enumerate(masses):
            vv = vecs[:, i]
            print(f"  {i+1}: {abs(m): .6f}   dir=[{vv[0]: .6f}, {vv[1]: .6f}, {vv[2]: .6f}]")

    print(f"\nFit R²: {r2:.6f}")

    if args.no_plot:
        return 0

    try:
        import matplotlib.pyplot as plt
    except Exception:
        return 0

    # Parity plot: E(data) vs E(fit)
    fig, ax = plt.subplots()
    ax.scatter(e_sel, e_hat)
    lo_e = float(min(e_sel.min(), e_hat.min()))
    hi_e = float(max(e_sel.max(), e_hat.max()))
    ax.plot([lo_e, hi_e], [lo_e, hi_e])
    ax.set_xlabel("E (data) [eV]")
    ax.set_ylabel("E (fit) [eV]")
    ax.set_title(f"Quadratic tensor fit (rank-3): R²={r2:.3f}")
    fig.tight_layout()

    out = args.savefig or f"mstar_tensor_band{b0+1}_k{k0+1}.png"
    fig.savefig(out, dpi=300)
    print(f"Saved figure: {out}")
    if args.plot:
        plt.show()
    else:
        plt.close(fig)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

