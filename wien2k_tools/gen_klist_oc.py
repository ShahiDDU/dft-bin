#!/usr/bin/env python3
"""
gen_klist_oc.py — generate WIEN2k klist_band for orthorhombic C-centered (oC,
SG 63 Cmcm and similar) on the standardized path
   Γ – X – S – R – A – Z – Γ – Y – X₁ – A₁ – T – Y
parameterized by ζ = (1 + a²/b²)/2.

Usage:
    python3 gen_klist_oc.py STRUCT_PATH OUT_KLIST [n_per_seg=10] [denom=200]

Reads cell from struct line 4 (a,b,c in Bohr), computes ζ from a/b ratio, then
emits a dense klist with n_per_seg intervals between high-sym points. The
high-sym points use exact ζ snapped to the chosen denom for reproducibility.
"""
import sys, os
from fractions import Fraction

def parse_lattice(struct_path):
    with open(struct_path) as f:
        for i, ln in enumerate(f, 1):
            if i == 4:
                v = ln.split()
                return float(v[0]), float(v[1]), float(v[2])
    raise RuntimeError(f"Could not parse lattice from {struct_path}")

def best_fraction(x, max_denom):
    f = Fraction(x).limit_denominator(max_denom)
    return f.numerator, f.denominator

def fmt_line(label, ix, iy, iz, idiv, weight, tail=""):
    head = f"{label:<10}{ix:5d}{iy:5d}{iz:5d}{idiv:5d}"
    return head + f"{weight:5.1f}{tail}"

def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    struct = sys.argv[1]; outp = sys.argv[2]
    n      = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    max_d  = int(sys.argv[4]) if len(sys.argv) > 4 else 200

    a, b, c = parse_lattice(struct)
    print(f"Read lattice from {struct}: a={a:.4f}, b={b:.4f}, c={c:.4f} Bohr")
    zeta = (1.0 + (a/b)**2) / 2.0
    print(f"  ζ = (1 + (a/b)²) / 2 = {zeta:.6f}")
    num_z, den = best_fraction(zeta, max_d)
    print(f"  Approx ζ ≈ {num_z}/{den} = {num_z/den:.6f}  (Δ = {(num_z/den - zeta)*1000:.2f} × 10⁻³)")
    # Also need (1-ζ) = den-num_z over den
    num_1mz = den - num_z
    print(f"  1-ζ = {num_1mz}/{den} = {num_1mz/den:.6f}")

    # Build the 12 high-sym points in terms of (i, j, k, denom)
    # All use common denom = den
    high_sym = [
        ("GAMMA", 0,         0,        0       ),
        ("X",     num_z,     0,        0       ),
        ("S",     num_1mz,   num_z,    0       ),
        ("R",     num_1mz,   num_z,    num_1mz ),
        ("A",     num_z,     0,        num_1mz ),
        ("Z",     0,         0,        num_1mz ),
        ("GAMMA", 0,         0,        0       ),
        ("Y",     0,         den,      0       ),
        ("X_1",   num_1mz,   den,      0       ),
        ("A_1",   num_1mz,   den,      num_1mz ),
        ("T",     0,         den,      num_1mz ),
        ("Y",     0,         den,      0       ),
    ]

    # Common denom for densified klist = den * n
    big_d = den * n
    sf = big_d // den  # scale factor to express coords in big_d

    energy_tail = f"-8.00 8.00    auto-generated oC k-path  ζ={zeta:.4f}"

    out_lines = []
    for k, (label, ix, iy, iz) in enumerate(high_sym):
        if k == 0:
            out_lines.append(fmt_line(label, ix*sf, iy*sf, iz*sf, big_d, 2.0, energy_tail))
        else:
            out_lines.append(fmt_line(label, ix*sf, iy*sf, iz*sf, big_d, 2.0))
        if k == len(high_sym) - 1: break
        # Insert n-1 interior points between this hs-pt and the next
        a_pt = (ix*sf, iy*sf, iz*sf)
        nx, ny, nz_ = high_sym[k+1][1]*sf, high_sym[k+1][2]*sf, high_sym[k+1][3]*sf
        for m in range(1, n):
            jx = a_pt[0] + (nx - a_pt[0]) * m // n
            jy = a_pt[1] + (ny - a_pt[1]) * m // n
            jz = a_pt[2] + (nz_ - a_pt[2]) * m // n
            out_lines.append(fmt_line("", jx, jy, jz, big_d, 2.0))

    out_lines.append("END")
    with open(outp, "w") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"Wrote {len(out_lines)-1} k-points → {outp}")
    print(f"  Common denominator: {big_d}")
    print(f"  Path: {' → '.join(p[0] for p in high_sym)}")

if __name__ == "__main__":
    main()
