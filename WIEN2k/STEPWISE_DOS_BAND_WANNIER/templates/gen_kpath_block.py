#!/usr/bin/env python3
"""
gen_kpath_block.py — convert a WIEN2k klist_band into a Wannier90
`begin kpoint_path / end kpoint_path` block (printed to stdout).

WIEN2k klist_band line format (legacy I5 / strict columns):
    LABEL  kx_int  ky_int  kz_int  div  weight  [trailing fields]
    (a continuation row has no label in the first column)
Each labeled row defines a high-symmetry point at fractional coords
(kx_int/div, ky_int/div, kz_int/div).  Sequential labeled rows connect
to form path segments.

Wannier90 kpoint_path block format:
    begin kpoint_path
    LABEL_A  kxA kyA kzA   LABEL_B  kxB kyB kzB
    LABEL_B  kxB kyB kzB   LABEL_C  kxC kyC kzC
    ...
    end kpoint_path

Usage:  python3 gen_kpath_block.py KLIST_BAND_FILE  [STRUCT_FILE]
        (STRUCT_FILE optional; not used in current implementation but
         accepted for forward-compatibility with non-orthogonal lattices.)
"""
import sys, os, re

if len(sys.argv) < 2:
    sys.exit("Usage: gen_kpath_block.py KLIST_BAND_FILE [STRUCT_FILE]")

KLIST = sys.argv[1]
if not os.path.isfile(KLIST):
    sys.exit(f"ERROR: {KLIST} not found")


def parse_klist_band(fname):
    """Yield (label, kx_frac, ky_frac, kz_frac) for each labeled k-point."""
    with open(fname) as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw.strip() or raw.strip() == "END":
                continue
            # Label is in column 1-9 (strict format); empty = continuation row
            label = raw[0:10].strip()
            if not label:
                continue
            # Strict I5 columns 11-15, 16-20, 21-25, 26-30 → kx, ky, kz, div
            try:
                kx  = int(raw[10:15])
                ky  = int(raw[15:20])
                kz  = int(raw[20:25])
                div = int(raw[25:30])
            except ValueError:
                # Fallback: split-whitespace if strict cols failed
                parts = raw.split()
                if len(parts) < 5:
                    continue
                kx, ky, kz, div = (int(parts[1]), int(parts[2]),
                                   int(parts[3]), int(parts[4]))
            if div == 0:
                continue
            yield (label, kx / div, ky / div, kz / div)


def w90_label(label):
    """Map WIEN2k label conventions to Wannier90 single-letter labels."""
    label = label.upper()
    if label == "GAMMA":
        return "G"
    return label  # X, Y, Z, S, T, U, R, A, ...


points = list(parse_klist_band(KLIST))
if len(points) < 2:
    sys.exit(f"ERROR: parsed only {len(points)} labeled point(s) from {KLIST}")

print()
print("begin kpoint_path")
for i in range(len(points) - 1):
    l1, x1, y1, z1 = points[i]
    l2, x2, y2, z2 = points[i + 1]
    print(f"{w90_label(l1):<5s} {x1:8.5f} {y1:8.5f} {z1:8.5f}    "
          f"{w90_label(l2):<5s} {x2:8.5f} {y2:8.5f} {z2:8.5f}")
print("end kpoint_path")
print()
