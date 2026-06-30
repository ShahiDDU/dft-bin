#!/usr/bin/env python3
"""
interp_klist_band.py — densify a sparse WIEN2k klist_band by inserting N
linearly-spaced interior k-points per HIGH-SYMMETRY segment.

Identifies high-sym points by their non-empty label; between two consecutive
labelled points, replaces all original interior with N-1 evenly-spaced ones.
Keeps the labelled coordinates EXACTLY (label + fractional position).
Preserves WIEN2k strict-I5 column format and the energy-window tail on line 1.

Usage:  python3 interp_klist_band.py INPUT OUTPUT [n_per_segment=10]
"""
import sys, re
from math import gcd
from functools import reduce

def lcm(a, b): return a*b // gcd(a, b) if a and b else max(a, b)
def lcm_list(xs): return reduce(lcm, xs, 1)

def parse_line(ln):
    """WIEN2k klist_band: cols 1-10 label, 11-15 ix, 16-20 iy, 21-25 iz,
    26-30 idiv, 31-35 weight (F5.1), 36+ tail (energy window + comment)."""
    label = ln[:10].strip()
    ix = int(ln[10:15]); iy = int(ln[15:20]); iz = int(ln[20:25])
    idiv = int(ln[25:30])
    weight = ln[30:35].strip() or "2.0"
    tail = ln[35:].rstrip()
    return {"label": label, "ix": ix, "iy": iy, "iz": iz,
            "idiv": idiv, "weight": weight, "tail": tail}

def parse_klist(path):
    with open(path) as f: lines = f.read().splitlines()
    pts = []; footer = []
    for i, ln in enumerate(lines):
        if ln.strip() == "END":
            footer = lines[i:]
            break
        if not ln.strip(): continue
        pts.append(parse_line(ln))
    return pts, footer

def fmt_line(p, include_tail=False):
    """Strict I5: label10 + 4×I5 + F5.1 weight + tail."""
    head = f"{p['label']:<10}{p['ix']:5d}{p['iy']:5d}{p['iz']:5d}{p['idiv']:5d}"
    w = f"{float(p['weight']):5.1f}"
    tail = p['tail'] if include_tail else ""
    return head + w + tail

def interpolate_segments(pts, n):
    """Identify labelled (high-sym) points; between each consecutive labelled
    pair, output the first labelled point + (n-1) evenly-spaced interior pts.
    Last labelled point is added at the very end."""
    # Indices of labelled (high-sym) points
    hs_idx = [i for i, p in enumerate(pts) if p["label"]]
    if len(hs_idx) < 2:
        raise RuntimeError("Need ≥2 high-symmetry (labelled) points")
    # Build common denom: lcm of all labelled idiv × n  (so interior frac is integer)
    base_denom = lcm_list([pts[i]["idiv"] for i in hs_idx])
    denom = base_denom * n
    out = []
    for k in range(len(hs_idx)):
        a = pts[hs_idx[k]]
        sa = denom // a["idiv"]
        a_scaled = {"label": a["label"], "ix": a["ix"]*sa, "iy": a["iy"]*sa,
                    "iz": a["iz"]*sa, "idiv": denom, "weight": "2.0", "tail": ""}
        out.append(a_scaled)
        if k == len(hs_idx) - 1: break
        b = pts[hs_idx[k+1]]
        sb = denom // b["idiv"]
        for m in range(1, n):
            ix = a["ix"]*sa + (b["ix"]*sb - a["ix"]*sa) * m // n
            iy = a["iy"]*sa + (b["iy"]*sb - a["iy"]*sa) * m // n
            iz = a["iz"]*sa + (b["iz"]*sb - a["iz"]*sa) * m // n
            out.append({"label": "", "ix": ix, "iy": iy, "iz": iz,
                        "idiv": denom, "weight": "2.0", "tail": ""})
    return out

def write_klist(out_path, pts, header_tail, footer):
    lines = []
    for i, p in enumerate(pts):
        if i == 0:
            p2 = dict(p); p2["tail"] = header_tail
            lines.append(fmt_line(p2, include_tail=True))
        else:
            lines.append(fmt_line(p))
    lines += footer
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    inp = sys.argv[1]; outp = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    pts, footer = parse_klist(inp)
    print(f"Read {len(pts)} pts from {inp}")
    hs = [p['label'] for p in pts if p['label']]
    print(f"  Path: {' → '.join(hs)}  ({len(hs)} high-sym; {len(hs)-1} segments)")
    header_tail = pts[0]["tail"]
    print(f"  Energy window / tail (first line): {header_tail!r}")
    out = interpolate_segments(pts, n)
    write_klist(outp, out, header_tail, footer)
    print(f"Wrote {len(out)} k-points → {outp}")
    print(f"  Common denominator: {out[0]['idiv']}")
    print(f"  Per segment: {n} intervals → {n-1} interior + 2 endpoints (shared)")

if __name__ == "__main__":
    main()
