#!/usr/bin/env python3
"""
awk.py (extended)

This script originally generated:
  - projwfc_to_bands.awk
  - <prefix>.gnuplot
from a projwfc.x kresolveddos stdout file (kpdos output).

UPDATE (requested):
- Added *starting steps* like the Quantum ESPRESSO example run_silicene:
    1) pw.x SCF
    2) pw.x BANDS (k-path)
    3) projwfc.x kresolveddos (KP-DOS)  -> stdout log
    4) AWK extraction -> <prefix>.projbands
    5) gnuplot -> <prefix>.projbands.png
- Each step is interactive: [Enter]=run  [s]=skip  [q]=quit
- Keeps *the same outdir* from the SCF input for any generated inputs (e.g. kpdos.in).
- Fermi energy is preferentially detected from <prefix>.dos if present (as requested).

Typical usage (folder contains espresso.scf.in and espresso.band.in):
    python awk.py --workflow --path .

You can still use the old "generate-only" mode:
    python awk.py --path .   # then run gawk/gnuplot yourself

Important note:
- To avoid conflicts with your system awk, this script will use `gawk` if available,
  otherwise `/usr/bin/awk` when it needs to run the AWK extraction step.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

L2ORB = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g", 5: "h", 6: "i"}

# ------------------------ basic file parsing helpers ------------------------

_RE_STR = r"""['"]([^'"]+)['"]"""
_RE_NUM = r"""([-+]?\d+(?:\.\d+)?(?:[eEdD][-+]?\d+)?)"""


def _read_text(p: Path) -> str:
    return p.read_text(errors="ignore")


def _find_var(text: str, var: str) -> Optional[str]:
    """Find QE input var like prefix='x', outdir='./tmp' (case-insensitive)."""
    m = re.search(rf"\b{re.escape(var)}\s*=\s*{_RE_STR}", text, flags=re.IGNORECASE)
    return m.group(1).strip() if m else None


def _find_inputs(folder: Path) -> Tuple[Path, Path]:
    """
    Find SCF and BAND inputs.

    Preference:
      espresso.scf.in, espresso.band.in
    Fallback:
      SCF:  *.scf.in / *scf*.in
      BAND: *.band.in / *.bands.in / *band*.in  (but excludes plotband/fatband/kpdos)
    """
    def _filter_band(c: Path) -> bool:
        n = c.name.lower()
        bad = ["plotband", "fatband", "kpdos", "pdos", "dos", "nscf"]
        return (c.is_file() and n.endswith(".in") and (not any(b in n for b in bad)))

    def pick(preferred: str, globs: List[str], filt=None) -> Path:
        cand: List[Path] = []
        p = folder / preferred
        if p.exists():
            cand.append(p)
        for g in globs:
            cand.extend(sorted(folder.glob(g)))
        cand = [c for c in cand if c.is_file()]
        if filt is not None:
            cand = [c for c in cand if filt(c)]

        # unique (preserve order)
        seen = set()
        uniq = []
        for c in cand:
            r = str(c.resolve())
            if r not in seen:
                uniq.append(c)
                seen.add(r)
        if not uniq:
            raise FileNotFoundError(
                f"Missing required input file (looked for {preferred} and patterns {globs}) in {folder}"
            )
        if len(uniq) == 1:
            return uniq[0]

        print(f"Multiple candidates found for {preferred}:")
        for i, c in enumerate(uniq, 1):
            print(f"  {i}) {c.name}")
        ans = input("Choose number (Enter=1): ").strip()
        if ans.isdigit() and 1 <= int(ans) <= len(uniq):
            return uniq[int(ans) - 1]
        return uniq[0]

    scf = pick("espresso.scf.in", ["*.scf.in", "*scf*.in"])
    band = pick("espresso.band.in", ["*.band.in", "*.bands.in", "*band*.in"], filt=_filter_band)
    return scf, band


def _base_from_scf(scf: Path) -> str:
    if scf.name.endswith(".scf.in"):
        return scf.name[:-len(".scf.in")]
    return scf.stem


def _which(exe: str) -> Optional[str]:
    return shutil.which(exe)


# ------------------------ interactive step runner --------------------------

def _ask_action() -> str:
    """Return 'run'|'skip'|'quit'."""
    ans = input("Action: [Enter]=run  [s]=skip  [q]=quit > ").strip().lower()
    if ans == "q":
        return "quit"
    if ans == "s":
        return "skip"
    return "run"


def _print_step(step_no: int, total: int, title: str, workdir: Path, exe: str,
                infile: Optional[Path] = None, logfile: Optional[Path] = None) -> None:
    bar = "=" * 79
    print(bar)
    print(f"Step {step_no}/{total}: {title}")
    print(f"  Working dir : {workdir}")
    print(f"  Executable  : {exe}")
    if infile is not None:
        print(f"  Input file  : {infile.name}")
    if logfile is not None:
        print(f"  Log file    : {logfile.name}")
    print(bar)


def _run_and_tee(cmd: List[str], cwd: Path, log_path: Path, stdin_path: Optional[Path] = None) -> int:
    """Run cmd, tee stdout+stderr to console and log_path."""
    with open(log_path, "w", encoding="utf-8", errors="ignore") as logf:
        stdin_f = open(stdin_path, "r", encoding="utf-8", errors="ignore") if stdin_path else None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdin=stdin_f,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                logf.write(line)
            proc.wait()
            return int(proc.returncode)
        finally:
            if stdin_f is not None:
                stdin_f.close()


# ------------------------ projwfc parsing + AWK generation ------------------

@dataclass(frozen=True)
class ProjState:
    state: int
    atom: int
    elem: str
    wfc: int
    l: int
    m: Optional[int]
    raw: str


def _looks_like_projwfc_kpdos(text: str) -> bool:
    return ("state #" in text) and ("==== e" in text) and ("[#".replace(" ", "") in text.replace(" ", ""))


def parse_projwfc_states(projwfc_path: Path) -> List[ProjState]:
    """
    Parse lines like:
      state #   1: atom   1 (Si ), wfc  1 (l=0 m= 1)
    """
    txt = _read_text(projwfc_path).splitlines()

    re1 = re.compile(
        r"state\s*#\s*(\d+):\s*atom\s*(\d+)\s*\(([^)]+)\)\s*,\s*wfc\s*(\d+)\s*\(l\s*=\s*(\d+)(?:\s*m\s*=\s*([-\d]+))?",
        re.I,
    )
    re2 = re.compile(
        r"state\s*#\s*(\d+):\s*atom\s*(\d+)\s*\(([^)]+)\)\s*,\s*wfc\s*(\d+)\s*\(.*l\s*=\s*(\d+)",
        re.I,
    )

    out: List[ProjState] = []
    for line in txt:
        if "state #" not in line:
            continue
        m = re1.search(line)
        if m:
            st = int(m.group(1))
            at = int(m.group(2))
            el = re.sub(r"\s+", "", m.group(3))
            wfc = int(m.group(4))
            l = int(m.group(5))
            mm = m.group(6)
            mm_i = int(mm) if mm is not None else None
            out.append(ProjState(st, at, el, wfc, l, mm_i, line.strip()))
            continue
        m2 = re2.search(line)
        if m2:
            st = int(m2.group(1))
            at = int(m2.group(2))
            el = re.sub(r"\s+", "", m2.group(3))
            wfc = int(m2.group(4))
            l = int(m2.group(5))
            out.append(ProjState(st, at, el, wfc, l, None, line.strip()))
    return out


def summarize_states(states: List[ProjState]) -> str:
    if not states:
        return "No 'state #' lines detected."
    elems: List[str] = []
    for s in states:
        if s.elem not in elems:
            elems.append(s.elem)
    orbs = []
    for o in ["s", "p", "d", "f", "g", "h", "i"]:
        if any(L2ORB.get(s.l, "") == o for s in states):
            orbs.append(o)
    return f"Detected {len(states)} atomic wavefunctions. Elements: {', '.join(elems)}. Orbitals present: {', '.join(orbs)}."


def parse_fermi_from_text(text: str) -> Optional[float]:
    """
    Parse EF from various QE outputs (pw.x, dos.x, etc).
    """
    pats = [
        r"the\s+Fermi\s+energy\s+is\s+" + _RE_NUM + r"\s*e?v",
        r"Fermi\s+energy\s*[:=]\s*" + _RE_NUM + r"\s*e?v",
        r"\bEfermi\s*=\s*" + _RE_NUM,
        r"\bEF\s*=\s*" + _RE_NUM + r"\s*e?v",
        r"highest\s+occupied\s+level\s*\(ev\)\s*[:=]\s*" + _RE_NUM,
    ]
    for pat in pats:
        m = re.search(pat, text, flags=re.I)
        if m:
            try:
                return float(m.group(1).replace("D", "E").replace("d", "e"))
            except Exception:
                continue
    return None


def guess_fermi_energy(folder: Path, base: str, exclude: Optional[Path] = None) -> Optional[Tuple[float, Path]]:
    """
    Best-effort guess of EF. Preference order:
      1) <base>.dos or *.dos
      2) *.log.scf / *.scf.out
      3) *.log.bands / *.band*.out
      4) anything else
    """
    candidates: List[Path] = []

    # strongest preference: base.dos
    dos1 = folder / f"{base}.dos"
    if dos1.exists():
        candidates.append(dos1)
    candidates += sorted(folder.glob("*.dos"))
    candidates += sorted(folder.glob("*.log.dos"))
    candidates += sorted(folder.glob("*.log.fs.bands"))

    # other logs
    candidates += sorted(folder.glob("*.log.scf"))
    candidates += sorted(folder.glob("*.scf.out"))
    candidates += sorted(folder.glob("*.log.bands"))
    candidates += sorted(folder.glob("*.bands.out"))
    candidates += sorted(folder.glob("*.band.out"))
    candidates += sorted(folder.glob("*.out"))
    candidates += sorted(folder.glob("*.log*"))

    # de-dup / exclude
    uniq: List[Path] = []
    seen = set()
    for p in candidates:
        rp = p.resolve()
        if exclude is not None and rp == exclude.resolve():
            continue
        if rp in seen or not p.is_file():
            continue
        seen.add(rp)
        uniq.append(p)

    def score(p: Path) -> Tuple[int, str]:
        n = p.name.lower()
        s = 0
        if n == f"{base}.dos".lower():
            s -= 100
        if n.endswith(".dos"):
            s -= 80
        if "log.dos" in n:
            s -= 70
        if "log.fs.bands" in n:
            s -= 60
        if "log.scf" in n or "scf.out" in n:
            s -= 40
        if "log.bands" in n or "bands.out" in n or "band.out" in n:
            s -= 30
        return (s, n)

    uniq.sort(key=score)

    for p in uniq:
        try:
            ef = parse_fermi_from_text(_read_text(p))
            if ef is not None:
                return ef, p
        except Exception:
            continue
    return None


def build_groups(
    states: List[ProjState],
    group_by: str,
    orbitals: List[str],
    elements: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[int, str]]:
    orbitals_set = set(orbitals)
    elems: List[str] = []
    if elements is None:
        for s in states:
            if s.elem not in elems:
                elems.append(s.elem)
    else:
        elems = elements

    orb_order = ["s", "p", "d", "f", "g", "h", "i"]
    state2grp: Dict[int, str] = {}
    groups_set = set()

    for s in states:
        orb = L2ORB.get(s.l, f"l{s.l}")
        if orb not in orbitals_set:
            continue
        if s.elem not in elems:
            continue

        if group_by == "orbital":
            g = orb
        elif group_by == "element-orbital":
            g = f"{s.elem}_{orb}"
        else:
            raise ValueError(f"Unknown group_by: {group_by}")

        state2grp[s.state] = g
        groups_set.add(g)

    if group_by == "orbital":
        groups = [o for o in orb_order if o in groups_set] + sorted([g for g in groups_set if g not in orb_order])
    else:
        groups = []
        for el in elems:
            for o in orb_order:
                g = f"{el}_{o}"
                if g in groups_set:
                    groups.append(g)
        for g in sorted(groups_set):
            if g not in groups:
                groups.append(g)

    return groups, state2grp


def generate_portable_awk(groups: List[str], state2grp: Dict[int, str]) -> str:
    """
    Generate a POSIX-awk-compatible script that reads weights from tokens like:
      0.245*[#   7]
    """
    L: List[str] = []
    L.append("# projwfc_to_bands.awk (auto-generated)")
    L.append("# Portable AWK (works with awk/mawk/gawk).")
    L.append("# Usage:")
    L.append("#   gawk -v efermi=<EF> -f projwfc_to_bands.awk projwfc_stdout > <prefix>.projbands")
    L.append("#   (or /usr/bin/awk, if gawk is not available)")
    L.append("")
    L.append("BEGIN {")
    L.append("  if (ef != \"\")           ef0 = ef + 0;")
    L.append("  else if (efermi != \"\")  ef0 = efermi + 0;")
    L.append("  else                     ef0 = 0;")
    L.append(f"  ngrp = {len(groups)};")
    for i, g in enumerate(groups, 1):
        L.append(f'  grp[{i}] = "{g}";')
    for st in sorted(state2grp):
        g = state2grp[st]
        L.append(f'  state2grp[{st}] = "{g}";')
    L.append("  klen = 0; ik = 0;")
    L.append("}")
    L.append("")
    L.append("/ state #/ {")
    L.append("  if (match($0, /state[[:space:]]*#[[:space:]]*[0-9]+/)) {")
    L.append("    tmp = substr($0, RSTART, RLENGTH);")
    L.append("    gsub(/[^0-9]/, \"\", tmp);")
    L.append("    st = tmp + 0;")
    L.append("    if (state2grp[st] != \"\") print \"# \" $0;")
    L.append("  }")
    L.append("}")
    L.append("")
    L.append("/ k = / && (ik==0) {")
    L.append("  printf \"# energies were translated by aligning to the reference value EF= %11.5f\\n\", ef0;")
    L.append("  printf \"%3s %11s %11s %7s\", \"#iK\", \"K-length\", \"E-EF(eV)\", \"[TOTAL]\";")
    L.append("  for (i=1; i<=ngrp; i++) printf \" %7s\", grp[i];")
    L.append("  printf \"\\n\";")
    L.append("}")
    L.append("")
    L.append("/ k = / {")
    L.append("  kx=$3; ky=$4; kz=$5;")
    L.append("  if (ik) { dk=sqrt((kx-kxo)^2+(ky-kyo)^2+(kz-kzo)^2); klen+=dk; }")
    L.append("  ik++; kxo=kx; kyo=ky; kzo=kz;")
    L.append("}")
    L.append("")
    L.append("/==== e/ {")
    L.append("  e = $(NF-2) + 0;")
    L.append("  tot = 0;")
    L.append("  for (i=1; i<=ngrp; i++) w[grp[i]] = 0;")
    L.append("}")
    L.append("")
    L.append("{")
    L.append("  line = $0;")
    L.append("  while (match(line, /\\[# *[0-9]+ *\\]/)) {")
    L.append("    tag_start = RSTART; tag_len = RLENGTH;")
    L.append("    tag = substr(line, tag_start, tag_len);")
    L.append("    st = tag; gsub(/[^0-9]/, \"\", st); st = st + 0;")
    L.append("    prefix = substr(line, 1, tag_start-1);")
    L.append("    pref2 = prefix;")
    L.append("    sub(/[ \\t]*$/, \"\", pref2);")
    L.append("    sub(/\\*[ \\t]*$/, \"\", pref2);")
    L.append("    wt = 0;")
    L.append("    if (match(pref2, /[-+]?[0-9]*\\.?[0-9]+([eE][-+]?[0-9]+)?[ \\t]*$/)) {")
    L.append("      wt_str = substr(pref2, RSTART, RLENGTH);")
    L.append("      wt = wt_str + 0;")
    L.append("    }")
    L.append("    g = state2grp[st];")
    L.append("    if (g != \"\") { w[g] += wt; tot += wt; }")
    L.append("    line = substr(line, tag_start + tag_len);")
    L.append("  }")
    L.append("}")
    L.append("")
    L.append("/\\|psi\\|/ {")
    L.append("  printf \"%3d %11.5f %11.5f %7.3f\", ik, klen, e-ef0, tot;")
    L.append("  for (i=1; i<=ngrp; i++) printf \" %7.3f\", w[grp[i]];")
    L.append("  printf \"\\n\";")
    L.append("}")
    return "\n".join(L)


def write_gnuplot_template(prefix: str, groups: List[str], xtics_line: Optional[str] = None) -> str:
    """
    Gnuplot template to plot circles (fatbands) from <prefix>.projbands
    """
    colors = ["green", "orange", "blue", "red", "violet", "cyan", "black", "#0088cc", "#cc8800"]
    lines: List[str] = []
    lines.append("set term pngcairo size 1200,800 enhanced font 'Arial,18'")
    lines.append(f"set out '{prefix}.projbands.png'")
    lines.append("set ylabel 'E - E_F (eV)'")
    lines.append("set xlabel 'k-path'")
    lines.append("unset grid")
    lines.append("set xzeroaxis")
    lines.append("# Only Fermi line at 0 eV")
    lines.append("set arrow 1 from graph 0, first 0 to graph 1, first 0 nohead dt 2 lw 2 lc rgb 'black'")
    if xtics_line:
        lines.append(xtics_line)
        lines.append("set grid xtics")
    lines.append("")
    lines.append("# radius scaling (edit if circles too big/small)")
    lines.append("radius(w)=w/30.0")
    lines.append("")
    plot_parts = []
    for i, g in enumerate(groups):
        col = 5 + i  # columns: 1 iK, 2 klen, 3 E-EF, 4 TOTAL, then groups
        color = colors[i % len(colors)]
        plot_parts.append(f"'{prefix}.projbands' u 2:3:(radius(${col})) w circles lc rgb '{color}' t '{g}'")
    lines.append("plot " + ", \\\n     ".join(plot_parts))
    lines.append("")
    return "\n".join(lines)


# ------------------------ k-label support (optional) ------------------------

def _normalize_gnu_label(label: str) -> str:
    lab = label.strip()
    if lab in ["G", "Γ", "Gamma", "GAMMA", r"\Gamma", "GM"]:
        return "{/Symbol G}"
    return lab


def _extract_kpath_labels_crystal_b(band_in: Path) -> Optional[List[Tuple[str, int]]]:
    """
    If band input uses K_POINTS crystal_b, return list of (label, npoints_to_next).
    Label is read from '!' comment if present, else empty.
    """
    lines = _read_text(band_in).splitlines()
    kline_idx = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*K_POINTS\b", line, flags=re.IGNORECASE) and "crystal_b" in line.lower():
            kline_idx = i
            break
    if kline_idx is None:
        return None
    j = kline_idx + 1
    while j < len(lines) and lines[j].strip() == "":
        j += 1
    if j >= len(lines):
        return None
    try:
        n_special = int(float(lines[j].split()[0]))
    except Exception:
        return None

    pts: List[Tuple[str, int]] = []
    for _ in range(n_special):
        j += 1
        if j >= len(lines):
            break
        raw = lines[j]
        if raw.strip() == "":
            continue
        if "!" in raw:
            left, right = raw.split("!", 1)
            label = _normalize_gnu_label(right.strip())
        else:
            left = raw
            label = ""
        parts = left.split()
        if len(parts) < 4:
            continue
        try:
            npts = int(float(parts[3]))
        except Exception:
            npts = 0
        pts.append((label, npts))
    return pts if len(pts) >= 2 else None


def _unique_x_from_projbands(projbands: Path) -> List[float]:
    xs = set()
    for line in _read_text(projbands).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            xs.add(float(parts[1]))  # K-length is column 2
        except Exception:
            continue
    return sorted(xs)


def build_xtics_line_from_band_and_data(band_in: Path, projbands: Path) -> Optional[str]:
    """
    Build a gnuplot "set xtics (...)" line if crystal_b labels exist.
    Uses the real K-length grid from projbands to position ticks.
    """
    spec = _extract_kpath_labels_crystal_b(band_in)
    if spec is None:
        return None
    xs = _unique_x_from_projbands(projbands)
    if len(xs) < 2:
        return None

    labels = [lab for (lab, _) in spec]
    npts_list = [n for (_, n) in spec]

    boundaries = [0]
    cum = 0
    for seg in range(len(spec) - 1):
        npts = npts_list[seg]
        if npts <= 1:
            continue
        cum += (npts - 1)
        boundaries.append(cum)

    max_idx = len(xs) - 1
    boundaries = [min(max(b, 0), max_idx) for b in boundaries]
    if boundaries and boundaries[-1] != max_idx:
        boundaries[-1] = max_idx

    pairs = []
    for lab, bidx in zip(labels, boundaries):
        if not lab:
            continue
        pairs.append((lab, xs[bidx]))

    if not pairs:
        return None

    tic = ",".join([f"\"{lab}\" {x:.6f}" for lab, x in pairs])
    return f"set xtics ({tic})"


# ------------------------ workflow (SCF->BANDS->PROJWFC->AWK->PLOT) ---------

def _find_kpdos_in(folder: Path, base: str) -> Optional[Path]:
    preferred = folder / f"{base}.kpdos.in"
    if preferred.exists():
        return preferred
    # common alternative
    alt = folder / "espresso.kpdos.in"
    if alt.exists():
        return alt
    cands = sorted(folder.glob("*.kpdos.in")) + sorted(folder.glob("*kpdos*.in"))
    cands = [c for c in cands if c.is_file()]
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    print("Multiple kpdos/projwfc input candidates found:")
    for i, c in enumerate(cands, 1):
        print(f"  {i}) {c.name}")
    ans = input("Choose number (Enter=1): ").strip()
    if ans.isdigit() and 1 <= int(ans) <= len(cands):
        return cands[int(ans)-1]
    return cands[0]


def _write_kpdos_in(path: Path, outdir: str, prefix: str, base: str) -> None:
    filpdos = f"{base}.k"
    txt = f""" &projwfc
    outdir='{outdir}'
    prefix='{prefix}'
    ngauss=0, degauss=0.036748
    DeltaE=0.01
    kresolveddos=.true.
    filpdos='{filpdos}'
 /
"""
    path.write_text(txt)


def _pick_awk_exe() -> str:
    if _which("gawk"):
        return "gawk"
    if Path("/usr/bin/awk").exists():
        return "/usr/bin/awk"
    return "awk"


def run_workflow(args: argparse.Namespace) -> int:
    folder = Path(args.path).expanduser().resolve()
    scf_in, band_in = _find_inputs(folder)
    base = _base_from_scf(scf_in)

    scf_txt = _read_text(scf_in)
    prefix = _find_var(scf_txt, "prefix") or base
    outdir = _find_var(scf_txt, "outdir")
    if not outdir:
        print(f"[ERROR] outdir not found in {scf_in.name} (&control).", file=sys.stderr)
        return 2

    print("\nDetected from SCF input:")
    print(f"  SCF input  : {scf_in.name}")
    print(f"  BAND input : {band_in.name}")
    print(f"  prefix     : {prefix}")
    print(f"  outdir     : {outdir}")
    print(f"  file base  : {base}\n")

    # executables
    pw = args.pw
    projwfc = args.projwfc
    gnuplot = args.gnuplot

    # command wrapper
    def maybe_mpi(exe: str) -> List[str]:
        if args.mpirun:
            return [args.mpirun, "-np", str(args.np), exe]
        return [exe]

    pw_cmd = maybe_mpi(pw)
    proj_cmd = maybe_mpi(projwfc)

    # logs (match your screenshot naming)
    scf_log = folder / f"{base}.log.scf"
    bands_log = folder / f"{base}.log.bands"
    kpdos_log = folder / f"{base}.log.kpdos"

    # total steps
    total = 5
    step = 1

    # --- Step 1: SCF ---
    _print_step(step, total, "PW SCF", folder, " ".join(pw_cmd), scf_in, scf_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(pw_cmd + ["-in", scf_in.name], cwd=folder, log_path=scf_log)
        if rc != 0:
            print(f"[ERROR] SCF failed (exit {rc})")
            return rc
    else:
        print("[skip] SCF skipped.")
    step += 1

    # --- Step 2: BANDS ---
    _print_step(step, total, "PW BANDS (k-path)", folder, " ".join(pw_cmd), band_in, bands_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(pw_cmd + ["-in", band_in.name], cwd=folder, log_path=bands_log)
        if rc != 0:
            print(f"[ERROR] BANDS failed (exit {rc})")
            return rc
    else:
        print("[skip] BANDS skipped.")
    step += 1

    # --- Step 3: PROJWFC kpdos ---
    kpdos_in = _find_kpdos_in(folder, base)
    if kpdos_in is None:
        kpdos_in = folder / f"{base}.kpdos.in"
        _write_kpdos_in(kpdos_in, outdir=outdir, prefix=prefix, base=base)
        print(f"[OK] Generated missing kpdos input: {kpdos_in.name}  (outdir from {scf_in.name})")

    _print_step(step, total, "projwfc.x (k-resolved DOS / kPDOS)", folder, " ".join(proj_cmd), kpdos_in, kpdos_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(proj_cmd + ["-in", kpdos_in.name], cwd=folder, log_path=kpdos_log)
        if rc != 0:
            print(f"[ERROR] projwfc.x failed (exit {rc})")
            return rc
    else:
        print("[skip] projwfc skipped.")
    step += 1

    # If projwfc step was skipped, allow user to choose an existing stdout log
    projwfc_stdout = kpdos_log
    if not projwfc_stdout.exists():
        # Try to find an existing projwfc/kpdos stdout file in the folder
        cand_all = _find_candidates(folder)
        good = []
        for p in cand_all:
            try:
                head = _read_text(p)[:30000]
            except Exception:
                continue
            if _looks_like_projwfc_kpdos(head):
                good.append(p)
        if good:
            print("\nprojwfc stdout log not found: " + projwfc_stdout.name)
            print("Select an existing projwfc/kpdos stdout file to use for AWK extraction:")
            projwfc_stdout = _choose_file(good)
            print(f"Using: {projwfc_stdout.name}\n")
    # --- Step 4: Generate AWK + run extraction ---
    _print_step(step, total, "Extract projected bands from projwfc stdout (AWK)", folder, "internal", None, None)

    # check projwfc log exists
    if not projwfc_stdout.exists():
        print(f"[ERROR] Missing projwfc stdout log: {projwfc_stdout.name}", file=sys.stderr)
        return 2

    # detect EF (prefer base.dos)
    ef = args.efermi
    if ef is None:
        guess = guess_fermi_energy(folder, base=base, exclude=projwfc_stdout)
        if guess:
            ef_guess, src = guess
            print(f"Detected possible Fermi energy EF={ef_guess:.6f} eV from {src.name}")
            ans = input("Press Enter to accept, or type EF value (eV): ").strip()
            ef = float(ans) if ans else ef_guess
        else:
            ans = input("Enter Fermi energy EF (eV) [default 0 = no shift]: ").strip()
            ef = float(ans) if ans else 0.0

    # parse states & ask grouping (reuse logic from generate-only mode)
    states = parse_projwfc_states(projwfc_stdout)
    print("\n" + summarize_states(states))
    if not states:
        print("[ERROR] No 'state #' lines found in projwfc stdout. Cannot proceed.", file=sys.stderr)
        return 2

    present_orbs = [o for o in ["s","p","d","f","g","h","i"] if any(L2ORB.get(s.l, "") == o for s in states)]
    elems = []
    for s in states:
        if s.elem not in elems:
            elems.append(s.elem)

    # grouping choices
    print("\nChoose grouping:")
    print("  1) orbital totals (s, p, d, f, ...)")
    print("  2) element-orbital (Si_p, Pt_d, ...)")
    ans = input("Enter choice [default 2]: ").strip() or "2"
    group_by = "orbital" if ans == "1" else "element-orbital"

    elements: List[str]
    if group_by == "element-orbital":
        print(f"Detected elements: {', '.join(elems)}")
        ans = input("Elements to include (space-separated) [default: all]: ").strip()
        elements = ans.split() if ans else elems
    else:
        elements = elems

    print(f"Orbitals present: {', '.join(present_orbs)}")
    ans = input("Orbitals to include (space-separated, e.g. s p d) [default: all present]: ").strip()
    orbitals = ans.split() if ans else present_orbs
    if not orbitals:
        orbitals = present_orbs

    groups, state2grp = build_groups(states, group_by=group_by, orbitals=orbitals, elements=elements)
    if not groups:
        print("[ERROR] No groups produced. Check elements/orbitals selection.", file=sys.stderr)
        return 2

    awk_name = args.awk_name
    out_prefix = args.out_prefix or base  # keep espresso.* style by default
    if args.out_prefix is None:
        ans = input(f"\nOutput prefix [{out_prefix}]: ").strip()
        if ans:
            out_prefix = ans
    projbands_name = f"{out_prefix}.projbands"
    gnuplot_name = args.gnuplot_name or f"{out_prefix}.gnuplot"

    awk_path = folder / awk_name
    awk_path.write_text(generate_portable_awk(groups, state2grp))
    print(f"[OK] Wrote AWK script: {awk_path.name}")

    # build xtics if possible (crystal_b with labels)
    xtics_line = None
    # We'll only build xtics after projbands exists; so generate gnuplot later

    # run AWK extraction (use gawk or /usr/bin/awk)
    awk_exe = _pick_awk_exe()
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        out_path = folder / projbands_name
        cmd = [awk_exe, "-v", f"efermi={ef:.6f}", "-f", awk_path.name, projwfc_stdout.name]
        # redirect to file
        print("[cmd] " + " ".join(cmd) + f" > {out_path.name}")
        with open(out_path, "w", encoding="utf-8", errors="ignore") as fout:
            proc = subprocess.run(cmd, cwd=str(folder), stdout=fout, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            print(proc.stderr)
            print(f"[ERROR] AWK extraction failed (exit {proc.returncode})")
            return proc.returncode
        print(f"[OK] Wrote: {out_path.name}")
        # now try xtics
        xtics_line = build_xtics_line_from_band_and_data(band_in, out_path)
    else:
        print("[skip] AWK extraction skipped.")
    step += 1

    # --- Step 5: gnuplot ---
    # write gnuplot after we know xtics (if any)
    gp_path = folder / gnuplot_name
    gp_path.write_text(write_gnuplot_template(prefix=out_prefix, groups=groups, xtics_line=xtics_line))
    print(f"[OK] Wrote gnuplot script: {gp_path.name}")

    _print_step(step, total, "gnuplot (PNG)", folder, gnuplot, gp_path, folder / f"{out_prefix}.log.projbands.plot")
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        if not _which(gnuplot) and not Path(gnuplot).exists():
            print(f"[ERROR] gnuplot not found: {gnuplot}", file=sys.stderr)
            return 2
        rc = _run_and_tee([gnuplot, gp_path.name], cwd=folder, log_path=folder / f"{out_prefix}.log.projbands.plot")
        if rc != 0:
            print(f"[ERROR] gnuplot failed (exit {rc})")
            return rc
        print(f"[DONE] Wrote: {out_prefix}.projbands.png")
    else:
        print("[skip] gnuplot skipped. You can run later:\n  gnuplot " + gp_path.name)

    return 0


# ------------------------ generate-only mode (original behaviour) -----------

def _find_candidates(folder: Path) -> List[Path]:
    pats = [
        "*.log.kpdos",
        "*log.kpdos*",
        "*.log.projwfc",
        "*log.projwfc*",
        "*kpdos*.out",
        "*.kpdos.out",
        "*projwfc*.out",
        "*.projwfc.out",
        "*kresolved*",
        "*.out",
        "*.log*",
    ]
    seen = set()
    out: List[Path] = []
    for pat in pats:
        for p in folder.glob(pat):
            if p.is_file() and p.resolve() not in seen:
                seen.add(p.resolve())
                out.append(p)

    def score(p: Path) -> Tuple[int, str]:
        name = p.name.lower()
        s = 0
        if name.endswith(".log.kpdos") or ".log.kpdos" in name:
            s -= 30
        if "kpdos" in name:
            s -= 20
        if "projwfc" in name:
            s -= 10
        if name.endswith(".out"):
            s -= 2
        if name.endswith(".log"):
            s -= 1
        return (s, name)

    out.sort(key=score)
    return out


def _choose_file(cands: List[Path]) -> Path:
    if not cands:
        raise FileNotFoundError("No candidate projwfc/kpdos log files found.")
    if len(cands) == 1:
        return cands[0]

    print("Detected possible projwfc/kpdos outputs:")
    for i, p in enumerate(cands, 1):
        try:
            sz = p.stat().st_size
        except Exception:
            sz = 0
        print(f"  {i:2d}) {p.name}   ({sz/1024:.1f} kB)")
    while True:
        ans = input(f"Enter choice [1-{len(cands)}] (Enter = 1): ").strip()
        if not ans:
            return cands[0]
        if ans.isdigit() and 1 <= int(ans) <= len(cands):
            return cands[int(ans) - 1]
        print("Invalid choice.")


def infer_prefix_from_name(name: str) -> str:
    for pat in [
        r"^(.*)\.log\.kpdos.*$",
        r"^(.*)\.log\.projwfc.*$",
        r"^(.*)\.kpdos\.out$",
        r"^(.*)\.projwfc\.out$",
        r"^(.*)\.out$",
    ]:
        m = re.match(pat, name)
        if m:
            return m.group(1)
    return name.split(".", 1)[0]


def generate_only(args: argparse.Namespace) -> int:
    folder = Path(args.path).expanduser().resolve()
    if not folder.exists():
        print(f"[ERROR] Folder not found: {folder}", file=sys.stderr)
        return 2

    # choose projwfc stdout log
    if args.projwfc_stdout:
        projwfc = Path(args.projwfc_stdout).expanduser()
        if not projwfc.is_absolute():
            projwfc = folder / projwfc
        projwfc = projwfc.resolve()
        if not projwfc.exists():
            print(f"[ERROR] projwfc file not found: {projwfc}", file=sys.stderr)
            return 2
    else:
        cands = _find_candidates(folder)
        scored = []
        for p in cands:
            try:
                head = _read_text(p)[:30000]
            except Exception:
                continue
            if _looks_like_projwfc_kpdos(head):
                scored.append(p)
        if not scored:
            scored = cands
        projwfc = _choose_file(scored)

    inferred_prefix = infer_prefix_from_name(projwfc.name)
    out_prefix = args.out_prefix or inferred_prefix or "espresso"

    print("\nFile naming (suggestions):")
    print(f"  projwfc stdout   : {projwfc.name}")
    print(f"  output prefix    : {out_prefix}")
    print(f"  AWK script       : {args.awk_name}")
    print(f"  output data      : {out_prefix}.projbands")
    print(f"  gnuplot script   : {args.gnuplot_name or (out_prefix + '.gnuplot')}")
    ans = input(f"\nOutput prefix [{out_prefix}]: ").strip()
    if ans:
        out_prefix = ans

    gnuplot_name = args.gnuplot_name or f"{out_prefix}.gnuplot"
    awk_name = args.awk_name

    states = parse_projwfc_states(projwfc)
    print("\n" + summarize_states(states))
    if not states:
        print("[ERROR] No 'state #' lines found. This does not look like projwfc.x output.", file=sys.stderr)
        return 2

    present_orbs = [o for o in ["s","p","d","f","g","h","i"] if any(L2ORB.get(s.l, "") == o for s in states)]
    elems = []
    for s in states:
        if s.elem not in elems:
            elems.append(s.elem)

    print("\nChoose grouping:")
    print("  1) orbital totals (s, p, d, f, ...)")
    print("  2) element-orbital (Bi_p, Te_p, ...)")
    ans = input("Enter choice [default 2]: ").strip() or "2"
    group_by = "orbital" if ans == "1" else "element-orbital"

    if group_by == "element-orbital":
        print(f"Detected elements: {', '.join(elems)}")
        ans = input("Elements to include (space-separated) [default: all]: ").strip()
        elements = ans.split() if ans else elems
    else:
        elements = elems

    print(f"Orbitals present: {', '.join(present_orbs)}")
    ans = input("Orbitals to include (space-separated) [default: all present]: ").strip()
    orbitals = ans.split() if ans else present_orbs
    if not orbitals:
        orbitals = present_orbs

    # EF
    efermi = args.efermi
    if efermi is None:
        guess = guess_fermi_energy(folder, base=out_prefix, exclude=projwfc)
        if guess:
            ef_guess, src = guess
            print(f"Detected possible Fermi energy EF={ef_guess:.6f} eV from {src.name}")
            ans = input("Press Enter to accept, or type EF value (eV): ").strip()
            efermi = float(ans) if ans else ef_guess
        else:
            ans = input("Enter Fermi energy EF (eV) [default 0]: ").strip()
            efermi = float(ans) if ans else 0.0

    groups, state2grp = build_groups(states, group_by=group_by, orbitals=orbitals, elements=elements)
    if not groups:
        print("[ERROR] No groups produced. Check selections.", file=sys.stderr)
        return 2

    awk_path = folder / awk_name
    awk_path.write_text(generate_portable_awk(groups, state2grp))
    print(f"\n[OK] Wrote AWK script: {awk_path.name}")

    gp_path = folder / gnuplot_name
    gp_path.write_text(write_gnuplot_template(prefix=out_prefix, groups=groups))
    print(f"[OK] Wrote gnuplot script: {gp_path.name}")

    awk_exe = _pick_awk_exe()
    print("\nSuggested commands:")
    print(f"  {awk_exe} -v efermi={efermi:.6f} -f {awk_path.name} {projwfc.name} > {out_prefix}.projbands")
    print(f"  gnuplot {gp_path.name}")

    return 0


# ------------------------ entry point --------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="QE projwfc->fatbands helper (AWK method).\n"
                    "Default behaviour: if espresso.scf.in and espresso.band.in exist, run the full workflow."
    )
    ap.add_argument("--path", default=".", help="Working directory (default: .)")

    # modes
    ap.add_argument("--workflow", action="store_true",
                    help="Force workflow mode (SCF->BANDS->PROJWFC->AWK->PLOT).")
    ap.add_argument("--generate-only", action="store_true",
                    help="Force generate-only mode (do not run QE). Uses existing projwfc/kpdos stdout.")

    # workflow executables
    ap.add_argument("--pw", default="pw.x", help="pw.x executable (default: pw.x)")
    ap.add_argument("--projwfc", default="projwfc.x", help="projwfc.x executable (default: projwfc.x)")
    ap.add_argument("--gnuplot", default="gnuplot", help="gnuplot executable (default: gnuplot)")
    ap.add_argument("--mpirun", default="", help="MPI launcher, e.g. mpirun (optional)")
    ap.add_argument("--np", type=int, default=1, help="MPI ranks (only used if --mpirun is set)")

    # shared outputs
    ap.add_argument("--out-prefix", default=None, help="Output naming prefix (default: inferred or SCF base)")
    ap.add_argument("--awk-name", default="projwfc_to_bands.awk", help="AWK filename to write")
    ap.add_argument("--gnuplot-name", default=None, help="Gnuplot script filename (default: <prefix>.gnuplot)")
    ap.add_argument("--efermi", type=float, default=None, help="Fermi energy in eV (optional; auto-detect if missing)")

    # generate-only specific
    ap.add_argument("--projwfc-stdout", default=None, help="projwfc/kpdos stdout file for generate-only mode")

    args = ap.parse_args()
    folder = Path(args.path).expanduser().resolve()

    # Explicit mode selection always wins
    if args.generate_only:
        try:
            return generate_only(args)
        except FileNotFoundError as e:
            print(f"[ERROR] {e}", file=sys.stderr)
            return 2

    if args.workflow:
        return run_workflow(args)

    # Auto mode:
    # - If user supplied a projwfc stdout explicitly -> generate-only
    if args.projwfc_stdout:
        try:
            return generate_only(args)
        except FileNotFoundError as e:
            print(f"[ERROR] {e}", file=sys.stderr)
            return 2

    # - If we see espresso.scf.in + espresso.band.in, assume "start from scratch" workflow
    if (folder / "espresso.scf.in").exists() and (folder / "espresso.band.in").exists():
        return run_workflow(args)

    # - Otherwise: try generate-only; if no candidate logs, print a helpful hint
    try:
        return generate_only(args)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        print("\nHint: No projwfc/kpdos stdout found. If you want to start from scratch, run:")
        print("  python awk.py --workflow --path .\n")
        print("Or ensure you have these inputs in the folder:")
        print("  espresso.scf.in  and  espresso.band.in")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
