#!/usr/bin/env python3
"""
qe_kpdos_fatband_workflow_ni_style_v2.py

Fixes vs v1 (based on your screenshots):
- Gnuplot output now matches the original run_ni layout:
  * manual multiplot with dx/dy margins (larger panels, less whitespace)
  * no ugly numeric xtics (we set custom xtics at special points when possible)
  * y-range defaults to AUTO from the kPDOS total file (so Ni shows up to ~20 eV like run_ni)
- Keeps the same outdir from espresso.scf.in for generated inputs
- Prompts before each step: [Enter]=run [s]=skip [q]=quit

Workflow (from scratch):
1) pw.x      SCF      (espresso.scf.in)
2) pw.x      BANDS    (espresso.band.in)
3) projwfc.x kPDOS    (espresso.kpdos.in generated if missing)
4) gnuplot            (espresso.kpdos_up.png / espresso.kpdos_dw.png OR espresso.kpdos.png)

Outputs (base derived from scf input, usually "espresso"):
  espresso.log.scf
  espresso.log.bands
  espresso.kpdos.in
  espresso.log.kpdos
  espresso.kpdos.gnuplot
  espresso.kpdos_up.png / espresso.kpdos_dw.png (spin) OR espresso.kpdos.png (non-spin)

Usage:
  python qe_kpdos_fatband_workflow_ni_style_v2.py --path .

MPI:
  python qe_kpdos_fatband_workflow_ni_style_v2.py --path . --mpirun mpirun --np 8

Override y-range:
  python qe_kpdos_fatband_workflow_ni_style_v2.py --path . --yrange -10.9,20.9
"""

from __future__ import annotations
import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict

_RE_STR = r"""['"]([^'"]+)['"]"""
_RE_NUM = r"""([-+]?\d+(?:\.\d+)?(?:[eEdD][-+]?\d+)?)"""


def _read_text(p: Path) -> str:
    return p.read_text(errors="ignore")


def _which(exe: str) -> Optional[str]:
    return shutil.which(exe)


def _ask_action() -> str:
    s = input("Action: [Enter]=run  [s]=skip  [q]=quit > ").strip().lower()
    if s == "":
        return "run"
    if s.startswith("s"):
        return "skip"
    if s.startswith("q"):
        return "quit"
    return "run"


def _print_step(step: int, total: int, title: str, workdir: Path, exe: str, infile: Optional[Path], logfile: Path) -> None:
    bar = "=" * 79
    print(bar)
    print(f"Step {step}/{total}: {title}")
    print(f"  Working dir : {workdir}")
    print(f"  Executable  : {exe}")
    if infile is not None:
        print(f"  Input file  : {infile.name}")
    print(f"  Log file    : {logfile.name}")
    print(bar)


def _run_and_tee(cmd: List[str], cwd: Path, log: Path, stdin: Optional[Path] = None) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8", errors="ignore") as f:
        fin = open(stdin, "r", encoding="utf-8", errors="ignore") if stdin else None
        try:
            p = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdin=fin,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
            )
            assert p.stdout is not None
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
            p.wait()
            return int(p.returncode)
        finally:
            if fin is not None:
                fin.close()


def _find_var(text: str, var: str) -> Optional[str]:
    m = re.search(rf"\b{re.escape(var)}\s*=\s*{_RE_STR}", text, flags=re.IGNORECASE)
    return m.group(1).strip() if m else None


def _default_base(scf_in: Path) -> str:
    if scf_in.name.endswith(".scf.in"):
        return scf_in.name[:-len(".scf.in")]
    return scf_in.stem


def _choose_file(prompt: str, files: List[Path]) -> Path:
    if len(files) == 1:
        return files[0]
    print(prompt)
    for i, p in enumerate(files, 1):
        print(f"  {i}) {p.name}")
    while True:
        ans = input("Choose number: ").strip()
        if ans.isdigit():
            k = int(ans)
            if 1 <= k <= len(files):
                return files[k - 1]
        print("Invalid choice.")


def _find_inputs(folder: Path) -> Tuple[Path, Path]:
    scf_list: List[Path] = []
    band_list: List[Path] = []

    if (folder / "espresso.scf.in").exists():
        scf_list.append(folder / "espresso.scf.in")
    scf_list += sorted(folder.glob("*.scf.in"))
    scf_list += sorted(folder.glob("*scf*.in"))

    if (folder / "espresso.band.in").exists():
        band_list.append(folder / "espresso.band.in")
    band_list += sorted(folder.glob("*.band.in"))
    band_list += sorted(folder.glob("*band*.in"))

    def uniq(seq: List[Path]) -> List[Path]:
        seen = set()
        out = []
        for p in seq:
            rp = str(p.resolve())
            if p.is_file() and rp not in seen:
                out.append(p)
                seen.add(rp)
        return out

    scf_list = uniq(scf_list)
    band_list = uniq(band_list)

    if not scf_list:
        raise FileNotFoundError("No SCF input found (espresso.scf.in / *.scf.in / *scf*.in).")
    if not band_list:
        raise FileNotFoundError("No BAND input found (espresso.band.in / *.band.in / *band*.in).")

    return _choose_file("Multiple SCF inputs found:", scf_list), _choose_file("Multiple BAND inputs found:", band_list)


def _parse_fermi_from_text(text: str) -> Optional[float]:
    for pat in [
        rf"Fermi\s+energy\s+is\s+{_RE_NUM}",
        rf"the\s+Fermi\s+energy\s+is\s+{_RE_NUM}",
        rf"Fermi\s+energy\s*[:=]\s*{_RE_NUM}",
    ]:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1).replace("D", "E").replace("d", "e"))
            except ValueError:
                pass
    return None


def detect_fermi(folder: Path, base: str, scf_log: Optional[Path]) -> Optional[Tuple[float, str]]:
    """
    Prefer espresso.dos / <base>.dos (as you requested), else fall back to scf log.
    """
    candidates: List[Path] = []
    for p in [folder / f"{base}.dos", folder / "espresso.dos"]:
        if p.exists():
            candidates.append(p)
    candidates += sorted([p for p in folder.glob("*dos*") if p.is_file()])
    # de-dup
    seen = set()
    uniq = []
    for p in candidates:
        rp = str(p.resolve())
        if rp not in seen:
            uniq.append(p)
            seen.add(rp)

    for p in uniq:
        val = _parse_fermi_from_text(_read_text(p))
        if val is not None:
            return val, p.name

    if scf_log and scf_log.exists():
        val = _parse_fermi_from_text(_read_text(scf_log))
        if val is not None:
            return val, scf_log.name
    return None


def write_kpdos_in(path: Path, prefix: str, outdir: str, filpdos: str) -> None:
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


@dataclass
class Panel:
    title: str
    file: Path


def _list_kpdos_files(folder: Path, filpdos: str) -> Tuple[Optional[Path], List[Path]]:
    tot = folder / f"{filpdos}.pdos_tot"
    if not tot.exists():
        tot = None
    orb = sorted(folder.glob(f"{filpdos}.pdos_atm#*"))
    return tot, orb


def _orb_from_name(p: Path) -> str:
    m = re.search(r"wfc#\d+\(([^)]+)\)", p.name)
    if m:
        return m.group(1)
    m = re.search(r"\(([^)]+)\)\s*$", p.name)
    return m.group(1) if m else p.name


def choose_panels(tot: Optional[Path], orb_files: List[Path]) -> List[Panel]:
    panels: List[Panel] = []
    if tot is not None:
        panels.append(Panel("Total DOS", tot))

    by_orb: Dict[str, List[Path]] = {}
    for f in orb_files:
        by_orb.setdefault(_orb_from_name(f), []).append(f)

    def pick(orb: str, title: str):
        if orb in by_orb and by_orb[orb]:
            panels.append(Panel(title, by_orb[orb][0]))

    # Ni-style default: Total + s + d (if present)
    pick("s", "s-DOS")
    pick("d", "d-DOS")
    if len(panels) < 3:
        pick("p", "p-DOS")
    if len(panels) > 3:
        panels = panels[:3]

    print("\nDetected kPDOS files:")
    if tot is not None:
        print(f"  [T] {tot.name}")
    for i, f in enumerate(orb_files, 1):
        print(f"  [{i}] {f.name}")

    print("\nDefault panels (Enter to accept):")
    for p in panels:
        print(f"   - {p.title}: {p.file.name}")

    ans = input("Press Enter to accept default, or type indices like: T,1,5 (max 5 panels) > ").strip()
    if ans == "":
        return panels

    tokens = [t.strip() for t in ans.split(",") if t.strip()]
    chosen: List[Panel] = []
    for t in tokens:
        if t.upper() == "T" and tot is not None:
            chosen.append(Panel("Total DOS", tot))
        elif t.isdigit():
            k = int(t)
            if 1 <= k <= len(orb_files):
                f = orb_files[k - 1]
                chosen.append(Panel(f"{_orb_from_name(f)}-DOS", f))

    # de-dup
    seen = set()
    uniq: List[Panel] = []
    for p in chosen:
        rp = str(p.file.resolve())
        if rp not in seen:
            uniq.append(p)
            seen.add(rp)
    return uniq[:5] if uniq else panels


def _k_range_and_spin(tot_file: Path) -> Tuple[int, int, bool]:
    xmin = None
    xmax = None
    spin = False
    for line in _read_text(tot_file).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 4:
            spin = True
        try:
            x = int(float(parts[0]))
        except Exception:
            continue
        xmin = x if xmin is None else min(xmin, x)
        xmax = x if xmax is None else max(xmax, x)
    return (xmin or 1), (xmax or 1), spin


def _auto_yrange_from_tot(tot_file: Path, ef: float, margin: float = 0.5) -> Tuple[float, float]:
    ymin = None
    ymax = None
    for line in _read_text(tot_file).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            y = float(parts[1]) - ef
        except Exception:
            continue
        ymin = y if ymin is None else min(ymin, y)
        ymax = y if ymax is None else max(ymax, y)
    if ymin is None or ymax is None:
        return (-10.9, 20.9)
    return (ymin - margin, ymax + margin)


def _parse_kpoints_explicit(band_in: Path) -> Optional[List[Tuple[int, float, float, float]]]:
    """
    Parse explicit K_POINTS block:
      K_POINTS
      N
      kx ky kz w_or_index
    Returns list of (index, kx, ky, kz) where index is the point count 1..N.
    """
    lines = _read_text(band_in).splitlines()
    # find K_POINTS line
    kidx = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*K_POINTS\b", line, flags=re.IGNORECASE):
            kidx = i
            break
    if kidx is None:
        return None
    j = kidx + 1
    while j < len(lines) and lines[j].strip() == "":
        j += 1
    if j >= len(lines):
        return None
    try:
        nk = int(float(lines[j].split()[0]))
    except Exception:
        return None
    pts: List[Tuple[int, float, float, float]] = []
    for n in range(nk):
        j += 1
        if j >= len(lines):
            break
        raw = lines[j].strip()
        if not raw or raw.startswith("#"):
            continue
        # remove comments after !
        if "!" in raw:
            raw = raw.split("!", 1)[0].strip()
        parts = raw.split()
        if len(parts) < 3:
            continue
        try:
            kx, ky, kz = float(parts[0]), float(parts[1]), float(parts[2])
        except Exception:
            continue
        pts.append((n + 1, kx, ky, kz))
    return pts if pts else None


def _close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


def _vec_close(v: Tuple[float, float, float], w: Tuple[float, float, float], tol: float = 1e-6) -> bool:
    return _close(v[0], w[0], tol) and _close(v[1], w[1], tol) and _close(v[2], w[2], tol)


def _xtics_ni_like(band_in: Path, xmax: int) -> Optional[str]:
    """
    Try to mimic run_ni xtics for explicit k-point lists (no labels):
      ("X" 1,"Gamma" <idx_gamma>,"K" <idx_k>,"X" xmax)
    Works automatically for Ni example because:
      Gamma is exactly (0,0,0)
      K is exactly (0.75,0.75,0)
      start is X (1,0,0) and end we label X if start recognized.
    """
    pts = _parse_kpoints_explicit(band_in)
    if not pts:
        return None

    # find Gamma
    idx_gamma = None
    for idx, kx, ky, kz in pts:
        if _vec_close((kx, ky, kz), (0.0, 0.0, 0.0), tol=1e-8):
            idx_gamma = idx
            break

    # find K for fcc-style (0.75,0.75,0)
    idx_k = None
    for idx, kx, ky, kz in pts:
        if _vec_close((kx, ky, kz), (0.75, 0.75, 0.0), tol=1e-6):
            idx_k = idx
            break

    # label start
    start = pts[0]
    start_label = None
    if _vec_close((start[1], start[2], start[3]), (1.0, 0.0, 0.0), tol=1e-6):
        start_label = "X"
    elif _vec_close((start[1], start[2], start[3]), (0.5, 0.0, 0.5), tol=1e-6):
        start_label = "X"
    elif _vec_close((start[1], start[2], start[3]), (0.0, 0.5, 0.5), tol=1e-6):
        start_label = "X"
    else:
        start_label = "X"  # Ni-style assumption (still better than numbers)

    end_label = start_label if idx_gamma is not None else "X"

    items = [(start_label, 1)]
    if idx_gamma is not None:
        items.append(("Gamma", idx_gamma))
    if idx_k is not None:
        items.append(("K", idx_k))
    items.append((end_label, xmax))

    # sort by position and de-dup
    seen = set()
    uniq = []
    for lab, pos in sorted(items, key=lambda t: t[1]):
        key = (lab, pos)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((lab, pos))
    return "(" + ",".join([f"\"{lab}\" {pos}" for lab, pos in uniq]) + ")"


def write_gnuplot_kpdos(script: Path, base: str, ef: float, panels: List[Panel],
                       spin: bool, xmin: int, xmax: int, yrange: Tuple[float, float],
                       xtics: Optional[str], alpha: float = 0.7) -> None:
    """
    Write a gnuplot script that matches run_ni visual style (manual multiplot).
    """
    ymin, ymax = yrange
    n = max(1, len(panels))
    width = 1000 if n <= 3 else int(1000 * (n / 3.0))
    height = 500

    # If xtics missing: DO NOT show numeric clutter -> show only start/end.
    if not xtics:
        xtics = f"(\"\" {xmin},\"\" {xmax})"

    # place y-label as free text at the right, like run_ni
    y_label_x = xmax + max(1, int(0.03 * xmax))
    y_label_y = ymin + 0.5 * (ymax - ymin)

    header = f"""# Auto-generated gnuplot for k-resolved DOS (Ni-style)
set term pngcairo size {width},{height} enhanced font "Arial,18"
set pm3d
set view 0,0
f(z)=z**({alpha})
ef={ef:.10f}

unset xtics
set xtics out nomirror {xtics}
set xrange [{xmin}:{xmax}]
set label 1 "E-E_F(eV)" at {y_label_x},{y_label_y}

set ytics out nomirror
set yrange [{ymin:.6f}:{ymax:.6f}]
unset ztics
unset key
unset colorbox
"""

    def multiplot_block(col: int, outpng: str) -> str:
        b = []
        b.append(f"set output '{outpng}'")
        b.append("set origin 0,0")
        b.append("set size 1,1")
        b.append("set multiplot")
        b.append("  dx=.1 ; dy=.30   # reduce margins like run_ni")
        b.append("  set title offset 0,-7")
        # same formula as run_ni, generalized to n panels
        b.append(f"  set size 1./{n}+1.4*dx,1.+2*dy")
        for i, p in enumerate(panels):
            b.append(f"  set origin {i}./{n}-dx,0-dy")
            b.append(f"  set title '{p.title}'")
            b.append(f"  splot '{p.file.name}' u 1:($2-ef):(f(${col})) w pm3d")
        b.append("unset multiplot")
        return "\n".join(b) + "\n"

    body = ""
    if spin:
        body += multiplot_block(3, f"{base}.kpdos_up.png")
        body += "\n"
        body += multiplot_block(4, f"{base}.kpdos_dw.png")
    else:
        body += multiplot_block(3, f"{base}.kpdos.png")

    script.write_text(header + "\n" + body)


def main() -> int:
    ap = argparse.ArgumentParser(description="Ni-style kPDOS map workflow (fixed layout/xtics/yrange)")
    ap.add_argument("--path", default=".", help="Working folder")
    ap.add_argument("--pw", default="pw.x", help="pw.x executable")
    ap.add_argument("--projwfc", default="projwfc.x", help="projwfc.x executable")
    ap.add_argument("--gnuplot", default="gnuplot", help="gnuplot executable")
    ap.add_argument("--mpirun", default="", help="MPI launcher (mpirun/srun). Empty -> serial.")
    ap.add_argument("--np", type=int, default=1, help="MPI ranks if --mpirun set")
    ap.add_argument("--yrange", default="auto", help="Energy range relative to EF: 'auto' or '-10.9,20.9'")
    ap.add_argument("--alpha", type=float, default=0.7, help="Contrast exponent (default 0.7)")
    ap.add_argument("--dry-run", action="store_true", help="Generate missing input only")
    args = ap.parse_args()

    folder = Path(args.path).expanduser().resolve()
    if not folder.exists():
        print(f"[error] Folder not found: {folder}")
        return 2

    scf_in, band_in = _find_inputs(folder)
    base = _default_base(scf_in)

    scf_txt = _read_text(scf_in)
    prefix = _find_var(scf_txt, "prefix") or base
    outdir = _find_var(scf_txt, "outdir")
    if not outdir:
        print(f"[error] outdir not found in {scf_in.name}. Put outdir='...' in &control.")
        return 2

    kpdos_in = folder / f"{base}.kpdos.in"
    filpdos = f"{prefix}.k"

    if not kpdos_in.exists():
        write_kpdos_in(kpdos_in, prefix=prefix, outdir=outdir, filpdos=filpdos)
        print(f"[ok] Generated {kpdos_in.name} (outdir preserved from {scf_in.name})")
    else:
        print(f"[ok] Found existing {kpdos_in.name}")

    if args.dry_run:
        print("[dry-run] Not running executables.")
        return 0

    def maybe_mpi(exe: str) -> List[str]:
        return [args.mpirun, "-np", str(args.np), exe] if args.mpirun else [exe]

    pw_cmd = maybe_mpi(args.pw)
    projwfc_cmd = maybe_mpi(args.projwfc)

    scf_log = folder / f"{base}.log.scf"
    bands_log = folder / f"{base}.log.bands"
    kpdos_log = folder / f"{base}.log.kpdos"
    gp_log = folder / f"{base}.log.kpdos.plot"
    gp_script = folder / f"{base}.kpdos.gnuplot"

    total_steps = 4

    # Step 1 SCF
    _print_step(1, total_steps, "PW SCF", folder, " ".join(pw_cmd), scf_in, scf_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(pw_cmd + ["-in", scf_in.name], cwd=folder, log=scf_log)
        if rc != 0:
            print(f"[error] SCF failed: {rc}")
            return rc
    else:
        print("[skip] SCF skipped.")

    # Step 2 BANDS
    _print_step(2, total_steps, "PW BANDS (k-path)", folder, " ".join(pw_cmd), band_in, bands_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(pw_cmd + ["-in", band_in.name], cwd=folder, log=bands_log)
        if rc != 0:
            print(f"[error] BANDS failed: {rc}")
            return rc
    else:
        print("[skip] BANDS skipped.")

    # Step 3 kPDOS
    _print_step(3, total_steps, "projwfc.x (kresolveddos / kPDOS)", folder, " ".join(projwfc_cmd), kpdos_in, kpdos_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(projwfc_cmd + ["-in", kpdos_in.name], cwd=folder, log=kpdos_log)
        if rc != 0:
            print(f"[error] projwfc.x failed: {rc}")
            return rc
    else:
        print("[skip] projwfc.x skipped.")

    # EF
    det = detect_fermi(folder, base, scf_log=scf_log)
    if det is not None:
        ef, src = det
        print(f"\nDetected possible Fermi energy EF={ef:.6f} eV from {src}")
        ans = input("Press Enter to accept, or type EF value (eV): ").strip()
        if ans:
            try:
                ef = float(ans)
            except ValueError:
                print("[warn] invalid EF input; keeping detected.")
    else:
        ans = input("Could not detect EF automatically. Enter EF (eV): ").strip()
        try:
            ef = float(ans)
        except ValueError:
            print("[error] invalid EF.")
            return 2

    # locate kpdos outputs
    tot, orb_files = _list_kpdos_files(folder, filpdos)
    if tot is None:
        print(f"[error] Missing total file: {filpdos}.pdos_tot")
        return 2

    xmin, xmax, spin = _k_range_and_spin(tot)
    panels = choose_panels(tot, orb_files)

    # yrange
    if args.yrange.strip().lower() == "auto":
        yr = _auto_yrange_from_tot(tot, ef=ef, margin=0.5)
        print(f"[ok] Auto y-range from {tot.name}: {yr[0]:.3f} .. {yr[1]:.3f} eV (relative to EF)")
    else:
        try:
            y0, y1 = [float(x) for x in args.yrange.split(",")]
            yr = (y0, y1)
        except Exception:
            print("[warn] bad --yrange; using Ni default -10.9,20.9")
            yr = (-10.9, 20.9)

    # xtics: try to build Ni-like xtics for explicit band lists
    xt = _xtics_ni_like(band_in, xmax=xmax)
    if xt:
        print(f"[ok] Using Ni-like xtics from {band_in.name}: {xt}")
    else:
        print("[warn] Could not build labeled xtics; using minimal start/end xtics to avoid clutter.")
        xt = None

    write_gnuplot_kpdos(gp_script, base=base, ef=ef, panels=panels, spin=spin,
                        xmin=xmin, xmax=xmax, yrange=yr, xtics=xt, alpha=args.alpha)
    print(f"[ok] Wrote gnuplot: {gp_script.name}")

    # Step 4 gnuplot
    _print_step(4, total_steps, "gnuplot (kPDOS PNG)", folder, args.gnuplot, gp_script, gp_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        gp = args.gnuplot
        if not Path(gp).exists() and _which(gp) is None:
            print(f"[error] gnuplot not found: {gp}")
            return 2
        rc = _run_and_tee([gp, gp_script.name], cwd=folder, log=gp_log)
        if rc != 0:
            print(f"[error] gnuplot failed: {rc}")
            return rc
        if spin:
            print(f"\n[done] Wrote: {base}.kpdos_up.png and {base}.kpdos_dw.png\n")
        else:
            print(f"\n[done] Wrote: {base}.kpdos.png\n")
    else:
        print("[skip] gnuplot skipped; run later: gnuplot " + gp_script.name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

