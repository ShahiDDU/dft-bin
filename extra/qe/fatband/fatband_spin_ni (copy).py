#!/usr/bin/env python3
"""
qe_kpdos_fatband_workflow_ni_style.py

Interactive workflow that reproduces the *run_ni* style (Quantum ESPRESSO PP example)
for a "fatband-like" k-resolved DOS map (kPDOS) using:

  pw.x      (SCF)
  pw.x      (BANDS on k-path)
  projwfc.x (kresolveddos=.true. -> produces <filpdos>.pdos_* files)
  gnuplot   (pm3d map -> PNG)

Key user requirements:
- Works from scratch in a folder containing (at least) espresso.scf.in and espresso.band.in
  (fallback patterns supported, interactive selection if multiple).
- Keeps the SAME outdir=... taken from the SCF input for any generated *.in
- Asks BEFORE running each step (Enter=run, s=skip, q=quit) just like NanoLabo scripts.
- Detects Fermi energy preferably from espresso.dos (or <base>.dos) when present,
  otherwise from SCF output; if still missing, asks user.
- Generates espresso.kpdos.in automatically if missing (using prefix/outdir).
- Generates gnuplot script and plots kPDOS maps (spin up/down if present).

Outputs (for base name "espresso"):
  espresso.log.scf
  espresso.log.bands
  espresso.kpdos.in
  espresso.log.kpdos
  espresso.kpdos.gnuplot
  espresso.kpdos_up.png / espresso.kpdos_dw.png (spin) OR espresso.kpdos.png (non-spin)

Usage:
  python qe_kpdos_fatband_workflow_ni_style.py --path .

MPI:
  python qe_kpdos_fatband_workflow_ni_style.py --path . --mpirun mpirun --np 8

Executables (if not in PATH):
  python qe_kpdos_fatband_workflow_ni_style.py --path . --pw /path/pw.x --projwfc /path/projwfc.x --gnuplot /usr/bin/gnuplot
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


_RE_STR = r"""['"]([^'"]+)['"]"""
_RE_NUM = r"""([-+]?\d+(?:\.\d+)?(?:[eEdD][-+]?\d+)?)"""


def _read_text(p: Path) -> str:
    return p.read_text(errors="ignore")


def _which(exe: str) -> Optional[str]:
    return shutil.which(exe)


def _ask_action() -> str:
    """
    NanoLabo-like prompt: [Enter]=run [s]=skip [q]=quit
    """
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
        if stdin is not None:
            fin = open(stdin, "r", encoding="utf-8", errors="ignore")
        else:
            fin = None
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


def _find_int(text: str, var: str) -> Optional[int]:
    m = re.search(rf"\b{re.escape(var)}\s*=\s*([0-9]+)", text, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _default_base(scf_in: Path) -> str:
    name = scf_in.name
    if name.endswith(".scf.in"):
        return name[:-len(".scf.in")]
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

    # Prefer espresso.* naming
    if (folder / "espresso.scf.in").exists():
        scf_list.append(folder / "espresso.scf.in")
    scf_list += sorted(folder.glob("*.scf.in"))
    scf_list += sorted(folder.glob("*scf*.in"))

    if (folder / "espresso.band.in").exists():
        band_list.append(folder / "espresso.band.in")
    band_list += sorted(folder.glob("*.band.in"))
    band_list += sorted(folder.glob("*band*.in"))

    # unique preserve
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
        raise FileNotFoundError(f"No SCF input found in {folder} (looked for espresso.scf.in / *.scf.in / *scf*.in)")
    if not band_list:
        raise FileNotFoundError(f"No BAND input found in {folder} (looked for espresso.band.in / *.band.in / *band*.in)")

    scf_in = _choose_file("Multiple SCF inputs found:", scf_list)
    band_in = _choose_file("Multiple BAND inputs found:", band_list)
    return scf_in, band_in


def _parse_fermi_from_text(text: str) -> Optional[float]:
    # common forms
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
    Prefer <base>.dos / espresso.dos (as user requested), then scf log.
    """
    candidates = []
    preferred = [folder / f"{base}.dos", folder / "espresso.dos"]
    for p in preferred:
        if p.exists():
            candidates.append(p)
    # other dos-like logs
    candidates += sorted(folder.glob("*dos*"))
    # de-dup
    seen = set()
    uniq = []
    for p in candidates:
        rp = str(p.resolve())
        if rp not in seen and p.is_file():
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
    """
    Create projwfc input for kresolveddos mode.
    Keeps outdir exactly as in scf.in.
    """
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
class PdosPanel:
    title: str
    file: Path


def _list_kpdos_files(folder: Path, filpdos: str) -> Tuple[Optional[Path], List[Path]]:
    """
    filpdos like 'ni.k' -> files:
      ni.k.pdos_tot
      ni.k.pdos_atm#...(orb)
    """
    tot = folder / f"{filpdos}.pdos_tot"
    if not tot.exists():
        # sometimes QE writes without leading dot?
        alt = folder / f"{filpdos}.pdos_tot"
        if alt.exists():
            tot = alt
        else:
            tot = None
    orb_files = sorted(folder.glob(f"{filpdos}.pdos_atm#*"))
    return tot, orb_files


def _parse_orb_from_name(p: Path) -> str:
    # try to get "(s)" / "(p)" / "(d)" / "(f)" in name
    m = re.search(r"\(([^)]+)\)\s*$", p.name)
    if m:
        return m.group(1)
    # fallback: wfc#N(s) pattern
    m = re.search(r"wfc#\d+\(([^)]+)\)", p.name)
    if m:
        return m.group(1)
    return p.name


def _default_panels(tot: Optional[Path], orb_files: List[Path]) -> List[PdosPanel]:
    panels: List[PdosPanel] = []
    if tot is not None:
        panels.append(PdosPanel("Total DOS", tot))

    # pick first s/p/d/f if present
    by_orb = {}
    for f in orb_files:
        orb = _parse_orb_from_name(f)
        by_orb.setdefault(orb, []).append(f)

    def pick(orb: str, title: str) -> None:
        if orb in by_orb and by_orb[orb]:
            panels.append(PdosPanel(title, by_orb[orb][0]))

    pick("s", "s-DOS")
    pick("p", "p-DOS")
    pick("d", "d-DOS")
    pick("f", "f-DOS")

    # keep at most 3 like run_ni: Total + s + d (or p)
    if len(panels) > 3:
        # prefer Total + s + d
        chosen = []
        # total
        for p in panels:
            if p.title.startswith("Total"):
                chosen.append(p)
                break
        # s
        for p in panels:
            if p.title.startswith("s-"):
                chosen.append(p)
                break
        # d else p
        for p in panels:
            if p.title.startswith("d-"):
                chosen.append(p)
                break
        if len(chosen) < 3:
            for p in panels:
                if p.title.startswith("p-"):
                    chosen.append(p)
                    break
        panels = chosen[:3]
    return panels


def choose_panels(tot: Optional[Path], orb_files: List[Path]) -> List[PdosPanel]:
    """
    Let user choose which files to include in the multiplot.
    """
    default = _default_panels(tot, orb_files)
    print("\nDetected kPDOS files:")
    if tot is not None:
        print(f"  [T] {tot.name}")
    for i, f in enumerate(orb_files, 1):
        print(f"  [{i}] {f.name}")

    print("\nDefault panels (Enter to accept):")
    for p in default:
        print(f"   - {p.title}: {p.file.name}")

    ans = input("Press Enter to accept default, or type indices like: T,1,5 (max 5 panels) > ").strip()
    if ans == "":
        return default

    tokens = [t.strip() for t in ans.split(",") if t.strip()]
    panels: List[PdosPanel] = []
    for t in tokens:
        if t.upper() == "T" and tot is not None:
            panels.append(PdosPanel("Total DOS", tot))
        elif t.isdigit():
            k = int(t)
            if 1 <= k <= len(orb_files):
                f = orb_files[k - 1]
                orb = _parse_orb_from_name(f)
                panels.append(PdosPanel(f"{orb}-DOS", f))
    # de-dup by file
    seen = set()
    uniq: List[PdosPanel] = []
    for p in panels:
        rp = str(p.file.resolve())
        if rp not in seen:
            uniq.append(p)
            seen.add(rp)
    return uniq[:5] if uniq else default


def _read_first_data_line(path: Path) -> Optional[List[float]]:
    for line in _read_text(path).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        try:
            return [float(x) for x in parts]
        except Exception:
            continue
    return None


def _k_range_and_spin(tot_file: Path) -> Tuple[int, int, bool]:
    """
    From pdos_tot:
      col1 = k-index (often 1..N)
      col2 = energy (eV)
      col3 = dos_up or dos
      col4 = dos_dw (if spin)
    """
    data = _read_text(tot_file).splitlines()
    xmin = None
    xmax = None
    spin = False
    for line in data:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 4:
            spin = True
        try:
            x = int(float(parts[0]))
        except Exception:
            continue
        if xmin is None or x < xmin:
            xmin = x
        if xmax is None or x > xmax:
            xmax = x
    if xmin is None or xmax is None:
        xmin, xmax = 1, 1
    return xmin, xmax, spin


def _normalize_label(label: str) -> str:
    lab = label.strip()
    if lab in ["G", "Γ", "Gamma", "GAMMA", r"\Gamma", "GM"]:
        return "{/Symbol G}"
    return lab


def _xtics_from_band_in(band_in: Path, xmax: int) -> Optional[str]:
    """
    Best-effort xtics detection:
    1) If K_POINTS {crystal_b} with ! labels -> compute boundary indices.
    2) If explicit K_POINTS list and some lines have ! labels -> use their indices/weights.
    Returns gnuplot tuple string: ("X" 1, "{/Symbol G}" 41, ...)
    """
    lines = _read_text(band_in).splitlines()

    # crystal_b
    for i, line in enumerate(lines):
        if re.match(r"^\s*K_POINTS\b", line, flags=re.IGNORECASE) and "crystal_b" in line.lower():
            # next non-empty has number of points
            j = i + 1
            while j < len(lines) and lines[j].strip() == "":
                j += 1
            if j >= len(lines):
                return None
            try:
                nsp = int(float(lines[j].split()[0]))
            except Exception:
                return None
            spec = []
            for _ in range(nsp):
                j += 1
                if j >= len(lines):
                    break
                raw = lines[j]
                if raw.strip() == "":
                    continue
                label = ""
                if "!" in raw:
                    left, right = raw.split("!", 1)
                    label = _normalize_label(right.strip())
                else:
                    left = raw
                parts = left.split()
                if len(parts) < 4:
                    continue
                try:
                    npts = int(float(parts[3]))
                except Exception:
                    npts = 0
                spec.append((label, npts))
            if len(spec) < 2:
                return None
            # boundaries at 1 + sum(npts_i - 1)
            pos = [1]
            cum = 1
            for seg in range(len(spec) - 1):
                npts = spec[seg][1]
                if npts <= 1:
                    continue
                cum += (npts - 1)
                pos.append(cum)
            # clamp last
            if pos:
                pos[-1] = xmax
            pairs = []
            for (lab, _), p in zip(spec, pos):
                if lab:
                    pairs.append((lab, p))
            if not pairs:
                return None
            return "(" + ",".join([f"\"{lab}\" {p}" for lab, p in pairs]) + ")"

    # explicit list
    # Find K_POINTS block (assume "K_POINTS" followed by N then N lines)
    for i, line in enumerate(lines):
        if re.match(r"^\s*K_POINTS\b", line, flags=re.IGNORECASE):
            j = i + 1
            while j < len(lines) and lines[j].strip() == "":
                j += 1
            if j >= len(lines):
                break
            # if next token is number of kpoints
            try:
                nk = int(float(lines[j].split()[0]))
            except Exception:
                break
            pairs = []
            for n in range(nk):
                j += 1
                if j >= len(lines):
                    break
                raw = lines[j]
                if "!" not in raw:
                    continue
                left, right = raw.split("!", 1)
                lab = _normalize_label(right.strip())
                parts = left.split()
                if len(parts) >= 4:
                    try:
                        # Use the 4th number as x-index if it looks like 1..N, else use (n+1)
                        w = int(float(parts[3]))
                        x = w if 1 <= w <= xmax else (n + 1)
                    except Exception:
                        x = n + 1
                else:
                    x = n + 1
                if lab:
                    pairs.append((lab, x))
            if pairs:
                # de-dup by label keeping first
                seen = set()
                uniq = []
                for lab, x in pairs:
                    if (lab, x) not in seen:
                        uniq.append((lab, x))
                        seen.add((lab, x))
                return "(" + ",".join([f"\"{lab}\" {x}" for lab, x in uniq]) + ")"
            break

    return None


def write_gnuplot_kpdos(script: Path, base: str, ef: float, panels: List[PdosPanel],
                       spin: bool, xmin: int, xmax: int, yrange: Tuple[float, float],
                       xtics: Optional[str], alpha: float = 0.7) -> None:
    ymin, ymax = yrange
    n = max(1, len(panels))

    xt = ""
    if xtics:
        xt = f'unset xtics\nset xtics out nomirror {xtics}\n'
    else:
        xt = 'set xtics out nomirror\n'

    header = f"""# Auto-generated gnuplot for k-resolved DOS (Ni-style)
set term pngcairo size {max(900, 350*n)},{520} enhanced font "Arial,18"
set pm3d
set view 0,0
unset ztics
unset key
unset colorbox

f(z)=z**({alpha})
ef={ef:.6f}

set xlabel "k-path"
set ylabel "E-E_F (eV)"
set yrange [{ymin:.3f}:{ymax:.3f}]
set xrange [{xmin}:{xmax}]
{xt}
"""

    def panel_block(col: int, outpng: str) -> str:
        lines = [f'set output "{outpng}"', f'set multiplot layout 1,{n}']
        for p in panels:
            lines.append(f'set title "{p.title}"')
            # columns: 1 k-index, 2 energy, 3 up/total, 4 down
            lines.append(f'splot "{p.file.name}" u 1:($2-ef):(f(${col})) w pm3d')
        lines.append("unset multiplot")
        return "\n".join(lines) + "\n"

    body = ""
    if spin:
        body += panel_block(3, f"{base}.kpdos_up.png")
        body += "\n"
        body += panel_block(4, f"{base}.kpdos_dw.png")
    else:
        body += panel_block(3, f"{base}.kpdos.png")

    script.write_text(header + "\n" + body)


def main() -> int:
    ap = argparse.ArgumentParser(description="Ni-style kPDOS workflow (fatband-like map) from espresso.scf.in / espresso.band.in")
    ap.add_argument("--path", default=".", help="Working folder (default: .)")
    ap.add_argument("--pw", default="pw.x", help="pw.x executable")
    ap.add_argument("--projwfc", default="projwfc.x", help="projwfc.x executable")
    ap.add_argument("--gnuplot", default="gnuplot", help="gnuplot executable")
    ap.add_argument("--mpirun", default="", help="MPI launcher (e.g. mpirun). If empty, run serial.")
    ap.add_argument("--np", type=int, default=1, help="MPI ranks (only if --mpirun is set)")
    ap.add_argument("--yrange", type=str, default="-11,9", help="Energy range relative to EF, e.g. -11,9")
    ap.add_argument("--alpha", type=float, default=0.7, help="Contrast exponent for pm3d intensity (default 0.7)")
    ap.add_argument("--dry-run", action="store_true", help="Only generate missing input files, do not run executables.")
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
        print(f"[error] Could not find outdir=... in {scf_in.name}. Add outdir in &control.")
        return 2

    # kpdos input name follows naming in your screenshots
    kpdos_in = folder / f"{base}.kpdos.in"
    filpdos = f"{prefix}.k"

    if not kpdos_in.exists():
        write_kpdos_in(kpdos_in, prefix=prefix, outdir=outdir, filpdos=filpdos)
        print(f"[ok] Generated {kpdos_in.name} (outdir preserved from {scf_in.name})")
    else:
        print(f"[ok] Found existing {kpdos_in.name} (will use it)")

    # commands
    def maybe_mpi(exe: str) -> List[str]:
        if args.mpirun:
            return [args.mpirun, "-np", str(args.np), exe]
        return [exe]

    pw_cmd = maybe_mpi(args.pw)
    projwfc_cmd = maybe_mpi(args.projwfc)

    # logs
    scf_log = folder / f"{base}.log.scf"
    bands_log = folder / f"{base}.log.bands"
    kpdos_log = folder / f"{base}.log.kpdos"
    gp_log = folder / f"{base}.log.kpdos.plot"
    gp_script = folder / f"{base}.kpdos.gnuplot"

    total_steps = 4

    if args.dry_run:
        print("[dry-run] Not running executables.")
        return 0

    # Step 1: SCF
    _print_step(1, total_steps, "PW SCF", folder, " ".join(pw_cmd), scf_in, scf_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(pw_cmd + ["-in", scf_in.name], cwd=folder, log=scf_log)
        if rc != 0:
            print(f"[error] SCF failed with exit code {rc}")
            return rc
    else:
        print("[skip] SCF skipped.")

    # Step 2: BANDS
    _print_step(2, total_steps, "PW BANDS (k-path)", folder, " ".join(pw_cmd), band_in, bands_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(pw_cmd + ["-in", band_in.name], cwd=folder, log=bands_log)
        if rc != 0:
            print(f"[error] BANDS failed with exit code {rc}")
            return rc
    else:
        print("[skip] BANDS skipped.")

    # Step 3: projwfc kPDOS
    _print_step(3, total_steps, "projwfc.x (kresolveddos / kPDOS)", folder, " ".join(projwfc_cmd), kpdos_in, kpdos_log)
    act = _ask_action()
    if act == "quit":
        return 0
    if act == "run":
        rc = _run_and_tee(projwfc_cmd + ["-in", kpdos_in.name], cwd=folder, log=kpdos_log)
        if rc != 0:
            print(f"[error] projwfc.x failed with exit code {rc}")
            return rc
    else:
        print("[skip] projwfc.x skipped.")

    # Detect EF (prefer *.dos)
    det = detect_fermi(folder, base, scf_log=scf_log)
    if det is not None:
        ef, src = det
        print(f"\nDetected possible Fermi energy EF={ef:.6f} eV from {src}")
        ans = input("Press Enter to accept, or type EF value (eV): ").strip()
        if ans:
            try:
                ef = float(ans)
            except ValueError:
                print("[warn] invalid input; keeping detected EF.")
    else:
        ans = input("Could not detect EF automatically. Enter EF (eV): ").strip()
        try:
            ef = float(ans)
        except ValueError:
            print("[error] invalid EF.")
            return 2

    # Locate kPDOS files
    tot, orb_files = _list_kpdos_files(folder, filpdos)
    if tot is None:
        print(f"[error] Could not find total file: {filpdos}.pdos_tot")
        print("        Check projwfc.x output and filpdos value in kpdos.in.")
        return 2

    xmin, xmax, spin = _k_range_and_spin(tot)
    panels = choose_panels(tot, orb_files)

    # Plot range
    try:
        y0, y1 = [float(x) for x in args.yrange.split(",")]
    except Exception:
        y0, y1 = -11.0, 9.0

    xtics = _xtics_from_band_in(band_in, xmax=xmax)
    if xtics:
        print("[ok] Built xtics from band input.")
    else:
        print("[warn] Could not build labeled xtics automatically (no ! labels / no crystal_b).")

    # Write gnuplot
    write_gnuplot_kpdos(gp_script, base=base, ef=ef, panels=panels, spin=spin,
                        xmin=xmin, xmax=xmax, yrange=(y0, y1), xtics=xtics, alpha=args.alpha)
    print(f"[ok] Wrote gnuplot script: {gp_script.name}")

    # Step 4: gnuplot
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
            print(f"[error] gnuplot failed with exit code {rc}")
            return rc
        if spin:
            print(f"\n[done] Wrote: {base}.kpdos_up.png and {base}.kpdos_dw.png\n")
        else:
            print(f"\n[done] Wrote: {base}.kpdos.png\n")
    else:
        print("[skip] gnuplot skipped. Run later with:\n  gnuplot " + gp_script.name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

