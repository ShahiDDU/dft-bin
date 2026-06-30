#!/usr/bin/env python3
"""
qe_fatband_prepare.py

Prepare Quantum ESPRESSO band+projwfc inputs/filenames so the *original*
"band_projection_QE.py" / "band_total_QE.py" scripts from:

  https://github.com/AdityaRoy-1996

can be used *without modifying them*.

What this script does (by default):
  - Creates a new folder (e.g. ./fatband_prep)
  - Copies or symlinks your existing:
        espresso.scf.in   -> scf.in
        espresso.band.in  -> bands.in
    (you can choose any source names)
  - Generates:
        bandsx.in   (for bands.x)   with filband='bands.dat'
        projwfc.in  (for projwfc.x) with filproj='bands'
    using prefix/outdir read from your SCF/BANDS input file.
  - Optionally copies/symlinks your existing outputs to the names expected
    by the original scripts:
        espresso.log.scf     -> scf.out
        espresso.log.band    -> bands.out
        espresso.log.bandsx  -> bandsx.out
        espresso.log.projwfc -> projwfc.out

  - Optionally generates a run script: run_fatband.sh

IMPORTANT:
  The original python code expects:
    scf.out, bands.out, bandsx.out, projwfc.out,
    plus bands.dat.gnu (from bands.x with filband='bands.dat'),
    plus bands.projwfc_* files (from projwfc.x with filproj='bands').

This script does NOT run QE for you unless you choose to run the generated shell script.

No external deps (stdlib only).
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# -------------------------- small helpers --------------------------

def _prompt(msg: str, default: Optional[str] = None) -> str:
    if default is None:
        s = input(msg).strip()
        return s
    s = input(f"{msg} [{default}]: ").strip()
    return s if s else default

def _prompt_yn(msg: str, default: bool = False) -> bool:
    d = "Y/n" if default else "y/N"
    s = input(f"{msg} ({d}): ").strip().lower()
    if not s:
        return default
    return s.startswith("y")

def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _is_probably_number(tok: str) -> bool:
    try:
        float(tok)
        return True
    except Exception:
        return False

def _strip_inline_comment(line: str) -> str:
    # Keep everything before a "!" comment marker.
    # NOTE: For K_POINTS we *want* to preserve "!LABEL" later, so only strip if "!" is not used as label.
    return line.split("!")[0].rstrip()

def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")

def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")

def _copy_or_symlink(src: Path, dst: Path, method: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if method == "symlink":
        try:
            dst.symlink_to(src.resolve())
        except Exception:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)

def _find_first_existing(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


# -------------------------- QE parsing --------------------------

_QE_KEY_RE_CACHE: Dict[str, re.Pattern] = {}

def qe_find_value(text: str, key: str) -> Optional[str]:
    """
    Find a QE namelist-like assignment such as:
        prefix = "espresso"
        outdir = './tmp'
    Returns the raw value string (quotes removed).
    Ignores lines starting with '!' or '#'.
    """
    # Fortran is case-insensitive; QE inputs typically are too.
    # We search line-by-line.
    if key.lower() not in _QE_KEY_RE_CACHE:
        _QE_KEY_RE_CACHE[key.lower()] = re.compile(
            rf"^\s*{re.escape(key)}\s*=\s*(.+?)(?:,?\s*(?:!|#).*)?$",
            re.IGNORECASE,
        )
    pat = _QE_KEY_RE_CACHE[key.lower()]
    for line in text.splitlines():
        st = line.strip()
        if not st or st.startswith("!") or st.startswith("#"):
            continue
        m = pat.match(line)
        if not m:
            continue
        val = m.group(1).strip()
        # remove trailing commas
        if val.endswith(","):
            val = val[:-1].strip()
        # drop quotes
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            val = val[1:-1]
        return val.strip()
    return None

def qe_parse_prefix_outdir(text: str) -> Tuple[Optional[str], Optional[str]]:
    return (qe_find_value(text, "prefix"), qe_find_value(text, "outdir"))

def qe_parse_ibrav(text: str) -> Optional[int]:
    v = qe_find_value(text, "ibrav")
    if v is None:
        return None
    try:
        return int(float(v))
    except Exception:
        return None

@dataclass
class KPointPath:
    header: str              # e.g. 'K_POINTS {tpiba_b}'
    nseg: int
    raw_lines: List[str]     # the N lines after the integer

def qe_extract_kpoints_path(text: str) -> Optional[KPointPath]:
    lines = text.splitlines()
    # locate K_POINTS line
    kidx = None
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("K_POINTS"):
            kidx = i
            break
    if kidx is None:
        return None

    header = lines[kidx].rstrip()
    # next non-empty, non-comment should be integer
    j = kidx + 1
    while j < len(lines) and (not lines[j].strip() or lines[j].lstrip().startswith(("!", "#"))):
        j += 1
    if j >= len(lines):
        return None
    try:
        nseg = int(lines[j].split()[0])
    except Exception:
        return None
    raw = []
    j += 1
    while j < len(lines) and len(raw) < nseg:
        if lines[j].strip() and not lines[j].lstrip().startswith(("#",)):
            raw.append(lines[j].rstrip())
        j += 1
    if len(raw) != nseg:
        # might be a mesh (automatic), not a path
        return None
    return KPointPath(header=header, nseg=nseg, raw_lines=raw)

def qe_rewrite_kpoints_to_numeric_with_labels(
    bands_text: str,
    *,
    bandsx_out_text: Optional[str] = None,
    ibrav: Optional[int] = None,
) -> Tuple[str, bool, str]:
    """
    If K_POINTS is already numeric with '!label', do nothing.
    If it is label-only (e.g. 'gG 16'), try to convert to numeric coords using:
      1) coordinates parsed from bandsx.x output (if provided),
      2) fallback mapping for common cubic ibrav,
      3) if still unknown, keep original (and warn).
    Returns: (new_text, changed?, message)
    """
    kp = qe_extract_kpoints_path(bands_text)
    if kp is None:
        return bands_text, False, "No K_POINTS path found (or not in 'crystal_b/tpiba_b' path mode)."

    # Detect format
    parsed: List[Tuple[Optional[Tuple[float,float,float]], int, Optional[str], str]] = []
    label_only = True
    missing_bang = False

    for line in kp.raw_lines:
        # remove inline comments but keep labels
        tokens = line.split()
        if len(tokens) >= 4 and all(_is_probably_number(t) for t in tokens[:3]) and tokens[3].isdigit():
            label_only = False
            # check for label
            if "!" in line:
                lab = line.split("!",1)[1].strip()
                missing_bang = False
            else:
                lab = None
                missing_bang = True
            parsed.append(((float(tokens[0]), float(tokens[1]), float(tokens[2])), int(tokens[3]), lab, line))
        elif len(tokens) >= 2 and tokens[-1].isdigit():
            # label-only form, like "gG 16"
            lab = tokens[0]
            parsed.append((None, int(tokens[-1]), lab, line))
        else:
            # unknown, bail
            return bands_text, False, "Unsupported K_POINTS line format; left unchanged."

    if not label_only and not missing_bang:
        return bands_text, False, "K_POINTS already numeric and labeled; no change."

    # Build coord mapping if needed
    coords_from_bandsx: List[Tuple[float,float,float]] = []
    if bandsx_out_text:
        for l in bandsx_out_text.splitlines():
            if "high-symmetry point" in l.lower():
                # example: "high-symmetry point: -1.0000 0.0000 0.0000  x coordinate  0.0000"
                nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", l)
                # take first three floats after the colon
                if len(nums) >= 3:
                    try:
                        x,y,z = float(nums[0]), float(nums[1]), float(nums[2])
                        coords_from_bandsx.append((x,y,z))
                    except Exception:
                        pass

    # Fallback cubic mappings for tpiba_b (2pi/a units)
    # Note: This is only used if your K_POINTS uses label-only lines and no bandsx_out coords were found.
    cubic_tpiba_map: Dict[int, Dict[str, Tuple[float,float,float]]] = {
        2: {  # FCC (ibrav=2)
            r"\Gamma": (0.0, 0.0, 0.0),
            "G": (0.0, 0.0, 0.0),
            "GG": (0.0, 0.0, 0.0),
            "gG": (0.0, 0.0, 0.0),
            "X": (0.0, 1.0, 0.0),
            "W": (0.5, 1.0, 0.0),
            "K": (0.75, 0.75, 0.0),
            "L": (0.5, 0.5, 0.5),
            "U": (0.625, 1.0, 0.25),
        },
        # You can add more mappings here if needed.
    }
    lab_to_coord: Dict[str, Tuple[float,float,float]] = {}
    if ibrav in cubic_tpiba_map:
        lab_to_coord = cubic_tpiba_map[ibrav]

    # Now convert into numeric + !label
    new_k_lines: List[str] = []
    msg_parts: List[str] = []
    changed = False

    # If we have bandsx coords, use them in order.
    use_bandsx_coords = len(coords_from_bandsx) == len(parsed) and len(coords_from_bandsx) > 0
    if label_only and bandsx_out_text and not use_bandsx_coords and len(coords_from_bandsx) > 0:
        msg_parts.append(
            f"NOTE: Found {len(coords_from_bandsx)} high-symmetry points in bandsx output, "
            f"but K_POINTS has {len(parsed)} entries; not auto-pairing."
        )

    for i, (coord, npts, lab, raw) in enumerate(parsed):
        if coord is None:
            # label-only case
            if use_bandsx_coords:
                coord = coords_from_bandsx[i]
            elif lab is not None and lab in lab_to_coord:
                coord = lab_to_coord[lab]
            else:
                coord = None

        # normalize label
        if lab is None:
            lab_norm = f"P{i+1}"
        else:
            if lab in ("gG", "G", "Gamma", "GAMMA", "Γ"):
                lab_norm = r"\Gamma"
            else:
                lab_norm = lab
        if coord is None:
            # can't convert; keep original line but ensure it has "!label"
            if "!" not in raw:
                new_k_lines.append(f"{raw} !{lab_norm}")
                changed = True
            else:
                new_k_lines.append(raw)
            continue

        x,y,z = coord
        # Keep a compact format
        new_k_lines.append(f"{x: .6f} {y: .6f} {z: .6f} {npts:d} !{lab_norm}")
        changed = True

    # Replace K_POINTS block in file
    if not changed:
        return bands_text, False, "Could not improve K_POINTS formatting; left unchanged."

    lines = bands_text.splitlines()
    # locate K_POINTS again
    kidx = None
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("K_POINTS"):
            kidx = i
            break
    if kidx is None:
        return bands_text, False, "Internal: K_POINTS not found on rewrite."
    j = kidx + 1
    # skip empties/comments
    while j < len(lines) and (not lines[j].strip() or lines[j].lstrip().startswith(("!", "#"))):
        j += 1
    # j is integer line
    if j >= len(lines):
        return bands_text, False, "Internal: malformed K_POINTS."
    # start of k-lines after j
    kstart = j + 1
    kend = kstart
    # advance kend by nseg lines (counting non-empty lines)
    count = 0
    while kend < len(lines) and count < kp.nseg:
        if lines[kend].strip() and not lines[kend].lstrip().startswith(("#",)):
            count += 1
        kend += 1

    new_lines = []
    new_lines.extend(lines[:kidx])
    new_lines.append(kp.header)
    new_lines.append(str(kp.nseg))
    new_lines.extend(new_k_lines)
    new_lines.extend(lines[kend:])

    msg = "Rewrote K_POINTS to numeric lines with '!labels' for compatibility with original fatband scripts."
    if msg_parts:
        msg += " " + " ".join(msg_parts)
    return "\n".join(new_lines) + ("\n" if bands_text.endswith("\n") else ""), True, msg


# -------------------------- main prep logic --------------------------

@dataclass
class PrepPlan:
    src_dir: Path
    dst_dir: Path
    method: str  # 'copy' or 'symlink'
    scf_in_src: Path
    bands_in_src: Path
    scf_out_src: Optional[Path]
    bands_out_src: Optional[Path]
    bandsx_out_src: Optional[Path]
    projwfc_out_src: Optional[Path]
    prefix: str
    outdir: str
    ibrav: Optional[int]
    filband: str
    filproj: str
    generate_run_sh: bool
    try_fix_kpoints: bool


def build_plan_interactive() -> PrepPlan:
    print("="*78)
    print("QE fatband prep (make filenames/inputs compatible with the ORIGINAL scripts)")
    print("="*78)

    src_dir = Path(_prompt("Source directory (where your espresso.* files are)", ".")).expanduser()
    dst_dir = Path(_prompt("Destination prep directory", "fatband_prep")).expanduser()

    method = _prompt("Copy method: 'copy' or 'symlink'", "copy").strip().lower()
    if method not in ("copy", "symlink"):
        method = "copy"

    scf_in_src = Path(_prompt("SCF input file", "espresso.scf.in")).expanduser()
    bands_in_src = Path(_prompt("BANDS (pw.x) input file", "espresso.band.in")).expanduser()

    # Resolve relative to src_dir if needed
    if not scf_in_src.is_absolute():
        scf_in_src = src_dir / scf_in_src
    if not bands_in_src.is_absolute():
        bands_in_src = src_dir / bands_in_src

    # Optional outputs
    scf_out_src = _find_first_existing([
        src_dir / "espresso.log.scf",
        src_dir / "espresso.scf.out",
        src_dir / "scf.out",
    ])
    bands_out_src = _find_first_existing([
        src_dir / "espresso.log.band",
        src_dir / "espresso.band.out",
        src_dir / "bands.out",
    ])
    bandsx_out_src = _find_first_existing([
        src_dir / "espresso.log.bandsx",
        src_dir / "espresso.bandsx.out",
        src_dir / "bandsx.out",
    ])
    projwfc_out_src = _find_first_existing([
        src_dir / "espresso.log.projwfc",
        src_dir / "espresso.projwfc.out",
        src_dir / "projwfc.out",
    ])

    # Parse prefix/outdir (prefer scf.in, fallback bands.in)
    scf_text = _read_text(scf_in_src) if scf_in_src.exists() else ""
    bands_text = _read_text(bands_in_src) if bands_in_src.exists() else ""
    prefix, outdir = qe_parse_prefix_outdir(scf_text)
    if not prefix or not outdir:
        p2, o2 = qe_parse_prefix_outdir(bands_text)
        prefix = prefix or p2
        outdir = outdir or o2
    if not prefix:
        prefix = _prompt("Could not find 'prefix' in inputs; enter prefix", "espresso")
    if not outdir:
        outdir = _prompt("Could not find 'outdir' in inputs; enter outdir", "./tmpdir")

    ibrav = qe_parse_ibrav(bands_text) or qe_parse_ibrav(scf_text)

    # For original scripts, best is filband='bands.dat' and filproj='bands'
    filband = _prompt("bands.x filband base name (recommended: bands.dat)", "bands.dat")
    filproj = _prompt("projwfc.x filproj base name (recommended: bands)", "bands")

    try_fix_kpoints = _prompt_yn(
        "If needed, rewrite bands.in K_POINTS to numeric lines with '!labels' (for original scripts)?",
        default=True,
    )
    generate_run_sh = _prompt_yn("Generate run_fatband.sh script?", default=True)

    return PrepPlan(
        src_dir=src_dir,
        dst_dir=dst_dir,
        method=method,
        scf_in_src=scf_in_src,
        bands_in_src=bands_in_src,
        scf_out_src=scf_out_src,
        bands_out_src=bands_out_src,
        bandsx_out_src=bandsx_out_src,
        projwfc_out_src=projwfc_out_src,
        prefix=prefix,
        outdir=outdir,
        ibrav=ibrav,
        filband=filband,
        filproj=filproj,
        generate_run_sh=generate_run_sh,
        try_fix_kpoints=try_fix_kpoints,
    )


def print_plan(plan: PrepPlan) -> None:
    print("\nPlanned actions")
    print("-"*78)
    print(f"Source dir : {plan.src_dir}")
    print(f"Dest dir   : {plan.dst_dir}")
    print(f"Method     : {plan.method}")
    print("")
    print("Inputs")
    print(f"  SCF   : {plan.scf_in_src}  ->  {plan.dst_dir/'scf.in'}")
    print(f"  BANDS : {plan.bands_in_src} ->  {plan.dst_dir/'bands.in'}")
    print("")
    print("Generated inputs")
    print(f"  {plan.dst_dir/'bandsx.in'}  (filband='{plan.filband}')")
    print(f"  {plan.dst_dir/'projwfc.in'} (filproj='{plan.filproj}')")
    print("")
    print("Optional output copies/links (if sources exist)")
    print(f"  SCF out    : {plan.scf_out_src} -> {plan.dst_dir/'scf.out'}")
    print(f"  BANDS out  : {plan.bands_out_src} -> {plan.dst_dir/'bands.out'}")
    print(f"  BANDSX out : {plan.bandsx_out_src} -> {plan.dst_dir/'bandsx.out'}")
    print(f"  PROJWFC out: {plan.projwfc_out_src} -> {plan.dst_dir/'projwfc.out'}")
    print("")
    print("QE settings parsed")
    print(f"  prefix = {plan.prefix}")
    print(f"  outdir  = {plan.outdir}")
    print(f"  ibrav   = {plan.ibrav if plan.ibrav is not None else 'N/A'}")
    print("-"*78)


def generate_bandsx_in(prefix: str, outdir: str, filband: str) -> str:
    return (
        "&BANDS\n"
        f"  prefix = '{prefix}'\n"
        f"  outdir = '{outdir}'\n"
        f"  filband = '{filband}'\n"
        "  lsym = .FALSE.\n"
        "/\n"
    )

def generate_projwfc_in(prefix: str, outdir: str, filproj: str) -> str:
    return (
        "&PROJWFC\n"
        f"  prefix = '{prefix}'\n"
        f"  outdir = '{outdir}'\n"
        f"  filproj = '{filproj}'\n"
        "  DeltaE = 0.01\n"
        "/\n"
    )

def generate_run_sh(plan: PrepPlan) -> str:
    return (
        "#!/usr/bin/env bash\n"
        "set -e\n"
        "set -o pipefail\n\n"
        "if [ -f /home/shahi/bin/dft_tools/core_affinity.sh ]; then\n"
        "  source /home/shahi/bin/dft_tools/core_affinity.sh\n"
        "  dft_configure_core_affinity\n"
        "fi\n\n"
        "# Edit these in your shell if needed:\n"
        "#   export NPROCS=4\n"
        "#   export OMP_NUM_THREADS=2\n"
        "#   export QE_LAUNCH=\"mpirun -np 4\"\n"
        "#   export PW=pw.x\n"
        "#   export BANDSX=bands.x\n"
        "#   export PROJWFC=projwfc.x\n\n"
        "NPROCS=${NPROCS:-4}\n"
        "export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}\n"
        "QE_LAUNCH=\"${QE_LAUNCH:-mpirun -np $NPROCS}\"\n"
        "PW=${PW:-pw.x}\n"
        "BANDSX=${BANDSX:-bands.x}\n"
        "PROJWFC=${PROJWFC:-projwfc.x}\n\n"
        "$QE_LAUNCH \"$PW\" -in scf.in 2>&1 | tee scf.out\n"
        "$QE_LAUNCH \"$PW\" -in bands.in 2>&1 | tee bands.out\n"
        "$QE_LAUNCH \"$BANDSX\" -in bandsx.in 2>&1 | tee bandsx.out\n"
        "$QE_LAUNCH \"$PROJWFC\" -in projwfc.in 2>&1 | tee projwfc.out\n\n"
        "# Now run the ORIGINAL python plotting code (place it in this folder or adjust path):\n"
        "#   python3 band_projection_QE.py\n"
        "# or\n"
        "#   python3 band_total_QE.py\n\n"
        "echo \"QE fatband prep run finished. If you ran bands.x and projwfc.x, you should now have:\"\n"
        "echo \"  - bands.dat.gnu (or your filband.gnu)\"\n"
        "echo \"  - bands.projwfc_* (or your filproj.projwfc_*)\"\n"
    )

def execute_plan(plan: PrepPlan) -> None:
    _safe_mkdir(plan.dst_dir)

    # Copy/link SCF input
    if not plan.scf_in_src.exists():
        raise FileNotFoundError(f"SCF input not found: {plan.scf_in_src}")
    _copy_or_symlink(plan.scf_in_src, plan.dst_dir / "scf.in", plan.method)

    # Copy/link BANDS input, optionally rewrite K_POINTS format for compatibility
    if not plan.bands_in_src.exists():
        raise FileNotFoundError(f"BANDS input not found: {plan.bands_in_src}")
    bands_text = _read_text(plan.bands_in_src)

    if plan.try_fix_kpoints:
        bandsx_text = _read_text(plan.bandsx_out_src) if (plan.bandsx_out_src and plan.bandsx_out_src.exists()) else None
        new_bands_text, changed, msg = qe_rewrite_kpoints_to_numeric_with_labels(
            bands_text,
            bandsx_out_text=bandsx_text,
            ibrav=plan.ibrav,
        )
        print(msg)
        if changed:
            _write_text(plan.dst_dir / "bands.in", new_bands_text)
        else:
            _copy_or_symlink(plan.bands_in_src, plan.dst_dir / "bands.in", plan.method)
    else:
        _copy_or_symlink(plan.bands_in_src, plan.dst_dir / "bands.in", plan.method)

    # Generate bandsx.in and projwfc.in
    _write_text(plan.dst_dir / "bandsx.in", generate_bandsx_in(plan.prefix, plan.outdir, plan.filband))
    _write_text(plan.dst_dir / "projwfc.in", generate_projwfc_in(plan.prefix, plan.outdir, plan.filproj))

    # Optional outputs
    if plan.scf_out_src and plan.scf_out_src.exists():
        _copy_or_symlink(plan.scf_out_src, plan.dst_dir / "scf.out", plan.method)
    if plan.bands_out_src and plan.bands_out_src.exists():
        _copy_or_symlink(plan.bands_out_src, plan.dst_dir / "bands.out", plan.method)
    if plan.bandsx_out_src and plan.bandsx_out_src.exists():
        _copy_or_symlink(plan.bandsx_out_src, plan.dst_dir / "bandsx.out", plan.method)
    if plan.projwfc_out_src and plan.projwfc_out_src.exists():
        _copy_or_symlink(plan.projwfc_out_src, plan.dst_dir / "projwfc.out", plan.method)

    # run script
    if plan.generate_run_sh:
        sh_path = plan.dst_dir / "run_fatband.sh"
        _write_text(sh_path, generate_run_sh(plan))
        try:
            sh_path.chmod(0o755)
        except Exception:
            pass

    print("\nDONE.")
    print(f"Prepared folder: {plan.dst_dir}")
    print("Next steps:")
    print("  1) cd into the folder")
    print("  2) Run QE steps (or ./run_fatband.sh)")
    print("  3) Run the ORIGINAL plotting script(s) there.")


def main() -> int:
    plan = build_plan_interactive()
    print_plan(plan)
    if not _prompt_yn("Proceed with these changes?", default=True):
        print("Aborted.")
        return 0
    execute_plan(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
