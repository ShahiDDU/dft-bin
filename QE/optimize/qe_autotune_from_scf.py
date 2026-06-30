#!/usr/bin/env python3
"""
qe_autotune_from_scf.py
======================

A "best-guess" autotuner for Quantum ESPRESSO pw.x parallelization
based on a *single* finished SCF run (input + output/log).

Typical files:
  - espresso.scf.in
  - espresso.log.scf   (stdout of pw.x)

What it does:
  1) Detects hardware (physical cores vs logical CPUs/threads) on Linux (Ubuntu)
  2) Parses QE SCF output for:
      - QE version
      - number of k-points (after symmetry reduction)
      - number of bands (Kohn-Sham states)
      - FFT grid sizes
      - nat, nelec, npw
      - whether ScaLAPACK/ELPA seem available
  3) Parses QE input for:
      - automatic k-mesh (as fallback)
      - whether noncolin / lspinorb (SOC) are set
      - hybrid/exact-exchange hints
  4) Proposes a small ranked list of MPI/OMP + QE runtime flags:
      - pools (-nk / -npool)
      - diagonalization group (-nd / -ndiag)
      - task groups (-nt / -ntg) when pool size exceeds FFT planes
      - band groups (-nb / -nband) when hybrid functionals are detected
  5) Prints and (optionally) writes:
      - qe_autotune_report.txt
      - run_pw_suggestions.sh
      - espresso.scf.soc.patch.in  (SOC patch suggestions; DOES NOT modify your file)

Important:
  - QE performance is system-dependent; this script cannot guarantee the
    optimal setting without benchmarking. It provides "best first tries"
    and a short benchmark plan.

Usage:
  python3 qe_autotune_from_scf.py
  python3 qe_autotune_from_scf.py --in espresso.scf.in --out espresso.log.scf --write

"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# ------------------------- utilities -------------------------

def _run_capture(cmd: Sequence[str]) -> Tuple[int, str, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return int(p.returncode), p.stdout, p.stderr

def _safe_int(x: str) -> Optional[int]:
    try:
        return int(x)
    except Exception:
        return None

def _safe_float(x: str) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None

def divisors(n: int) -> List[int]:
    if n <= 0:
        return []
    ds = []
    r = int(math.isqrt(n))
    for d in range(1, r + 1):
        if n % d == 0:
            ds.append(d)
            if d != n // d:
                ds.append(n // d)
    return sorted(ds)

def best_square_leq(n: int) -> int:
    if n <= 1:
        return 1
    s = int(math.isqrt(n))
    return max(1, s * s)


# ------------------------- hardware detection -------------------------

@dataclass
class HardwareInfo:
    logical_cpus: int
    sockets: Optional[int] = None
    cores_per_socket: Optional[int] = None
    threads_per_core: Optional[int] = None

    @property
    def physical_cores(self) -> int:
        if self.sockets and self.cores_per_socket:
            return int(self.sockets * self.cores_per_socket)
        # fallback: assume no SMT
        return int(self.logical_cpus)

def detect_hardware() -> HardwareInfo:
    """
    Detect cores/threads on Linux via lscpu (preferred).
    """
    # Try JSON output first (newer lscpu)
    for cmd in (["lscpu", "-J"], ["lscpu"]):
        rc, out, err = _run_capture(cmd)
        if rc != 0 or not out.strip():
            continue

        if cmd == ["lscpu", "-J"]:
            try:
                data = json.loads(out)
                # list of dicts with keys: field, data
                info = {row["field"].strip().strip(":"): str(row["data"]).strip() for row in data.get("lscpu", [])}
                logical = _safe_int(info.get("CPU(s)", "")) or os.cpu_count() or 1
                sockets = _safe_int(info.get("Socket(s)", ""))
                coresps = _safe_int(info.get("Core(s) per socket", ""))
                tpc = _safe_int(info.get("Thread(s) per core", ""))
                return HardwareInfo(logical_cpus=logical, sockets=sockets, cores_per_socket=coresps, threads_per_core=tpc)
            except Exception:
                pass

        # text parse fallback
        info: Dict[str, str] = {}
        for line in out.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
        logical = _safe_int(info.get("CPU(s)", "")) or os.cpu_count() or 1
        sockets = _safe_int(info.get("Socket(s)", ""))
        coresps = _safe_int(info.get("Core(s) per socket", ""))
        tpc = _safe_int(info.get("Thread(s) per core", ""))
        return HardwareInfo(logical_cpus=logical, sockets=sockets, cores_per_socket=coresps, threads_per_core=tpc)

    # ultimate fallback
    return HardwareInfo(logical_cpus=os.cpu_count() or 1)


# ------------------------- QE input parsing -------------------------

def strip_inline_comment(line: str) -> str:
    # QE comments use "!" typically. Keep it simple.
    if "!" in line:
        return line.split("!", 1)[0]
    return line

def parse_qe_namelists(text: str) -> Dict[str, Dict[str, str]]:
    """
    Very lightweight namelist parser: captures &CONTROL/&SYSTEM/&ELECTRONS/etc.
    Returns raw string values (still need conversion).
    """
    namelists: Dict[str, Dict[str, str]] = {}
    current: Optional[str] = None
    for raw in text.splitlines():
        line = strip_inline_comment(raw).strip()
        if not line:
            continue
        if line.startswith("&"):
            current = line[1:].strip().upper()
            namelists.setdefault(current, {})
            continue
        if line.startswith("/"):
            current = None
            continue
        if current is None:
            continue
        # allow comma-separated assignments
        parts = [p.strip() for p in line.split(",") if p.strip()]
        for p in parts:
            if "=" not in p:
                continue
            k, v = p.split("=", 1)
            namelists[current][k.strip().lower()] = v.strip()
    return namelists

def parse_qe_kpoints(text: str) -> Dict[str, object]:
    """
    Parse K_POINTS card (very minimal). Returns:
      - kpoints_mode: str
      - kmesh: (nk1,nk2,nk3, s1,s2,s3) for automatic
    """
    lines = [strip_inline_comment(l).rstrip() for l in text.splitlines()]
    for i, l in enumerate(lines):
        if l.strip().upper().startswith("K_POINTS"):
            # K_POINTS {automatic|crystal|...}
            m = re.search(r"K_POINTS\s*[{(]?\s*([A-Za-z_]+)\s*[)}]?", l, re.IGNORECASE)
            mode = (m.group(1).lower() if m else "unknown")
            out: Dict[str, object] = {"kpoints_mode": mode}
            if mode == "automatic":
                # next non-empty line has 6 ints
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines):
                    nums = lines[j].split()
                    if len(nums) >= 6:
                        vals = [int(x) for x in nums[:6]]
                        out["kmesh"] = tuple(vals)  # type: ignore
                        out["kmesh_nkpts_full"] = vals[0] * vals[1] * vals[2]
            return out
    return {"kpoints_mode": "missing"}

def parse_qe_input(path: Path) -> Dict[str, object]:
    txt = path.read_text(errors="ignore")
    nml = parse_qe_namelists(txt)
    kp = parse_qe_kpoints(txt)

    def get_bool(nml_name: str, key: str) -> Optional[bool]:
        v = nml.get(nml_name, {}).get(key, None)
        if v is None:
            return None
        v2 = v.strip().lower().strip(",")
        if v2 in (".true.", "true", "t"):
            return True
        if v2 in (".false.", "false", "f"):
            return False
        return None

    def get_str(nml_name: str, key: str) -> Optional[str]:
        v = nml.get(nml_name, {}).get(key, None)
        if v is None:
            return None
        v2 = v.strip().strip(",")
        # strip quotes
        if (v2.startswith("'") and v2.endswith("'")) or (v2.startswith('"') and v2.endswith('"')):
            v2 = v2[1:-1]
        return v2

    def get_float(nml_name: str, key: str) -> Optional[float]:
        v = nml.get(nml_name, {}).get(key, None)
        if v is None:
            return None
        v2 = v.strip().strip(",")
        return _safe_float(v2.replace("d", "e").replace("D", "e"))

    def get_int(nml_name: str, key: str) -> Optional[int]:
        v = nml.get(nml_name, {}).get(key, None)
        if v is None:
            return None
        v2 = v.strip().strip(",")
        return _safe_int(v2)

    noncolin = get_bool("SYSTEM", "noncolin")
    lspinorb = get_bool("SYSTEM", "lspinorb")

    # hybrid/exx hint
    input_dft = (get_str("SYSTEM", "input_dft") or "").lower()
    exx_fraction = get_float("SYSTEM", "exx_fraction")
    exxdiv_treatment = (get_str("SYSTEM", "exxdiv_treatment") or "").lower()
    is_hybrid = bool(input_dft and input_dft not in ("pbe", "pz", "lda", "pw91", "blyp", "revpbe")) or (exx_fraction is not None and exx_fraction > 0.0) or bool(exxdiv_treatment)

    disk_io = (get_str("CONTROL", "disk_io") or "").lower()

    return {
        "namelists": nml,
        "kpoints": kp,
        "noncolin": noncolin,
        "lspinorb": lspinorb,
        "is_hybrid": is_hybrid,
        "input_dft": input_dft or None,
        "disk_io": disk_io or None,
        "nbnd_in": get_int("SYSTEM", "nbnd"),
        "ecutwfc": get_float("SYSTEM", "ecutwfc"),
        "ecutrho": get_float("SYSTEM", "ecutrho"),
        "prefix": get_str("CONTROL", "prefix"),
        "outdir": get_str("CONTROL", "outdir"),
    }


# ------------------------- QE output parsing -------------------------

@dataclass
class QERunInfo:
    qe_version: Optional[str] = None
    mpi_procs: Optional[int] = None
    nkpts: Optional[int] = None
    nbands: Optional[int] = None
    nat: Optional[int] = None
    ntyp: Optional[int] = None
    nelec: Optional[float] = None
    npw: Optional[int] = None
    fft_grid: Optional[Tuple[int, int, int]] = None
    smooth_fft_grid: Optional[Tuple[int, int, int]] = None
    has_scalapack: Optional[bool] = None
    has_elpa: Optional[bool] = None
    job_done: Optional[bool] = None

def parse_qe_output(path: Path) -> QERunInfo:
    txt = path.read_text(errors="ignore")

    def find_int(patterns: Sequence[str]) -> Optional[int]:
        for pat in patterns:
            m = re.search(pat, txt, re.IGNORECASE | re.MULTILINE)
            if m:
                return _safe_int(m.group(1))
        return None

    def find_float(patterns: Sequence[str]) -> Optional[float]:
        for pat in patterns:
            m = re.search(pat, txt, re.IGNORECASE | re.MULTILINE)
            if m:
                return _safe_float(m.group(1))
        return None

    def find_grid(pats: Sequence[str]) -> Optional[Tuple[int, int, int]]:
        for pat in pats:
            m = re.search(pat, txt, re.IGNORECASE | re.MULTILINE)
            if m:
                return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return None

    ver = None
    mver = re.search(r"Program\s+PWSCF\s+v\.\s*([0-9][0-9A-Za-z\.\-_]+)", txt)
    if mver:
        ver = mver.group(1)

    mpi_procs = find_int([
        r"running on\s+(\d+)\s+processors",
        r"running on\s+(\d+)\s+MPI processes",
        r"Number of MPI processes:\s+(\d+)",
    ])

    nkpts = find_int([
        r"number of k points\s*=\s*(\d+)",
        r"number of k-points\s*=\s*(\d+)",
    ])

    nbands = find_int([
        r"number of Kohn-Sham states\s*=\s*(\d+)",
        r"number of bands\s*=\s*(\d+)",
        r"bands\s*=\s*(\d+)\s*$",
    ])

    nat = find_int([
        r"number of atoms/cell\s*=\s*(\d+)",
        r"number of atoms\s*=\s*(\d+)",
    ])

    ntyp = find_int([
        r"number of atomic types\s*=\s*(\d+)",
    ])

    nelec = find_float([
        r"number of electrons\s*=\s*([0-9\.\-EeDd]+)",
    ])

    npw = find_int([
        r"number of plane waves\s*=\s*(\d+)",
        r"PW\s*\(plane waves\)\s*:\s*(\d+)",
    ])

    fft_grid = find_grid([
        r"FFT grid:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)",
    ])
    smooth_fft_grid = find_grid([
        r"Smooth FFT grid:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)",
    ])

    has_scalapack = None
    if re.search(r"ScaLAPACK", txt, re.IGNORECASE):
        has_scalapack = True
    elif re.search(r"scalapack\s+not\s+available|no\s+scalapack", txt, re.IGNORECASE):
        has_scalapack = False

    has_elpa = None
    if re.search(r"\bELPA\b", txt, re.IGNORECASE):
        has_elpa = True

    job_done = bool(re.search(r"JOB DONE", txt)) or bool(re.search(r"^\s*Total\s+CPU\s+time", txt, re.MULTILINE))

    return QERunInfo(
        qe_version=ver,
        mpi_procs=mpi_procs,
        nkpts=nkpts,
        nbands=nbands,
        nat=nat,
        ntyp=ntyp,
        nelec=nelec,
        npw=npw,
        fft_grid=fft_grid,
        smooth_fft_grid=smooth_fft_grid,
        has_scalapack=has_scalapack,
        has_elpa=has_elpa,
        job_done=job_done,
    )


# ------------------------- suggestion engine -------------------------

@dataclass
class Suggestion:
    mpi_ranks: int
    omp_threads: int
    npool: int
    ndiag: int
    ntg: int
    nband: int
    score: float
    rationale: str

def choose_ntg(nproc_pool: int, nr3: Optional[int], nr3s: Optional[int]) -> int:
    """
    Choose task groups to avoid too many MPI ranks vs FFT planes when possible.
    We prefer ntg=1 unless pool is larger than FFT planes.
    """
    if nproc_pool <= 1:
        return 1
    if nr3 is None and nr3s is None:
        return 1

    # Use the more restrictive plane count if both known
    plane_cap = None
    if nr3 is not None and nr3s is not None:
        plane_cap = min(nr3, nr3s)
    else:
        plane_cap = nr3 if nr3 is not None else nr3s

    if plane_cap is None or plane_cap <= 0:
        return 1

    if nproc_pool <= plane_cap:
        # still consider "ideal" 1/2..1/4 plane cap guideline, but don't overcomplicate
        return 1

    # choose smallest ntg divisor so nproc_pool/ntg <= plane_cap
    ds = [d for d in divisors(nproc_pool) if d >= 1]
    for d in ds:
        if nproc_pool // d <= plane_cap:
            return d
    return ds[-1] if ds else 1

def suggest_configs(hw: HardwareInfo, inp: Dict[str, object], run: QERunInfo, prefer_mpi: bool = True) -> List[Suggestion]:
    """
    Return a ranked list of suggestion configs.
    """
    # Determine nkpts (prefer output, fallback to automatic grid size)
    nkpts = run.nkpts
    if nkpts is None:
        kp = inp.get("kpoints", {})
        nkpts = int(kp.get("kmesh_nkpts_full", 1)) if isinstance(kp, dict) else 1
    nkpts = max(1, int(nkpts))

    # Determine FFT z dims
    nr3 = run.fft_grid[2] if run.fft_grid else None
    nr3s = run.smooth_fft_grid[2] if run.smooth_fft_grid else None

    # Candidate MPI/OMP splits
    phys = hw.physical_cores
    logi = hw.logical_cpus

    # Default: prefer physical cores as MPI ranks
    candidates: List[Tuple[int, int]] = []
    candidates.append((phys, 1))
    # optional hybrid
    if phys % 2 == 0:
        candidates.append((phys // 2, 2))
    if phys % 4 == 0:
        candidates.append((phys // 4, 4))
    # optional SMT (as alternative)
    if logi != phys:
        candidates.append((logi, 1))

    # Deduplicate
    seen = set()
    uniq: List[Tuple[int, int]] = []
    for r, t in candidates:
        if r <= 0 or t <= 0:
            continue
        if (r, t) not in seen:
            seen.add((r, t))
            uniq.append((r, t))
    candidates = uniq

    is_hybrid = bool(inp.get("is_hybrid", False))
    # ScaLAPACK/ELPA detection is not always printed in pw.x output.
    # QE defaults -nd to 1 if ScaLAPACK is not compiled, otherwise to a square <= procs/pool.
    # If we cannot detect it, we still suggest a reasonable square; QE will ignore it if unsupported.
    scalapack_status = run.has_scalapack  # True / False / None

    suggestions: List[Suggestion] = []
    for mpi_ranks, omp_threads in candidates:
        # pools: prefer divisors of both nkpts and mpi_ranks
        pool_cands = [p for p in divisors(min(nkpts, mpi_ranks)) if (nkpts % p == 0 and mpi_ranks % p == 0)]
        if not pool_cands:
            pool_cands = [1]
        # prefer larger npool but not too small pool size
        pool_cands = sorted(pool_cands, reverse=True)

        # take top few pools
        for npool in pool_cands[:5]:
            nproc_pool = mpi_ranks // npool

            # ndiag: square <= nproc_pool if scalapack, else 1
            ndiag = best_square_leq(nproc_pool) if scalapack_status is not False else 1

            # task groups
            ntg = choose_ntg(nproc_pool, nr3, nr3s)

            # band groups: only suggest if hybrid; otherwise 1
            nband = 1
            if is_hybrid and nproc_pool >= 4:
                # choose small divisor 2 or 4 if possible
                for cand in (4, 2):
                    if nproc_pool % cand == 0:
                        nband = cand
                        break

            # scoring heuristic
            score = 0.0
            rationale_parts: List[str] = []

            # prefer physical over logical if SMT
            if mpi_ranks == phys:
                score += 3.0
                rationale_parts.append("uses physical cores (good first try)")
            elif mpi_ranks == logi:
                score += 1.0
                rationale_parts.append("uses SMT/logical CPUs (often slower, but can help in rare cases)")
            else:
                score += 2.0
                rationale_parts.append("hybrid MPI/OMP split")

            # pools scaling: prefer nkpts multiple of npool
            if nkpts % npool == 0:
                score += 2.5
                rationale_parts.append(f"nkpts({nkpts}) multiple of npool({npool}) → good k-point scaling")
            else:
                score -= 1.5
                rationale_parts.append("uneven k-point distribution across pools")

            # avoid too small pools
            if nproc_pool >= 4:
                score += 1.0
            elif nproc_pool == 2:
                score += 0.0
            else:
                score -= 0.5

            # FFT plane caution
            if nr3 is not None and nproc_pool > nr3:
                score -= 2.0
                rationale_parts.append(f"pool size {nproc_pool} > FFT planes nr3={nr3}; task groups recommended")
            if nr3s is not None and nproc_pool > nr3s:
                score -= 1.0
                rationale_parts.append(f"pool size {nproc_pool} > smooth FFT planes nr3s={nr3s}; task groups recommended")

            if ntg > 1:
                score += 0.5
                rationale_parts.append(f"uses task groups ntg={ntg}")

            if ndiag > 1:
                score += 0.5
                if scalapack_status is True:
                    rationale_parts.append(f"uses linear-algebra group ndiag={ndiag} (square ≤ procs/pool)")
                else:
                    rationale_parts.append(f"suggests ndiag={ndiag}; if ScaLAPACK is not compiled QE will ignore it (nd→1)")
            elif scalapack_status is False:
                rationale_parts.append("ScaLAPACK not available → ndiag=1")

            if is_hybrid and nband > 1:
                score += 0.5
                rationale_parts.append(f"hybrid functional detected → band groups nband={nband}")

            # small penalty for very high mpi_ranks when nkpts is tiny
            if nkpts <= 2 and mpi_ranks > phys // 2:
                score -= 0.5
                rationale_parts.append("few k-points; too many MPI ranks may not help")

            suggestions.append(Suggestion(
                mpi_ranks=mpi_ranks,
                omp_threads=omp_threads,
                npool=npool,
                ndiag=ndiag,
                ntg=ntg,
                nband=nband,
                score=score,
                rationale="; ".join(rationale_parts),
            ))

    # sort
    suggestions.sort(key=lambda s: (-s.score, s.mpi_ranks, s.npool))
    # keep unique key configs
    uniq2: List[Suggestion] = []
    seen2 = set()
    for s in suggestions:
        key = (s.mpi_ranks, s.omp_threads, s.npool, s.ndiag, s.ntg, s.nband)
        if key not in seen2:
            seen2.add(key)
            uniq2.append(s)
    return uniq2[:10]


# ------------------------- output formatting -------------------------

def qe_runtime_flags(s: Suggestion, use_long_names: bool = False) -> str:
    """
    Format QE flags. By default, use shorthands (-nk, -nd, -nt, -nb) because
    QE docs explicitly list them as equivalents.
    """
    if use_long_names:
        # QE docs say -npools/-ndiag/-ntg/-nband; keep common singular forms too
        return f"-npool {s.npool} -ndiag {s.ndiag} -ntg {s.ntg} -nband {s.nband}"
    # shorthand form from QE user guide
    return f"-nk {s.npool} -nd {s.ndiag} -nt {s.ntg} -nb {s.nband}"

def mpi_launch_cmd(mpi_ranks: int, exe: str, bind: bool = True) -> str:
    base = f"mpirun -np {mpi_ranks}"
    rankfile = os.environ.get("QE_RANKFILE") or os.environ.get("DFT_RANKFILE")
    if rankfile and Path(rankfile).is_file():
        base += f" --map-by rankfile:file={rankfile}"
    elif bind:
        base += " --bind-to core --map-by core"
    return f"{base} {exe}"

def write_files(report: str, best: Suggestion, in_path: Path, out_path: Path, pw_exe: str, bind: bool = True) -> None:
    Path("qe_autotune_report.txt").write_text(report)

    # run script
    sh_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Autogenerated by qe_autotune_from_scf.py",
        "",
        f"export OMP_NUM_THREADS={best.omp_threads}",
        "export MKL_NUM_THREADS=1",
        "export OPENBLAS_NUM_THREADS=1",
        "export OMP_PROC_BIND=true",
        "export OMP_PLACES=cores",
        "",
        f"CMD=\"{mpi_launch_cmd(best.mpi_ranks, pw_exe, bind=bind)} {qe_runtime_flags(best)} -i {shlex.quote(str(in_path))}\"",
        "echo \"Running: $CMD\"",
        "eval \"$CMD\" > qe_autotuned.log",
        "",
        "echo \"Done. Output: qe_autotuned.log\"",
    ]
    Path("run_pw_suggestions.sh").write_text("\n".join(sh_lines) + "\n")
    os.chmod("run_pw_suggestions.sh", 0o755)

    # SOC patch file (only guidance; not automatically safe for all systems)
    soc_patch = [
        "! --- SOC / noncollinear patch suggestions ---",
        "! Requires fully-relativistic pseudopotentials (with SO).",
        "! Add these in &SYSTEM for SOC runs:",
        "&SYSTEM",
        "  noncolin = .true.,",
        "  lspinorb = .true.,",
        "  ! starting_magnetization(1)=..., etc. if magnetic",
        "/",
        "",
    ]
    Path("espresso.soc.patch.in").write_text("\n".join(soc_patch))


def build_report(hw: HardwareInfo, inp: Dict[str, object], run: QERunInfo, suggestions: List[Suggestion], in_path: Path, out_path: Path, pw_exe: str, bind: bool) -> str:
    lines: List[str] = []
    lines.append("QE AUTOTUNE REPORT (single SCF run)")
    lines.append("=" * 72)
    lines.append("")
    lines.append("1) Hardware detected")
    lines.append("-" * 72)
    lines.append(f"Logical CPUs (threads): {hw.logical_cpus}")
    lines.append(f"Physical cores         : {hw.physical_cores}")
    if hw.sockets is not None:
        lines.append(f"Sockets                : {hw.sockets}")
    if hw.cores_per_socket is not None:
        lines.append(f"Cores per socket       : {hw.cores_per_socket}")
    if hw.threads_per_core is not None:
        lines.append(f"Threads per core (SMT) : {hw.threads_per_core}")
    lines.append("")
    lines.append("2) Parsed SCF run")
    lines.append("-" * 72)
    lines.append(f"Input file : {in_path}")
    lines.append(f"Output log : {out_path}")
    if run.qe_version:
        lines.append(f"QE version: {run.qe_version}")
    if run.job_done is not None:
        lines.append(f"Job finished (heuristic): {run.job_done}")
    if run.mpi_procs:
        lines.append(f"MPI procs used in that run: {run.mpi_procs}")
    if run.nkpts:
        lines.append(f"NKPTS (irreducible k-points): {run.nkpts}")
    else:
        kp = inp.get("kpoints", {})
        if isinstance(kp, dict) and "kmesh_nkpts_full" in kp:
            lines.append(f"NKPTS (from K_POINTS automatic full mesh): {kp['kmesh_nkpts_full']}  (note: QE reduces by symmetry)")
    if run.nbands:
        lines.append(f"NBANDS: {run.nbands}")
    if run.nat:
        lines.append(f"NAT (atoms/cell): {run.nat}")
    if run.nelec is not None:
        lines.append(f"NELEC: {run.nelec}")
    if run.npw:
        lines.append(f"NPW (plane waves): {run.npw}")
    if run.fft_grid:
        lines.append(f"FFT grid (nr1,nr2,nr3): {run.fft_grid}")
    if run.smooth_fft_grid:
        lines.append(f"Smooth FFT grid (nr1s,nr2s,nr3s): {run.smooth_fft_grid}")
    if run.has_scalapack is not None:
        lines.append(f"ScaLAPACK detected: {run.has_scalapack}")
    if run.has_elpa is not None:
        lines.append(f"ELPA detected: {run.has_elpa}")
    lines.append("")
    lines.append("3) Physics mode hints")
    lines.append("-" * 72)
    lines.append(f"noncolin (input): {inp.get('noncolin')}")
    lines.append(f"lspinorb (input): {inp.get('lspinorb')}")
    lines.append(f"hybrid/exact-exchange detected: {inp.get('is_hybrid')}  (input_dft={inp.get('input_dft')})")
    if inp.get("disk_io"):
        lines.append(f"disk_io (CONTROL): {inp.get('disk_io')}")
    lines.append("")

    lines.append("4) Recommended first benchmark set (ranked)")
    lines.append("-" * 72)
    if not suggestions:
        lines.append("No suggestions could be generated (missing NKPTS?).")
        return "\n".join(lines) + "\n"

    for i, s in enumerate(suggestions[:6], 1):
        lines.append(f"{i}) MPI={s.mpi_ranks}, OMP={s.omp_threads}, pools={s.npool}, ndiag={s.ndiag}, ntg={s.ntg}, nband={s.nband}  (score={s.score:.2f})")
        lines.append(f"   rationale: {s.rationale}")
        cmd = f"{mpi_launch_cmd(s.mpi_ranks, pw_exe, bind=bind)} {qe_runtime_flags(s)} -i {shlex.quote(str(in_path))}"
        lines.append(f"   cmd: {cmd} > scf_run_{i}.log")
    lines.append("")

    best = suggestions[0]
    lines.append("5) Best-guess (use this first)")
    lines.append("-" * 72)
    lines.append(f"Best: MPI={best.mpi_ranks}, OMP={best.omp_threads}, pools={best.npool}, ndiag={best.ndiag}, ntg={best.ntg}, nband={best.nband}")
    lines.append("")
    lines.append("Environment:")
    lines.append(f"  export OMP_NUM_THREADS={best.omp_threads}")
    lines.append("  export MKL_NUM_THREADS=1")
    lines.append("  export OPENBLAS_NUM_THREADS=1")
    lines.append("  export OMP_PROC_BIND=true")
    lines.append("  export OMP_PLACES=cores")
    lines.append("")
    lines.append("Command:")
    lines.append(f"  {mpi_launch_cmd(best.mpi_ranks, pw_exe, bind=bind)} {qe_runtime_flags(best)} -i {in_path} > qe_autotuned.log")
    lines.append("")

    # SOC notes
    lines.append("6) SOC / noncollinear note")
    lines.append("-" * 72)
    lines.append("QE SOC typically requires &SYSTEM: noncolin=.true., lspinorb=.true. and fully-relativistic pseudopotentials.")
    lines.append("This script writes 'espresso.soc.patch.in' as a reminder (it does NOT edit your input automatically).")
    lines.append("")

    # micro-benchmark plan
    lines.append("7) How to confirm the fastest choice (recommended)")
    lines.append("-" * 72)
    lines.append("Run 2-3 of the candidate commands for just a few SCF iterations (small electron_maxstep) and compare wall time per iteration.")
    lines.append("If NKPTS is large, pools often dominate; if NKPTS is 1, try more focus on -nd (ScaLAPACK) and -nt (task groups).")
    lines.append("")

    return "\n".join(lines) + "\n"


# ------------------------- CLI -------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="espresso.scf.in", help="QE SCF input file (default: espresso.scf.in)")
    ap.add_argument("--out", dest="out", default="espresso.log.scf", help="QE SCF output log (default: espresso.log.scf)")
    ap.add_argument("--pw", dest="pw", default="pw.x", help="pw.x executable name/path (default: pw.x)")
    ap.add_argument("--no-bind", action="store_true", help="Do not add OpenMPI bind flags (--bind-to core --map-by core)")
    ap.add_argument("--write", action="store_true", help="Write qe_autotune_report.txt + run script + SOC patch")
    ap.add_argument("--json", action="store_true", help="Also write qe_autotune_report.json")
    args = ap.parse_args()

    in_path = Path(args.inp)
    out_path = Path(args.out)

    if not in_path.exists():
        print(f"ERROR: input file not found: {in_path}", file=sys.stderr)
        return 2
    if not out_path.exists():
        print(f"ERROR: output file not found: {out_path}", file=sys.stderr)
        return 2

    hw = detect_hardware()
    inp = parse_qe_input(in_path)
    run = parse_qe_output(out_path)

    bind = not args.no_bind
    suggestions = suggest_configs(hw, inp, run)

    report = build_report(hw, inp, run, suggestions, in_path, out_path, args.pw, bind)

    print(report)

    if args.write:
        if suggestions:
            write_files(report, suggestions[0], in_path, out_path, args.pw, bind=bind)
            print("Wrote:")
            print("  - qe_autotune_report.txt")
            print("  - run_pw_suggestions.sh")
            print("  - espresso.soc.patch.in")
        else:
            Path("qe_autotune_report.txt").write_text(report)
            print("Wrote qe_autotune_report.txt (no runnable suggestion found).")

    if args.json:
        data = {
            "hardware": asdict(hw),
            "input_summary": {k: v for k, v in inp.items() if k != "namelists"},
            "run_info": asdict(run),
            "suggestions": [asdict(s) for s in suggestions],
        }
        Path("qe_autotune_report.json").write_text(json.dumps(data, indent=2))
        print("Wrote qe_autotune_report.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
