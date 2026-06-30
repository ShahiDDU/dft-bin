#!/usr/bin/env python3
"""
vasp_autotune_from_scf.py
========================

Goal
----
From ONE completed VASP SCF run (INCAR + OUTCAR + optional IBZKPT/KPOINTS/POTCAR),
produce *practical* recommendations for:
  - how many MPI ranks and OpenMP threads to use on THIS machine (Ubuntu)
  - VASP parallelization knobs in INCAR: KPAR, NCORE, NSIM, LPLANE, etc.
  - separate INCAR "patch blocks" for Non-SOC and SOC runs
  - example mpirun/srun commands to launch vasp_std/vasp_gam/vasp_ncl

Important honesty
-----------------
There is no universally "best" setting from a single run because performance depends
on:
  * k-point count, bands, plane waves, diagonalizer, FFT layout, memory bandwidth,
  * MPI library + CPU topology + VASP build options.
So this script outputs:
  * a best-guess configuration,
  * and a small ranked list of candidate configurations you can benchmark quickly.

It does NOT modify your INCAR/OUTCAR unless you pass --write.

Usage
-----
  python3 vasp_autotune_from_scf.py --dir /path/to/run
or simply in a VASP run folder:
  python3 vasp_autotune_from_scf.py

Outputs
-------
- Printed report to stdout.
- If --write is set:
  - INCAR.autotune.nonSOC
  - INCAR.autotune.SOC
  - run_suggestions.sh

Works with:
- VASP 5/6 style OUTCAR
- Ubuntu (uses lscpu if available; falls back to /proc/cpuinfo)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ----------------------------- Utilities -----------------------------

def _run_capture(cmd: Sequence[str]) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return int(p.returncode), p.stdout, p.stderr
    except FileNotFoundError:
        return 127, "", f"Command not found: {cmd[0]}"


def _which(cmd: str) -> Optional[str]:
    return shutil.which(cmd)


def _safe_int(s: str) -> Optional[int]:
    try:
        return int(s)
    except Exception:
        return None


def _safe_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except Exception:
        return None


def _strip_inline_comment(line: str) -> str:
    # VASP uses '!' heavily; also allow '#'
    for sep in ("!", "#"):
        if sep in line:
            line = line.split(sep, 1)[0]
    return line.strip()


def _parse_bool(v: str) -> Optional[bool]:
    t = v.strip().upper()
    if t in {".TRUE.", "TRUE", "T", "YES", "Y"}:
        return True
    if t in {".FALSE.", "FALSE", "F", "NO", "N"}:
        return False
    return None


def _parse_scalar(v: str) -> Any:
    b = _parse_bool(v)
    if b is not None:
        return b
    # int?
    if re.fullmatch(r"[+-]?\d+", v.strip()):
        return int(v.strip())
    # float? (E or D)
    vv = v.strip().replace("D", "E").replace("d", "e")
    if re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", vv):
        return float(vv)
    return v.strip()


def _format_incar_value(val: Any) -> str:
    if isinstance(val, bool):
        return ".TRUE." if val else ".FALSE."
    if isinstance(val, (int, float)):
        # keep floats compact
        return f"{val}"
    return str(val)


def divisors(n: int) -> List[int]:
    if n <= 0:
        return []
    ds = set()
    for i in range(1, int(math.sqrt(n)) + 1):
        if n % i == 0:
            ds.add(i)
            ds.add(n // i)
    return sorted(ds)


# ----------------------------- Hardware detection -----------------------------

@dataclass
class Hardware:
    logical_cpus: int
    physical_cores: int
    sockets: int
    cores_per_socket: int
    threads_per_core: int
    numa_nodes: Optional[int] = None

    @property
    def hyperthreading(self) -> bool:
        return self.threads_per_core > 1


def detect_hardware() -> Hardware:
    """
    Prefer `lscpu -J` JSON output. Fall back to text parsing. Finally /proc/cpuinfo.
    """
    # Try lscpu -J
    rc, out, err = _run_capture(["lscpu", "-J"])
    if rc == 0 and out.strip().startswith("{"):
        try:
            data = json.loads(out)
            fields = {item["field"].strip(): item["data"].strip() for item in data.get("lscpu", [])}
            logical = int(fields.get("CPU(s):", os.cpu_count() or 1))
            tpc = int(fields.get("Thread(s) per core:", "1"))
            cps = int(fields.get("Core(s) per socket:", "1"))
            sockets = int(fields.get("Socket(s):", "1"))
            numa = _safe_int(fields.get("NUMA node(s):", "")) if "NUMA node(s):" in fields else None
            physical = max(1, cps * sockets)
            return Hardware(
                logical_cpus=logical,
                physical_cores=physical,
                sockets=sockets,
                cores_per_socket=cps,
                threads_per_core=tpc,
                numa_nodes=numa,
            )
        except Exception:
            pass

    # Try plain lscpu
    rc, out, err = _run_capture(["lscpu"])
    if rc == 0 and out:
        def get_int(key: str, default: int) -> int:
            for line in out.splitlines():
                if line.lower().startswith(key.lower()):
                    parts = line.split(":", 1)
                    if len(parts) == 2:
                        v = _safe_int(parts[1].strip())
                        if v is not None:
                            return v
            return default

        logical = get_int("CPU(s)", os.cpu_count() or 1)
        tpc = get_int("Thread(s) per core", 1)
        cps = get_int("Core(s) per socket", 1)
        sockets = get_int("Socket(s)", 1)
        numa = None
        for line in out.splitlines():
            if line.lower().startswith("numa node(s)"):
                numa = _safe_int(line.split(":", 1)[1].strip())
                break
        physical = max(1, cps * sockets)
        return Hardware(
            logical_cpus=logical,
            physical_cores=physical,
            sockets=sockets,
            cores_per_socket=cps,
            threads_per_core=tpc,
            numa_nodes=numa,
        )

    # Fallback /proc/cpuinfo
    logical = os.cpu_count() or 1
    # crude physical estimation: count unique (physical id, core id)
    phys_ids = set()
    cur_phys = None
    cur_core = None
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    if cur_phys is not None and cur_core is not None:
                        phys_ids.add((cur_phys, cur_core))
                    cur_phys = None
                    cur_core = None
                    continue
                if line.lower().startswith("physical id"):
                    cur_phys = _safe_int(line.split(":", 1)[1].strip())
                elif line.lower().startswith("core id"):
                    cur_core = _safe_int(line.split(":", 1)[1].strip())
        if cur_phys is not None and cur_core is not None:
            phys_ids.add((cur_phys, cur_core))
    except Exception:
        phys_ids = set()

    physical = len(phys_ids) if phys_ids else max(1, logical // 2)
    # threads/core guess
    tpc = max(1, logical // physical)
    return Hardware(
        logical_cpus=logical,
        physical_cores=physical,
        sockets=1,
        cores_per_socket=physical,
        threads_per_core=tpc,
        numa_nodes=None,
    )


# ----------------------------- VASP parsing -----------------------------

@dataclass
class VaspRunInfo:
    incar: Dict[str, Any]
    nkpts: Optional[int]
    nbands: Optional[int]
    nions: Optional[int]
    nplwv: Optional[int]
    encut: Optional[float]
    is_soc: bool
    is_ncl: bool
    is_hybrid: bool
    is_gamma_only: bool
    current_kpar: Optional[int]
    current_ncore: Optional[int]
    current_nsim: Optional[int]
    run_mpi_ranks: Optional[int]
    run_omp_threads: Optional[int]
    loop_real_times: List[float]
    elements_valence_lmaxmix_hint: Optional[int]


def parse_incar(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    d: Dict[str, Any] = {}
    for raw in path.read_text(errors="ignore").splitlines():
        line = _strip_inline_comment(raw)
        if not line:
            continue
        # allow multiple assignments separated by ';'
        parts = [p.strip() for p in line.split(";") if p.strip()]
        for part in parts:
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            key = k.strip().upper()
            val = _parse_scalar(v.strip())
            d[key] = val
    return d


def parse_ibzkpt_nkpts(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    lines = [l.strip() for l in path.read_text(errors="ignore").splitlines() if l.strip()]
    if len(lines) < 2:
        return None
    return _safe_int(lines[1])


def parse_kpoints_gamma_only(path: Path) -> Optional[bool]:
    if not path.exists():
        return None
    lines = [l.strip() for l in path.read_text(errors="ignore").splitlines()]
    if len(lines) < 4:
        return None
    # If the second line is "0", it's automatic mesh
    n = _safe_int(lines[1].split()[0]) if lines[1].split() else None
    if n is None:
        return None
    mode = lines[2].strip().lower() if len(lines) >= 3 else ""
    if n == 1:
        # explicit single k-point; if it's 0 0 0 likely gamma
        if len(lines) >= 4:
            kp = lines[3].split()
            if len(kp) >= 3:
                try:
                    x, y, z = float(kp[0]), float(kp[1]), float(kp[2])
                    return abs(x) < 1e-12 and abs(y) < 1e-12 and abs(z) < 1e-12
                except Exception:
                    pass
        return None
    # automatic mesh: mode can be Gamma or Monkhorst-Pack
    if n == 0 and mode.startswith("g"):
        return False  # Gamma-centered mesh != gamma-only
    return None


def parse_potcar_lmaxmix_hint(path: Path) -> Optional[int]:
    """
    Heuristic: derive recommended LMAXMIX:
      - if any dataset valence string includes 'f' -> 6
      - else if includes 'd' -> 4
      - else -> 2
    We scan VRHFIN lines like "VRHFIN =Fe: d7s1"
    """
    if not path.exists():
        return None
    text = path.read_text(errors="ignore")
    lmax = 2
    for m in re.finditer(r"VRHFIN\s*=\s*[^:]+:\s*([^\n\r]+)", text):
        val = m.group(1).strip().lower()
        if "f" in val:
            lmax = max(lmax, 6)
        elif "d" in val:
            lmax = max(lmax, 4)
    return lmax


def parse_outcar(path: Path) -> Dict[str, Any]:
    """
    Extract key scalars from OUTCAR:
    NKPTS, NBANDS, NIONS, NPLWV, MPI ranks, OMP threads, LOOP times, SOC flags.
    """
    info: Dict[str, Any] = {
        "NKPTS": None,
        "NBANDS": None,
        "NIONS": None,
        "NPLWV": None,
        "MPI_RANKS": None,
        "OMP_THREADS": None,
        "LOOP_REAL_TIMES": [],
        "LSORBIT": None,
        "LNONCOLLINEAR": None,
        "LHFCALC": None,
    }
    if not path.exists():
        return info

    nkpts_re = re.compile(r"\bNKPTS\s*=\s*(\d+)")
    nbands_re = re.compile(r"\bNBANDS\s*=\s*(\d+)")
    nions_re = re.compile(r"\bNIONS\s*=\s*(\d+)")
    nplwv_re = re.compile(r"\bNPLWV\s*=\s*(\d+)")
    # VASP header variants:
    mpi1_re = re.compile(r"running on\s+(\d+)\s+total\s+cores", re.IGNORECASE)
    mpi2_re = re.compile(r"executing on\s+(\d+)\s+total\s+cores", re.IGNORECASE)
    mpi3_re = re.compile(r"\b(\d+)\s+MPI\s+ranks\b", re.IGNORECASE)
    omp_re = re.compile(r"OMP_NUM_THREADS\s*=\s*(\d+)")
    loop_re = re.compile(r"LOOP:\s+cpu time\s+([0-9.]+)\s+real time\s+([0-9.]+)", re.IGNORECASE)

    # INCAR-like echoes in OUTCAR
    def find_echo_bool(line: str, key: str) -> Optional[bool]:
        if key not in line.upper():
            return None
        m = re.search(rf"\b{re.escape(key)}\s*=\s*([TF])", line.upper())
        if m:
            return True if m.group(1) == "T" else False
        m = re.search(rf"\b{re.escape(key)}\s*=\s*(\.TRUE\.|\.FALSE\.)", line.upper())
        if m:
            return True if "TRUE" in m.group(1) else False
        return None

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if info["NKPTS"] is None:
                m = nkpts_re.search(line)
                if m:
                    info["NKPTS"] = int(m.group(1))
            if info["NBANDS"] is None:
                m = nbands_re.search(line)
                if m:
                    info["NBANDS"] = int(m.group(1))
            if info["NIONS"] is None:
                m = nions_re.search(line)
                if m:
                    info["NIONS"] = int(m.group(1))
            if info["NPLWV"] is None:
                m = nplwv_re.search(line)
                if m:
                    info["NPLWV"] = int(m.group(1))

            if info["MPI_RANKS"] is None:
                for rr in (mpi1_re, mpi2_re, mpi3_re):
                    m = rr.search(line)
                    if m:
                        info["MPI_RANKS"] = int(m.group(1))
                        break

            if info["OMP_THREADS"] is None:
                m = omp_re.search(line)
                if m:
                    info["OMP_THREADS"] = int(m.group(1))

            m = loop_re.search(line)
            if m:
                rt = _safe_float(m.group(2))
                if rt is not None:
                    info["LOOP_REAL_TIMES"].append(rt)

            if info["LSORBIT"] is None:
                b = find_echo_bool(line, "LSORBIT")
                if b is not None:
                    info["LSORBIT"] = b
            if info["LNONCOLLINEAR"] is None:
                b = find_echo_bool(line, "LNONCOLLINEAR")
                if b is not None:
                    info["LNONCOLLINEAR"] = b
            if info["LHFCALC"] is None:
                b = find_echo_bool(line, "LHFCALC")
                if b is not None:
                    info["LHFCALC"] = b

    return info


def build_vasp_runinfo(run_dir: Path) -> VaspRunInfo:
    incar_path = run_dir / "INCAR"
    outcar_path = run_dir / "OUTCAR"
    ibzkpt_path = run_dir / "IBZKPT"
    kpoints_path = run_dir / "KPOINTS"
    potcar_path = run_dir / "POTCAR"

    incar = parse_incar(incar_path)
    out = parse_outcar(outcar_path)
    nkpts = parse_ibzkpt_nkpts(ibzkpt_path) or out.get("NKPTS")
    nbands = out.get("NBANDS")
    nions = out.get("NIONS")
    nplwv = out.get("NPLWV")
    encut = incar.get("ENCUT") if isinstance(incar.get("ENCUT"), (int, float)) else None

    # SOC detection: from INCAR (preferred) else OUTCAR echo
    lsorbit = incar.get("LSORBIT")
    if isinstance(lsorbit, str):
        lsorbit = _parse_bool(lsorbit) or False
    if not isinstance(lsorbit, bool):
        lsorbit = out.get("LSORBIT") if isinstance(out.get("LSORBIT"), bool) else False

    lncl = incar.get("LNONCOLLINEAR")
    if isinstance(lncl, str):
        lncl = _parse_bool(lncl) or False
    if not isinstance(lncl, bool):
        lncl = out.get("LNONCOLLINEAR") if isinstance(out.get("LNONCOLLINEAR"), bool) else False

    is_hybrid = bool(incar.get("LHFCALC") is True or out.get("LHFCALC") is True)

    # gamma-only detection (best effort)
    is_gamma_only = False
    kp_gamma = parse_kpoints_gamma_only(kpoints_path)
    if kp_gamma is True:
        is_gamma_only = True
    if nkpts == 1:
        # could still be a gamma-centered mesh; keep false unless explicit
        is_gamma_only = is_gamma_only or False

    # current parallelization knobs from INCAR (if any)
    current_kpar = incar.get("KPAR") if isinstance(incar.get("KPAR"), int) else None
    current_ncore = incar.get("NCORE") if isinstance(incar.get("NCORE"), int) else None
    current_nsim = incar.get("NSIM") if isinstance(incar.get("NSIM"), int) else None

    lmaxmix_hint = parse_potcar_lmaxmix_hint(potcar_path)

    return VaspRunInfo(
        incar=incar,
        nkpts=nkpts,
        nbands=nbands,
        nions=nions,
        nplwv=nplwv,
        encut=encut,
        is_soc=bool(lsorbit),
        is_ncl=bool(lncl) or bool(lsorbit),
        is_hybrid=is_hybrid,
        is_gamma_only=is_gamma_only,
        current_kpar=current_kpar,
        current_ncore=current_ncore,
        current_nsim=current_nsim,
        run_mpi_ranks=out.get("MPI_RANKS"),
        run_omp_threads=out.get("OMP_THREADS"),
        loop_real_times=out.get("LOOP_REAL_TIMES") or [],
        elements_valence_lmaxmix_hint=lmaxmix_hint,
    )


# ----------------------------- Heuristics for VASP tuning -----------------------------

@dataclass
class VaspConfigSuggestion:
    mpi_ranks: int
    omp_threads: int
    kpar: int
    ncore: int
    nsim: int
    lplane: Optional[bool]
    score: float
    rationale: str


def score_vasp_config(
    *,
    mpi_ranks: int,
    omp_threads: int,
    nkpts: int,
    nbands: int,
    kpar: int,
    ncore: int,
) -> Tuple[float, str]:
    """
    Pure heuristic score. Higher is better.
    The intent: pick a small list of plausible configs.

    We favor:
      - KPAR dividing NKPTS
      - NCORE dividing ranks_per_k
      - NPAR = ranks_per_k / NCORE in a modest range (2..8)
      - enough bands per NPAR group (>= ~8)
      - NCORE values commonly good (4,6,7,8)
    """
    if nkpts <= 0 or nbands <= 0:
        return 0.0, "missing nkpts/nbands"

    if mpi_ranks <= 0 or omp_threads <= 0:
        return 0.0, "invalid mpi/omp"

    if mpi_ranks % kpar != 0:
        return 0.0, "mpi_ranks not divisible by KPAR"
    if nkpts % kpar != 0:
        return 0.0, "KPAR not dividing NKPTS"

    ranks_per_k = mpi_ranks // kpar
    if ranks_per_k % ncore != 0:
        return 0.0, "ranks_per_k not divisible by NCORE"

    npar = ranks_per_k // ncore
    # bands per group (very rough)
    bpg = nbands / max(1, npar)

    score = 100.0
    rationale = []

    # prefer npar 2..8
    if 2 <= npar <= 8:
        score += 40.0
        rationale.append(f"NPAR≈{npar} in [2..8]")
    else:
        score -= 10.0 * abs(npar - 5)
        rationale.append(f"NPAR={npar} (outside ideal)")

    # prefer bpg >= 8
    if bpg >= 12:
        score += 20.0
        rationale.append(f"bands/group≈{bpg:.1f} (good)")
    elif bpg >= 8:
        score += 10.0
        rationale.append(f"bands/group≈{bpg:.1f} (ok)")
    else:
        score -= 30.0
        rationale.append(f"bands/group≈{bpg:.1f} (too small)")

    # prefer NCORE typical
    if ncore in {4, 6, 7, 8}:
        score += 15.0
        rationale.append("NCORE common-good")
    elif ncore in {2, 5, 10, 12, 14}:
        score += 5.0
    else:
        score -= 5.0

    # avoid huge KPAR (memory duplication)
    if kpar >= 8:
        score -= 10.0
        rationale.append("high KPAR (memory risk)")
    elif kpar >= 4:
        score -= 2.0

    # mild preference for mpi_ranks = physical cores (but we don't know that here)
    # no penalty.

    return score, "; ".join(rationale)


def propose_vasp_configs(hw: Hardware, run: VaspRunInfo) -> List[VaspConfigSuggestion]:
    nkpts = run.nkpts or 1
    nbands = run.nbands or 0

    # Candidate (mpi_ranks, omp_threads) scenarios:
    scenarios: List[Tuple[int, int, str]] = []

    # Scenario A: MPI-only on physical cores
    scenarios.append((hw.physical_cores, 1, "MPI-only on physical cores (default)"))

    # Scenario B: Hybrid 2 threads if HT is available (still uses physical cores)
    if hw.physical_cores >= 2:
        scenarios.append((max(1, hw.physical_cores // 2), 2, "Hybrid: 2 OpenMP threads (MPI ranks halved)"))

    # Scenario C: Use all logical CPUs as MPI ranks (SMT)
    if hw.logical_cpus > hw.physical_cores:
        scenarios.append((hw.logical_cpus, 1, "MPI-only using SMT threads (often not best, but sometimes OK)"))

    suggestions: List[VaspConfigSuggestion] = []

    # Determine KPAR candidates
    kpar_candidates = divisors(nkpts)
    # cap KPAR to avoid crazy memory duplication
    kpar_candidates = [k for k in kpar_candidates if k <= min(nkpts, 8)]

    # if gamma-only: no kpoint parallelization
    if run.is_gamma_only or nkpts == 1:
        kpar_candidates = [1]

    for mpi_ranks, omp_threads, scenario_note in scenarios:
        # If user has a small system (few bands), too many ranks can be wasteful.
        # Very rough: don't propose mpi_ranks > 4*nbands
        if nbands > 0 and mpi_ranks > 4 * nbands:
            mpi_ranks_eff = max(1, 4 * nbands)
            # round down to divisor of original mpi_ranks to keep mapping simpler
            for d in sorted(divisors(mpi_ranks), reverse=True):
                if d <= mpi_ranks_eff:
                    mpi_ranks_eff = d
                    break
            mpi_ranks = mpi_ranks_eff

        for kpar in kpar_candidates:
            if mpi_ranks % kpar != 0:
                continue
            ranks_per_k = mpi_ranks // kpar
            # Candidate NCORE divisors (common + all divisors)
            common = [1, 2, 4, 5, 6, 7, 8, 10, 12, 14, 16]
            cand_ncore = sorted({d for d in divisors(ranks_per_k) if d in common and d <= ranks_per_k})
            if not cand_ncore:
                cand_ncore = divisors(ranks_per_k)
            # pick nsim heuristic
            nsim = 4
            if nbands >= 128:
                nsim = 8

            for ncore in cand_ncore:
                if ncore == 0:
                    continue
                sc, reason = score_vasp_config(
                    mpi_ranks=mpi_ranks,
                    omp_threads=omp_threads,
                    nkpts=nkpts,
                    nbands=max(1, nbands),
                    kpar=kpar,
                    ncore=ncore,
                )
                if sc <= 0:
                    continue
                rationale = f"{scenario_note}; {reason}"
                suggestions.append(
                    VaspConfigSuggestion(
                        mpi_ranks=mpi_ranks,
                        omp_threads=omp_threads,
                        kpar=kpar,
                        ncore=ncore,
                        nsim=nsim,
                        lplane=None,
                        score=sc,
                        rationale=rationale,
                    )
                )

    # LPLANE heuristic: for large NPLWV or many cores it can help; otherwise optional.
    for s in suggestions:
        if run.nplwv is not None and run.nplwv >= 200000:
            s.lplane = True
        else:
            s.lplane = None  # don't force

    suggestions.sort(key=lambda x: x.score, reverse=True)

    # Deduplicate very similar configs (same mpi/omp/kpar/ncore)
    uniq: List[VaspConfigSuggestion] = []
    seen = set()
    for s in suggestions:
        key = (s.mpi_ranks, s.omp_threads, s.kpar, s.ncore, s.nsim, s.lplane)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(s)
        if len(uniq) >= 12:
            break

    return uniq


# ----------------------------- INCAR patch generation -----------------------------

def build_incar_patch_non_soc(best: VaspConfigSuggestion, run: VaspRunInfo) -> Dict[str, Any]:
    patch: Dict[str, Any] = {}
    patch["KPAR"] = best.kpar
    patch["NCORE"] = best.ncore
    patch["NSIM"] = best.nsim
    if best.lplane is True:
        patch["LPLANE"] = True

    # speed vs accuracy: choose LREAL conservatively for larger systems
    if run.nions is not None and run.nions >= 200:
        patch.setdefault("LREAL", "Auto")
    # reduce IO overhead a bit
    patch.setdefault("NWRITE", 2)

    # if already a hybrid run, avoid recommending ALGO=Fast (not always stable)
    if run.is_hybrid:
        patch.setdefault("ALGO", "Normal")
    else:
        patch.setdefault("ALGO", "Fast")

    return patch


def build_incar_patch_soc(best: VaspConfigSuggestion, run: VaspRunInfo) -> Dict[str, Any]:
    patch = build_incar_patch_non_soc(best, run)

    # SOC/noncollinear essentials
    patch["LSORBIT"] = True
    patch["LNONCOLLINEAR"] = True

    # symmetry off is the safest default for SOC/noncollinear
    patch.setdefault("ISYM", 0)

    # recommended for better accuracy with non-spherical contributions (esp. heavy elements)
    patch.setdefault("LASPH", True)

    # LMAXMIX hint from POTCAR
    if run.elements_valence_lmaxmix_hint is not None:
        patch.setdefault("LMAXMIX", run.elements_valence_lmaxmix_hint)

    # A safe default axis (user can change)
    patch.setdefault("SAXIS", "0 0 1")

    # ALGO: SOC sometimes benefits from Normal if Fast struggles
    if not run.is_hybrid:
        patch["ALGO"] = "Normal"

    return patch


def write_patch_file(path: Path, title: str, patch: Dict[str, Any]) -> None:
    lines = []
    lines.append(f"! {title}")
    lines.append("! Add/replace these lines in your INCAR")
    for k in sorted(patch.keys()):
        lines.append(f"{k} = {_format_incar_value(patch[k])}")
    path.write_text("\n".join(lines) + "\n")


# ----------------------------- Command suggestion generation -----------------------------

def guess_vasp_exe(non_soc: bool, gamma_only: bool) -> str:
    # Conventional names
    if non_soc:
        return "vasp_gam" if gamma_only else "vasp_std"
    # SOC/noncollinear
    return "vasp_ncl"


def build_launch_commands(best: VaspConfigSuggestion, *, non_soc: bool, gamma_only: bool) -> List[str]:
    exe = guess_vasp_exe(non_soc=non_soc, gamma_only=gamma_only)
    mpi = best.mpi_ranks
    omp = best.omp_threads

    cmds = []
    env = [
        f"export OMP_NUM_THREADS={omp}",
        "export MKL_NUM_THREADS=1",
        "export OPENBLAS_NUM_THREADS=1",
    ]

    # Prefer srun if in SLURM allocation
    if os.environ.get("SLURM_JOB_ID") and _which("srun"):
        # --cpu-bind=cores is a common choice; user can adapt
        cmds.append("\n".join(env + [f"srun -n {mpi} --cpu-bind=cores {exe}"]))
    elif _which("mpirun"):
        rankfile = os.environ.get("VASP_RANKFILE") or os.environ.get("DFT_RANKFILE")
        if rankfile and Path(rankfile).is_file():
            cmds.append("\n".join(env + [f"mpirun -np {mpi} --map-by rankfile:file={rankfile} {exe}"]))
        elif omp > 1:
            # map MPI ranks and bind each rank to omp cores
            cmds.append("\n".join(env + [f"mpirun -np {mpi} --bind-to core --map-by socket:PE={omp} {exe}"]))
        else:
            cmds.append("\n".join(env + [f"mpirun -np {mpi} --bind-to core --map-by core {exe}"]))
    else:
        cmds.append("\n".join(env + [f"# No mpirun/srun detected; run your MPI launcher here", f"{exe}"]))

    return cmds


def summarize_loop_times(loop_times: List[float]) -> str:
    if not loop_times:
        return "N/A"
    # ignore very first step if it's an outlier? keep simple
    n = len(loop_times)
    avg = sum(loop_times) / n
    p90 = sorted(loop_times)[int(0.9 * (n - 1))]
    return f"{n} steps; avg={avg:.3f}s; p90={p90:.3f}s"


# ----------------------------- Main -----------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Suggest VASP MPI/OMP + INCAR tuning from one SCF run.")
    ap.add_argument("--dir", type=str, default=".", help="VASP run directory containing INCAR/OUTCAR.")
    ap.add_argument("--write", action="store_true", help="Write INCAR patches and run_suggestions.sh")
    ap.add_argument("--top", type=int, default=5, help="How many top configs to print (default 5).")
    args = ap.parse_args()

    run_dir = Path(args.dir).expanduser().resolve()
    if not run_dir.exists():
        print(f"ERROR: directory not found: {run_dir}")
        return 2

    hw = detect_hardware()
    run = build_vasp_runinfo(run_dir)

    print("=== Hardware detected ===")
    print(f"Logical CPUs       : {hw.logical_cpus}")
    print(f"Physical cores     : {hw.physical_cores}")
    print(f"Sockets            : {hw.sockets}")
    print(f"Cores/socket       : {hw.cores_per_socket}")
    print(f"Threads/core       : {hw.threads_per_core} ({'HT on' if hw.hyperthreading else 'no HT'})")
    if hw.numa_nodes is not None:
        print(f"NUMA nodes         : {hw.numa_nodes}")
    print()

    print("=== SCF run parsed ===")
    print(f"Run directory      : {run_dir}")
    print(f"NKPTS              : {run.nkpts}")
    print(f"NBANDS             : {run.nbands}")
    print(f"NIONS              : {run.nions}")
    print(f"NPLWV (PW count)   : {run.nplwv}")
    print(f"ENCUT              : {run.encut}")
    print(f"Gamma-only?        : {run.is_gamma_only}")
    print(f"SOC (LSORBIT)?     : {run.is_soc}")
    print(f"Noncollinear?      : {run.is_ncl}")
    print(f"Hybrid? (LHFCALC)  : {run.is_hybrid}")
    print(f"Current KPAR       : {run.current_kpar}")
    print(f"Current NCORE      : {run.current_ncore}")
    print(f"Current NSIM       : {run.current_nsim}")
    print(f"Run MPI ranks      : {run.run_mpi_ranks}")
    print(f"Run OMP threads    : {run.run_omp_threads}")
    print(f"LOOP real times    : {summarize_loop_times(run.loop_real_times)}")
    if run.elements_valence_lmaxmix_hint is not None:
        print(f"LMAXMIX hint       : {run.elements_valence_lmaxmix_hint} (from POTCAR VRHFIN)")
    print()

    if run.nkpts is None or run.nbands is None:
        print("WARNING: Could not parse NKPTS/NBANDS reliably. Recommendations will be weaker.")
    nkpts = run.nkpts or 1
    nbands = run.nbands or max(1, hw.physical_cores)

    suggestions = propose_vasp_configs(hw, run)
    if not suggestions:
        print("ERROR: No valid VASP configs could be proposed (missing nkpts/nbands or divisibility issues).")
        return 1

    print("=== Recommended candidate configs (ranked) ===")
    for i, s in enumerate(suggestions[: max(1, args.top)], start=1):
        ranks_per_k = s.mpi_ranks // s.kpar
        npar = ranks_per_k // s.ncore if s.ncore else None
        print(
            f"{i:2d}) MPI={s.mpi_ranks:3d}, OMP={s.omp_threads}, KPAR={s.kpar}, NCORE={s.ncore}, "
            f"NPAR~{npar}, NSIM={s.nsim}, LPLANE={s.lplane}, score={s.score:.1f}"
        )
        print(f"    {s.rationale}")
    print()

    best = suggestions[0]
    print("=== Best-guess (use this first) ===")
    print(f"MPI ranks          : {best.mpi_ranks}")
    print(f"OMP threads        : {best.omp_threads}")
    print(f"KPAR               : {best.kpar}")
    print(f"NCORE              : {best.ncore}")
    print(f"NSIM               : {best.nsim}")
    if best.lplane is True:
        print("LPLANE             : .TRUE. (suggested due to large NPLWV)")
    print()

    patch_non = build_incar_patch_non_soc(best, run)
    patch_soc = build_incar_patch_soc(best, run)

    print("=== INCAR patch (Non-SOC) ===")
    for k in sorted(patch_non.keys()):
        print(f"{k} = {_format_incar_value(patch_non[k])}")
    print()

    print("=== INCAR patch (SOC / noncollinear) ===")
    for k in sorted(patch_soc.keys()):
        print(f"{k} = {_format_incar_value(patch_soc[k])}")
    print()

    print("=== Example launch commands ===")
    print("--- Non-SOC (vasp_std / vasp_gam) ---")
    for cmd in build_launch_commands(best, non_soc=True, gamma_only=run.is_gamma_only):
        print(cmd)
        print()
    print("--- SOC (vasp_ncl) ---")
    for cmd in build_launch_commands(best, non_soc=False, gamma_only=False):
        print(cmd)
        print()

    print("=== Micro-benchmark plan (recommended) ===")
    print("1) Copy the Non-SOC patch into INCAR and run 3–5 electronic steps (NELM small) to time LOOP.")
    print("2) Try the next 2 candidate configs and compare avg LOOP real time.")
    print("3) Pick the fastest config that is stable (no divergence).")
    print("Tip: shared DFT default is 4 MPI ranks x 2 OpenMP threads on 8 E-cores; use DFT_NPROCS/DFT_OMP_NUM_THREADS only for deliberate overrides.")
    print()

    if args.write:
        out_non = run_dir / "INCAR.autotune.nonSOC"
        out_soc = run_dir / "INCAR.autotune.SOC"
        write_patch_file(out_non, "Auto-tuned Non-SOC patch", patch_non)
        write_patch_file(out_soc, "Auto-tuned SOC patch", patch_soc)

        sh_path = run_dir / "run_suggestions.sh"
        lines = []
        lines.append("#!/usr/bin/env bash")
        lines.append("set -e")
        lines.append("")
        lines.append("# Auto-generated run suggestions")
        lines.append("# Edit the executable names (vasp_std/vasp_gam/vasp_ncl) to match your build.")
        lines.append("")
        lines.append("echo 'Non-SOC run command:'")
        for cmd in build_launch_commands(best, non_soc=True, gamma_only=run.is_gamma_only):
            lines.append(cmd.replace("\n", "\n"))
        lines.append("")
        lines.append("echo 'SOC run command:'")
        for cmd in build_launch_commands(best, non_soc=False, gamma_only=False):
            lines.append(cmd.replace("\n", "\n"))
        sh_path.write_text("\n".join(lines) + "\n")
        try:
            os.chmod(sh_path, 0o755)
        except Exception:
            pass

        print(f"Wrote: {out_non}")
        print(f"Wrote: {out_soc}")
        print(f"Wrote: {sh_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
