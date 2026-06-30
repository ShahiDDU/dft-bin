#!/usr/bin/env python3
"""DFT VASP defect workflow helper.

Default target is the ZrTe5 Te-vacancy folder requested by the user, but the
tool is intentionally generic enough for any VASP defect folder containing
01_relax/POSCAR.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_ROOT = Path("/home/shahi/Dropbox/Linux/VASP/ZrTe5/ZrTe5/ZrTe5_bulk/ZrTe4.5")
DEFAULT_REFERENCE = Path("/home/shahi/Dropbox/Linux/VASP/ZrTe5/ZrTe5/ZrTe5_bulk/P0")
VASP_STD = "/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_std"
VASP_NCL = "/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_ncl"


def write_text(path: Path, text: str) -> None:
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def read_text(path: Path, default: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return default


def gamma_kpoints(mesh: tuple[int, int, int]) -> str:
    a, b, c = mesh
    return f"""Gamma-centered k-mesh
0
Gamma
  {a:2d}  {b:2d}  {c:2d}
0.0 0.0 0.0
"""


def run_script(executable_var: str, default_exe: str) -> str:
    return f"""#!/usr/bin/env bash
set -e
set -o pipefail

# Make manual `bash run.sh` use the same DFT low-heat core policy as
# `DFT ... run`: 8 MPI ranks x 1 thread on logical CPUs 16-23 by default.
export DFT_CORE_POLICY="${{DFT_CORE_POLICY:-ecore8x1}}"
export DFT_OPENMPI_ECORE_SLOT_START="${{DFT_OPENMPI_ECORE_SLOT_START:-8}}"
core_affinity="${{DFT_CORE_AFFINITY_SH:-/home/shahi/bin/dft_tools/core_affinity.sh}}"
if [ -f "$core_affinity" ]; then
  # shellcheck disable=SC1090
  source "$core_affinity"
else
  export NPROCS="${{NPROCS:-8}}"
  export DFT_NPROCS="${{DFT_NPROCS:-$NPROCS}}"
  export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-1}}"
  export DFT_OMP_NUM_THREADS="${{DFT_OMP_NUM_THREADS:-$OMP_NUM_THREADS}}"
  export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS:-1}}"
  export MKL_NUM_THREADS="${{MKL_NUM_THREADS:-1}}"
fi

export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-${{DFT_OMP_NUM_THREADS:-1}}}}"
export OMP_PROC_BIND="${{OMP_PROC_BIND:-spread}}"
export OMP_PLACES="${{OMP_PLACES:-cores}}"

exe=${{{executable_var}:-{default_exe}}}

if [ -x "$exe" ]; then
  :
elif command -v "$exe" >/dev/null 2>&1; then
  exe="$(command -v "$exe")"
else
  echo "ERROR: VASP executable not found: $exe"
  exit 1
fi

if [ -n "${{DFT_VASP_LAUNCH:-}}" ]; then
  echo "Using DFT_VASP_LAUNCH: $DFT_VASP_LAUNCH"
  $DFT_VASP_LAUNCH "$exe" 2>&1 | tee vasp.out
else
  mpirun -np "${{NPROCS:-8}}" --bind-to core --map-by core "$exe" 2>&1 | tee vasp.out
fi
"""


RELAX_INCAR = """SYSTEM = ZrTe4.75 Te-vacancy non-SOC ionic relax

ISTART = 0
ICHARG = 2
ENCUT  = 450
GGA    = PE
PREC   = Accurate
LREAL  = Auto
ADDGRID = .TRUE.
LASPH  = .TRUE.
LMAXMIX = 4
GGA_COMPAT = .FALSE.

ISPIN  = 1
ISYM   = 0
IBRION = 2
NSW    = 120
ISIF   = 2
EDIFF  = 1E-06
EDIFFG = -2E-02
NELM   = 120
NELMIN = 4
ALGO   = Normal
ISMEAR = 0
SIGMA  = 0.05
IVDW   = 11

LWAVE  = .FALSE.
LCHARG = .FALSE.
LORBIT = 0

KPAR   = 1
NCORE  = 4
NSIM   = 4
NWRITE = 2
"""

FULL_RELAX_INCAR = """SYSTEM = ZrTe4.75 Te-vacancy non-SOC full cell relax

# Paper-comparison full relaxation: PBE+D3, non-SOC, variable cell.
ISTART = 0
ICHARG = 2
ENCUT  = 450
GGA    = PE
PREC   = Accurate
LREAL  = Auto
ADDGRID = .TRUE.
LASPH  = .TRUE.
LMAXMIX = 4
GGA_COMPAT = .FALSE.

ISPIN  = 1
ISYM   = 0
IBRION = 2
NSW    = 160
ISIF   = 3
EDIFF  = 1E-06
EDIFFG = -1E-02
NELM   = 140
NELMIN = 4
ALGO   = Normal
ISMEAR = 0
SIGMA  = 0.05
IVDW   = 11

LWAVE  = .FALSE.
LCHARG = .FALSE.
LORBIT = 0

KPAR   = 1
NCORE  = 4
NSIM   = 4
NWRITE = 2
"""

SCF_SOC_INCAR = """SYSTEM = ZrTe4.75 Te-vacancy PBE+SOC SCF

ISTART = 0
ICHARG = 2
ENCUT  = 450
GGA    = PE
PREC   = Normal
LREAL  = Auto
ADDGRID = .FALSE.
LASPH  = .TRUE.
LMAXMIX = 4
GGA_COMPAT = .FALSE.

ISPIN  = 1
IBRION = -1
NSW    = 0
ISMEAR = 0
SIGMA  = 0.05
ALGO   = Normal
NELM   = 120
NELMIN = 4
EDIFF  = 1E-06

LSORBIT = .TRUE.
LNONCOLLINEAR = .TRUE.
SAXIS   = 0 0 1
ISYM    = 0
MAGMOM  = 69*0
NBANDS  = 192

LCHARG = .TRUE.
LWAVE  = .FALSE.
LORBIT = 0
NEDOS  = 1001

KPAR   = 4
NCORE  = 2
NSIM   = 4
NWRITE = 2
"""

DOS_SOC_INCAR = """SYSTEM = ZrTe4.75 Te-vacancy PBE+SOC DOS

ISTART = 0
ICHARG = 11
ENCUT  = 450
GGA    = PE
PREC   = Normal
LREAL  = Auto
ADDGRID = .FALSE.
LASPH  = .TRUE.
LMAXMIX = 4
GGA_COMPAT = .FALSE.

ISPIN  = 1
IBRION = -1
NSW    = 0
ISMEAR = 0
SIGMA  = 0.05
ALGO   = Normal
NELM   = 30
NELMIN = 1
EDIFF  = 1E-06
NEDOS  = 4001
EMIN   = -10
EMAX   = 15

LSORBIT = .TRUE.
LNONCOLLINEAR = .TRUE.
SAXIS   = 0 0 1
ISYM    = 0
MAGMOM  = 69*0
NBANDS  = 192

LORBIT = 11
LWAVE  = .FALSE.
LCHARG = .FALSE.

KPAR   = 4
NCORE  = 2
NSIM   = 4
NWRITE = 2
"""

BAND_SOC_INCAR = """SYSTEM = ZrTe4.75 Te-vacancy PBE+SOC band

ISTART = 0
ICHARG = 11
ENCUT  = 450
GGA    = PE
PREC   = Accurate
LREAL  = .FALSE.
ADDGRID = .TRUE.
LASPH  = .TRUE.
LMAXMIX = 4
GGA_COMPAT = .FALSE.

ISPIN  = 1
IBRION = -1
NSW    = 0
ISMEAR = 0
SIGMA  = 0.05
ALGO   = Normal
NELM   = 60
NELMIN = 1
EDIFF  = 1E-08

LSORBIT = .TRUE.
LNONCOLLINEAR = .TRUE.
SAXIS   = 0 0 1
ISYM    = 0
MAGMOM  = 69*0
NBANDS  = 192

LORBIT = 11
NEDOS  = 2001
LWAVE  = .FALSE.
LCHARG = .FALSE.

KPAR   = 4
NCORE  = 2
NSIM   = 4
NWRITE = 2
"""

BTP2_SOC_INCAR = """SYSTEM = ZrTe4.75 Te-vacancy PBE+SOC transport eigenvalues

ISTART = 0
ICHARG = 11
ENCUT  = 450
GGA    = PE
PREC   = Normal
LREAL  = Auto
ADDGRID = .FALSE.
LASPH  = .TRUE.
LMAXMIX = 4
GGA_COMPAT = .FALSE.

ISPIN  = 1
IBRION = -1
NSW    = 0
ISMEAR = 0
SIGMA  = 0.05
ALGO   = Normal
NELM   = 60
NELMIN = 1
EDIFF  = 1E-06

LSORBIT = .TRUE.
LNONCOLLINEAR = .TRUE.
SAXIS   = 0 0 1
ISYM    = 0
MAGMOM  = 69*0
NBANDS  = 192

LCHARG = .FALSE.
LWAVE  = .FALSE.
LORBIT = 0
NEDOS  = 1001

KPAR   = 4
NCORE  = 2
NSIM   = 4
NWRITE = 2
"""


STEP_DIRS = {
    "relax": "01_relax",
    "relax_full": "01_relax_full",
    "scf": "02_scf_soc",
    "dos": "03_dos_soc",
    "band": "04_band_soc",
    "btp2_static": "05_btp2_soc",
}


def copy_if_needed(src: Path, dst: Path, overwrite: bool = True) -> None:
    if not src.exists():
        raise SystemExit(f"Missing required file: {src}")
    if dst.exists() and not overwrite:
        return
    shutil.copy2(src, dst)


def prepare(args: argparse.Namespace) -> None:
    root = args.root
    ref = args.reference
    relax = root / "01_relax"
    poscar = relax / "POSCAR"
    if not poscar.exists():
        raise SystemExit(f"Missing starting POSCAR: {poscar}")

    for dirname in [*STEP_DIRS.values(), "analysis_compare_P0"]:
        (root / dirname).mkdir(parents=True, exist_ok=True)

    backup = relax / "POSCAR.initial_te_vac"
    if not backup.exists():
        copy_if_needed(poscar, backup, overwrite=False)

    potcar = ref / "02_scf_soc" / "POTCAR"
    if not potcar.exists():
        potcar = ref / "01_relax" / "POTCAR"
    for dirname in STEP_DIRS.values():
        copy_if_needed(potcar, root / dirname / "POTCAR")

    write_text(relax / "INCAR", RELAX_INCAR)
    write_text(relax / "KPOINTS", gamma_kpoints(tuple(args.relax_mesh)))
    write_text(relax / "run.sh", run_script("VASP_STD", VASP_STD))
    (relax / "run.sh").chmod(0o755)

    relax_full = root / "01_relax_full"
    full_start = relax / "CONTCAR"
    if full_start.exists() and full_start.stat().st_size > 0:
        copy_if_needed(full_start, relax_full / "POSCAR")
    else:
        copy_if_needed(poscar, relax_full / "POSCAR")
    write_text(relax_full / "INCAR", FULL_RELAX_INCAR)
    write_text(relax_full / "KPOINTS", gamma_kpoints(tuple(args.full_relax_mesh)))
    write_text(relax_full / "run.sh", run_script("VASP_STD", VASP_STD))
    (relax_full / "run.sh").chmod(0o755)

    scf = root / "02_scf_soc"
    write_text(scf / "INCAR", SCF_SOC_INCAR)
    write_text(scf / "KPOINTS", gamma_kpoints(tuple(args.scf_mesh)))
    write_text(scf / "run.sh", run_script("VASP_NCL", VASP_NCL))
    (scf / "run.sh").chmod(0o755)

    dos = root / "03_dos_soc"
    write_text(dos / "INCAR", DOS_SOC_INCAR)
    write_text(dos / "KPOINTS", gamma_kpoints(tuple(args.dos_mesh)))
    write_text(dos / "run.sh", run_script("VASP_NCL", VASP_NCL))
    (dos / "run.sh").chmod(0o755)

    band = root / "04_band_soc"
    write_text(band / "INCAR", BAND_SOC_INCAR)
    kpath = band / "KPATH.in"
    if kpath.exists():
        copy_if_needed(kpath, band / "KPOINTS")
    elif (ref / "04_band_soc" / "KPOINTS").exists():
        copy_if_needed(ref / "04_band_soc" / "KPOINTS", band / "KPOINTS")
    else:
        write_text(band / "KPOINTS", gamma_kpoints((1, 1, 1)))
    write_text(band / "run.sh", run_script("VASP_NCL", VASP_NCL))
    (band / "run.sh").chmod(0o755)

    btp = root / "05_btp2_soc"
    write_text(btp / "INCAR", BTP2_SOC_INCAR)
    write_text(btp / "KPOINTS", gamma_kpoints(tuple(args.btp_mesh)))
    write_text(btp / "run.sh", run_script("VASP_NCL", VASP_NCL))
    (btp / "run.sh").chmod(0o755)

    notes = root / "analysis_compare_P0" / "workflow_notes.md"
    write_text(
        notes,
        f"""# ZrTe5 Te-vacancy workflow

- Folder: {root}
- Reference pristine folder: {ref}
- Starting composition in POSCAR: Te19 Zr4 = Zr4Te19 = ZrTe4.75, if the current POSCAR is unchanged.
- Relaxation: non-SOC, Gamma {args.relax_mesh[0]}x{args.relax_mesh[1]}x{args.relax_mesh[2]}, fixed ambient cell (`ISIF = 2`).
- Full relaxation: non-SOC, Gamma {args.full_relax_mesh[0]}x{args.full_relax_mesh[1]}x{args.full_relax_mesh[2]}, variable cell (`ISIF = 3`), `ENCUT = 450 eV`.
- Electronic/DOS/band/transport: PBE+SOC only.
- SOC SCF mesh: Gamma {args.scf_mesh[0]}x{args.scf_mesh[1]}x{args.scf_mesh[2]}.
- SOC DOS mesh: Gamma {args.dos_mesh[0]}x{args.dos_mesh[1]}x{args.dos_mesh[2]}.
- SOC transport static mesh: Gamma {args.btp_mesh[0]}x{args.btp_mesh[1]}x{args.btp_mesh[2]}.
- Run everything through `DFT vasp_defect_workflow`, not by manual VASP launch.
""",
    )

    print(f"Prepared defect workflow: {root}")
    print(f"Relax mesh Gamma {args.relax_mesh[0]}x{args.relax_mesh[1]}x{args.relax_mesh[2]}")
    print(f"Full relax mesh Gamma {args.full_relax_mesh[0]}x{args.full_relax_mesh[1]}x{args.full_relax_mesh[2]}")
    print(f"SOC SCF mesh Gamma {args.scf_mesh[0]}x{args.scf_mesh[1]}x{args.scf_mesh[2]}")
    print(f"SOC DOS mesh Gamma {args.dos_mesh[0]}x{args.dos_mesh[1]}x{args.dos_mesh[2]}")
    print(f"BTP2 static mesh Gamma {args.btp_mesh[0]}x{args.btp_mesh[1]}x{args.btp_mesh[2]}")


def copy_relaxed_to_soc(root: Path) -> None:
    full_contcar = root / "01_relax_full" / "CONTCAR"
    contcar = full_contcar if full_contcar.exists() and full_contcar.stat().st_size > 0 else root / "01_relax" / "CONTCAR"
    if not contcar.exists() or contcar.stat().st_size == 0:
        raise SystemExit(f"Relaxed CONTCAR is missing or empty: {contcar}")
    for step in ["02_scf_soc", "03_dos_soc", "04_band_soc", "05_btp2_soc"]:
        copy_if_needed(contcar, root / step / "POSCAR")


def copy_scf_charge(root: Path, targets: list[str]) -> None:
    scf = root / "02_scf_soc"
    chgcar = scf / "CHGCAR"
    if not chgcar.exists() or chgcar.stat().st_size == 0:
        raise SystemExit(f"SCF CHGCAR missing or empty: {chgcar}")
    for target in targets:
        copy_if_needed(chgcar, root / target / "CHGCAR")


def preflight(root: Path, step: str) -> Path:
    if step not in STEP_DIRS:
        raise SystemExit(f"Unknown step: {step}. Choose one of: {', '.join(STEP_DIRS)}")
    if step in {"scf", "dos", "band", "btp2_static"}:
        copy_relaxed_to_soc(root)
    if step in {"dos", "band", "btp2_static"}:
        copy_scf_charge(root, [STEP_DIRS[step]])
    folder = root / STEP_DIRS[step]
    for name in ["INCAR", "KPOINTS", "POSCAR", "POTCAR", "run.sh"]:
        path = folder / name
        if not path.exists() or path.stat().st_size == 0:
            raise SystemExit(f"Missing {name} for {step}: {path}")
    return folder


def launch(args: argparse.Namespace) -> None:
    folder = preflight(args.root, args.step)
    cmd = ["bash", "run.sh"]
    env = os.environ.copy()
    env.setdefault("DFT_CORE_POLICY", "ecore8x1")
    env.setdefault("DFT_OPENMPI_ECORE_SLOT_START", "8")
    env.setdefault("NPROCS", "8")
    env.setdefault("OMP_NUM_THREADS", "1")
    if args.background:
        log = folder / f"{args.step}.dft_background.log"
        with log.open("ab") as handle:
            proc = subprocess.Popen(
                cmd,
                cwd=folder,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        write_text(folder / ".dft_background_pid", str(proc.pid))
        print(f"Started {args.step} in background: PID {proc.pid}")
        print(f"Folder: {folder}")
        print(f"Log: {log}")
    else:
        raise SystemExit(subprocess.call(cmd, cwd=folder, env=env))


def status(args: argparse.Namespace) -> None:
    root = args.root
    print(f"Workflow: {root}")
    for step, dirname in STEP_DIRS.items():
        folder = root / dirname
        outcar = folder / "OUTCAR"
        oszicar = folder / "OSZICAR"
        vaspout = folder / "vasp.out"
        contcar = folder / "CONTCAR"
        state = "not started"
        if outcar.exists() or oszicar.exists() or vaspout.exists():
            state = "started"
        if contcar.exists() and contcar.stat().st_size > 0 and "Voluntary context switches" in read_text(outcar):
            state = "completed or stopped after writing CONTCAR"
        if step != "relax" and (folder / "vasprun.xml").exists() and "Voluntary context switches" in read_text(outcar):
            state = "completed or stopped after vasprun"
        elapsed = ""
        if outcar.exists():
            elapsed = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(outcar.stat().st_mtime))
        nelm = ""
        if oszicar.exists():
            lines = [line for line in read_text(oszicar).splitlines() if line.strip()]
            if lines:
                nelm = lines[-1][-120:]
        print(f"- {step:<11} {state:<38} {elapsed} {nelm}")


def step_folder(root: Path, step: str) -> Path:
    if step not in STEP_DIRS:
        raise SystemExit(f"Unknown step: {step}. Choose one of: {', '.join(STEP_DIRS)}")
    return root / STEP_DIRS[step]


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat_text = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
        state = stat_text.rsplit(")", 1)[1].split()[0]
        if state == "Z":
            return False
    except (OSError, IndexError):
        pass
    return True


def background_pid(folder: Path) -> int | None:
    text = read_text(folder / ".dft_background_pid").strip()
    if not text:
        return None
    try:
        pid = int(text.split()[0])
    except (ValueError, IndexError):
        return None
    return pid if process_alive(pid) else None


def outcar_finished(folder: Path) -> bool:
    return "Voluntary context switches" in read_text(folder / "OUTCAR")


def oszicar_ionic_step(folder: Path) -> str:
    oszicar = read_text(folder / "OSZICAR")
    lines = [line for line in oszicar.splitlines() if line.strip()]
    for line in reversed(lines):
        stripped = line.strip()
        if " F= " in stripped:
            return stripped
    return lines[-1].strip() if lines else "no OSZICAR data yet"


def check_step_success(root: Path, step: str) -> tuple[bool, str]:
    folder = step_folder(root, step)
    outcar = read_text(folder / "OUTCAR")
    if not outcar_finished(folder):
        return False, "OUTCAR has not reached normal VASP termination"
    if "VERY BAD NEWS" in outcar or "Error EDDDAV" in outcar or "ERROR:" in outcar:
        return False, "OUTCAR contains VASP error text"
    if step in {"relax", "relax_full"}:
        contcar = folder / "CONTCAR"
        if not contcar.exists() or contcar.stat().st_size == 0:
            return False, "CONTCAR missing or empty"
        if "reached required accuracy - stopping structural energy minimisation" not in outcar:
            return False, "relaxation stopped but did not report required-force convergence"
        return True, "relaxation converged and CONTCAR is present"
    if step == "scf":
        chgcar = folder / "CHGCAR"
        if not chgcar.exists() or chgcar.stat().st_size == 0:
            return False, "SCF finished but CHGCAR missing or empty"
    if step in {"scf", "dos", "band", "btp2_static"}:
        vasprun = folder / "vasprun.xml"
        if not vasprun.exists() or vasprun.stat().st_size == 0:
            return False, "vasprun.xml missing or empty"
    return True, "completed with required output files"


def run_background(root: Path, step: str) -> int:
    folder = preflight(root, step)
    env = os.environ.copy()
    env.setdefault("DFT_CORE_POLICY", "ecore8x1")
    env.setdefault("DFT_OPENMPI_ECORE_SLOT_START", "8")
    env.setdefault("NPROCS", "8")
    env.setdefault("OMP_NUM_THREADS", "1")
    log = folder / f"{step}.dft_background.log"
    with log.open("ab") as handle:
        proc = subprocess.Popen(
            ["bash", "run.sh"],
            cwd=folder,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    write_text(folder / ".dft_background_pid", str(proc.pid))
    return proc.pid


def monitor_wait_step(root: Path, step: str, interval: int) -> bool:
    folder = step_folder(root, step)
    print(f"[{time.strftime('%F %T')}] monitoring {step}: {folder}", flush=True)
    while True:
        pid = background_pid(folder)
        print(
            f"[{time.strftime('%F %T')}] {step}: "
            f"{('running PID ' + str(pid)) if pid else 'not running'}; "
            f"{oszicar_ionic_step(folder)}",
            flush=True,
        )
        if pid is None:
            ok, reason = check_step_success(root, step)
            print(f"[{time.strftime('%F %T')}] {step}: {reason}", flush=True)
            return ok
        time.sleep(interval)


def auto(args: argparse.Namespace) -> None:
    root = args.root
    steps = args.steps or ["relax_full", "scf", "dos", "band", "btp2_static"]
    start_seen = args.start_step is None
    for step in steps:
        if not start_seen:
            start_seen = step == args.start_step
        if not start_seen:
            continue

        folder = step_folder(root, step)
        ok, reason = check_step_success(root, step)
        if ok:
            print(f"[{time.strftime('%F %T')}] {step}: already complete; {reason}", flush=True)
            continue

        pid = background_pid(folder)
        if pid is None:
            if step in {"scf", "dos", "band", "btp2_static"}:
                previous = "relax_full" if step == "scf" else "scf"
                prev_ok, prev_reason = check_step_success(root, previous)
                if not prev_ok:
                    raise SystemExit(f"Cannot start {step}: {previous} is not ready ({prev_reason})")
            pid = run_background(root, step)
            print(f"[{time.strftime('%F %T')}] started {step}: PID {pid}", flush=True)
        else:
            print(f"[{time.strftime('%F %T')}] {step} is already running: PID {pid}", flush=True)

        if not monitor_wait_step(root, step, args.interval):
            if step == "relax_full" and args.relax_restarts > 0:
                restarted_ok = False
                for attempt in range(1, args.relax_restarts + 1):
                    prepare_relax_continuation(root, step, attempt)
                    pid = run_background(root, step)
                    print(f"[{time.strftime('%F %T')}] restarted {step} continuation attempt {attempt}: PID {pid}", flush=True)
                    if monitor_wait_step(root, step, args.interval):
                        restarted_ok = True
                        break
                if restarted_ok:
                    continue
            raise SystemExit(f"Stopping auto workflow because {step} did not pass verification.")

    if args.run_btp2:
        run_btp2_postprocess(root, args)


def prepare_relax_continuation(root: Path, step: str, attempt: int) -> None:
    folder = step_folder(root, step)
    contcar = folder / "CONTCAR"
    if not contcar.exists() or contcar.stat().st_size == 0:
        raise SystemExit(f"Cannot continue {step}: CONTCAR missing or empty")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    archive = folder / "continuation_archive" / f"attempt_{attempt}_{stamp}"
    archive.mkdir(parents=True, exist_ok=False)
    poscar = folder / "POSCAR"
    if poscar.exists():
        shutil.copy2(poscar, archive / "POSCAR.previous")
    shutil.copy2(contcar, poscar)
    shutil.copy2(poscar, archive / "POSCAR.continue_start")
    for name in [
        "OUTCAR",
        "OSZICAR",
        "vasp.out",
        "CONTCAR",
        "XDATCAR",
        "vasprun.xml",
        "REPORT",
        "EIGENVAL",
        "DOSCAR",
        "STOPCAR",
        ".dft_background_pid",
    ]:
        src = folder / name
        if src.exists():
            shutil.move(str(src), str(archive / name))
    print(
        f"[{time.strftime('%F %T')}] archived unconverged {step} attempt to {archive} and prepared CONTCAR -> POSCAR continuation",
        flush=True,
    )


def run_btp2_postprocess(root: Path, args: argparse.Namespace) -> None:
    folder = root / "05_btp2_soc"
    ok, reason = check_step_success(root, "btp2_static")
    if not ok:
        raise SystemExit(f"Cannot run BoltzTraP2: btp2_static is not ready ({reason})")
    log_dir = root / "analysis_compare_P0"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / "btp2_calculate_auto.log"
    cmd = [
        "/home/shahi/bin/DFT",
        "vasp_btp2_calculate",
        "--folder",
        str(folder),
        "--non-interactive",
        "--nworkers",
        str(args.btp2_nworkers),
        "--run-name",
        args.btp2_run_name,
        "--overwrite-policy",
        "archive",
    ]
    print(f"[{time.strftime('%F %T')}] running BoltzTraP2 post-processing", flush=True)
    print(f"[{time.strftime('%F %T')}] {' '.join(cmd)}", flush=True)
    with log.open("ab") as handle:
        handle.write((f"\n[{time.strftime('%F %T')}] START {' '.join(cmd)}\n").encode())
        rc = subprocess.call(cmd, cwd=folder, stdout=handle, stderr=subprocess.STDOUT)
        handle.write((f"[{time.strftime('%F %T')}] END rc={rc}\n").encode())
    if rc != 0:
        raise SystemExit(f"BoltzTraP2 post-processing failed with exit code {rc}; see {log}")
    print(f"[{time.strftime('%F %T')}] BoltzTraP2 post-processing completed: {log}", flush=True)


def summarize(args: argparse.Namespace) -> None:
    root = args.root
    print(f"Summary: {root}")
    for step, dirname in STEP_DIRS.items():
        folder = root / dirname
        outcar = read_text(folder / "OUTCAR")
        if not outcar:
            continue
        fermi = ""
        energy = ""
        for line in outcar.splitlines():
            if "E-fermi" in line:
                fermi = line.strip()
            if "free  energy   TOTEN" in line:
                energy = line.strip()
        print(f"{step}:")
        if energy:
            print(f"  {energy}")
        if fermi:
            print(f"  {fermi}")


def parse_mesh(value: str) -> tuple[int, int, int]:
    parts = value.replace(",", " ").replace("x", " ").split()
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("mesh must have three integers, e.g. 5x2x2")
    try:
        mesh = tuple(int(x) for x in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("mesh must have three integers") from exc
    if any(x < 1 for x in mesh):
        raise argparse.ArgumentTypeError("mesh values must be >= 1")
    return mesh  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and run VASP defect DOS/band/transport workflows through DFT.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Defect workflow root containing 01_relax/POSCAR")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="Pristine reference workflow, used for POTCAR and band path fallback")
    parser.add_argument("--relax-mesh", type=parse_mesh, default=(5, 2, 2), help="Gamma mesh for non-SOC relax")
    parser.add_argument("--full-relax-mesh", type=parse_mesh, default=(6, 2, 2), help="Gamma mesh for non-SOC full cell relax")
    parser.add_argument("--scf-mesh", type=parse_mesh, default=(12, 4, 4), help="Gamma mesh for SOC SCF")
    parser.add_argument("--dos-mesh", type=parse_mesh, default=(15, 5, 5), help="Gamma mesh for SOC DOS")
    parser.add_argument("--btp-mesh", type=parse_mesh, default=(12, 4, 4), help="Gamma mesh for SOC transport static run")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Create/update input files and DFT-style run scripts")
    run_p = sub.add_parser("run", help="Run one workflow step")
    run_p.add_argument("step", choices=sorted(STEP_DIRS))
    run_p.add_argument("--background", action="store_true", help="Run step in background and write .dft_background_pid")
    auto_p = sub.add_parser("auto", help="Monitor and run remaining steps with verification gates")
    auto_p.add_argument("--start-step", choices=sorted(STEP_DIRS), default=None, help="First step to consider")
    auto_p.add_argument("--steps", nargs="+", choices=sorted(STEP_DIRS), help="Explicit ordered step list")
    auto_p.add_argument("--interval", type=int, default=60, help="Monitoring interval in seconds")
    auto_p.add_argument("--relax-restarts", type=int, default=0, help="Automatically continue unconverged relax_full this many times")
    auto_p.add_argument("--run-btp2", action="store_true", help="Run DFT vasp_btp2_calculate after btp2_static completes")
    auto_p.add_argument("--btp2-run-name", default="defect_soc_auto", help="BoltzTraP2 run folder name")
    auto_p.add_argument("--btp2-nworkers", type=int, default=8, help="BoltzTraP2 worker count")
    sub.add_parser("status", help="Print workflow status")
    sub.add_parser("summary", help="Extract simple energy/Fermi summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        prepare(args)
    elif args.command == "run":
        launch(args)
    elif args.command == "auto":
        auto(args)
    elif args.command == "status":
        status(args)
    elif args.command == "summary":
        summarize(args)
    else:
        raise SystemExit(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
