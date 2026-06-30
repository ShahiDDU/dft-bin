#!/usr/bin/env python3
"""Unified VASP AMSET launcher for the DFT menu."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


AMSET_EXE = os.environ.get("DFT_AMSET_EXE", "/home/shahi/anaconda3/envs/amset/bin/amset")
DEFAULT_VASP = "/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_std"
DEFAULT_ROOT = Path.home() / "Dropbox/Linux/VASP"


def run_cmd(cmd: list[str], cwd: Path | None = None) -> int:
    print("\nRunning:")
    print(" ".join(shlex.quote(str(part)) for part in cmd))
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False).returncode


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or default


def copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Required source file not found: {src}")
    shutil.copy2(src, dst)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def run_sh(vasp_exe: str = DEFAULT_VASP) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/shahi/software/gnu/openmpi-5.0.6/bin:$PATH"
export LD_LIBRARY_PATH="/home/shahi/software/gnu/elpa-release_2024_05_001/lib:/home/shahi/software/gnu/openmpi-5.0.6/lib:${{LD_LIBRARY_PATH:-}}"
NP="${{NPROCS:-${{DFT_NPROCS:-8}}}}"
CPUSET="${{DFT_CPUSET:-${{VASP_CPUSET:-16-23}}}}"
expand_cpuset() {{
  local spec="$1" part start end i out=""
  IFS="," read -ra parts <<< "$spec"
  for part in "${{parts[@]}}"; do
    if [[ "$part" == *-* ]]; then
      start="${{part%-*}}"
      end="${{part#*-}}"
      for ((i=start; i<=end; i++)); do
        out="${{out:+$out,}}$i"
      done
    else
      out="${{out:+$out,}}$part"
    fi
  done
  printf "%s" "$out"
}}
export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-${{DFT_OMP_NUM_THREADS:-1}}}}"
export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS:-1}}"
export GOTO_NUM_THREADS="${{GOTO_NUM_THREADS:-1}}"
export MKL_NUM_THREADS="${{MKL_NUM_THREADS:-1}}"
export BLIS_NUM_THREADS="${{BLIS_NUM_THREADS:-1}}"
echo "DFT VASP run: NP=$NP OMP_NUM_THREADS=$OMP_NUM_THREADS CPUSET=$CPUSET expanded=$(expand_cpuset "$CPUSET")"
cat > .vasp_rank_launcher.sh <<'RANK_LAUNCHER_EOF'
#!/usr/bin/env bash
set -euo pipefail
core_spec="$1"
vasp_exe="$2"
expand_cpuset() {{
  local spec="$1" part start end i out=""
  IFS="," read -ra parts <<< "$spec"
  for part in "${{parts[@]}}"; do
    if [[ "$part" == *-* ]]; then
      start="${{part%-*}}"
      end="${{part#-*}}"
      for ((i=start; i<=end; i++)); do
        out="${{out:+$out,}}$i"
      done
    else
      out="${{out:+$out,}}$part"
    fi
  done
  printf "%s" "$out"
}}
cores_csv="$(expand_cpuset "$core_spec")"
rank="${{OMPI_COMM_WORLD_LOCAL_RANK:-${{OMPI_COMM_WORLD_RANK:-0}}}}"
IFS="," read -ra cores <<< "$cores_csv"
core="${{cores[$((rank % ${{#cores[@]}}))]}}"
exec taskset -c "$core" "$vasp_exe"
RANK_LAUNCHER_EOF
chmod +x .vasp_rank_launcher.sh
exec taskset -c "$CPUSET" mpirun -np "$NP" --bind-to none ./.vasp_rank_launcher.sh "$CPUSET" {shlex.quote(vasp_exe)} > vasp.out 2>&1
"""


def kpoints_text(mesh: tuple[int, int, int]) -> str:
    return f"""AMSET parameter mesh
0
Gamma
{mesh[0]} {mesh[1]} {mesh[2]}
0 0 0
"""


def dielectric_incar() -> str:
    return """SYSTEM = VASP AMSET dielectric Born piezo POP
ENCUT = 520
PREC = Accurate
EDIFF = 1E-8
IBRION = 8
NSW = 1
LEPSILON = .TRUE.
LPEAD = .TRUE.
ISMEAR = 0
SIGMA = 0.05
NELM = 180
NELMIN = 6
ALGO = Normal
LREAL = .FALSE.
ADDGRID = .TRUE.
LASPH = .TRUE.
LMAXMIX = 4
ISYM = 0
GGA_COMPAT = .FALSE.
LWAVE = .FALSE.
LCHARG = .FALSE.
NCORE = 1
KPAR = 2
"""


def elastic_incar() -> str:
    return """SYSTEM = VASP AMSET elastic tensor
ENCUT = 520
PREC = Accurate
EDIFF = 1E-8
IBRION = 6
ISIF = 3
NFREE = 2
POTIM = 0.015
NSW = 1
ISMEAR = 0
SIGMA = 0.05
NELM = 180
NELMIN = 6
ALGO = Normal
LREAL = .FALSE.
ADDGRID = .TRUE.
LASPH = .TRUE.
LMAXMIX = 4
ISYM = 2
SYMPREC = 1E-5
GGA_COMPAT = .FALSE.
LWAVE = .FALSE.
LCHARG = .FALSE.
"""


def source_nbands(source_folder: Path) -> int | None:
    outcar = source_folder / "OUTCAR"
    if outcar.exists():
        match = re.search(r"NBANDS\s*=\s*(\d+)", outcar.read_text(errors="ignore"))
        if match:
            return int(match.group(1))
    incar = source_folder / "INCAR"
    if incar.exists():
        match = re.search(r"^\s*NBANDS\s*=\s*(\d+)", incar.read_text(errors="ignore"), re.MULTILINE)
        if match:
            return int(match.group(1))
    return None


def deformation_incar(nbands: int | None = None) -> str:
    nbands_line = f"NBANDS = {nbands}\n" if nbands else ""
    return f"""SYSTEM = VASP AMSET deformation potential
ENCUT = 520
PREC = Accurate
EDIFF = 1E-8
IBRION = -1
NSW = 0
ISMEAR = 0
SIGMA = 0.05
NELM = 180
NELMIN = 6
ALGO = Normal
LREAL = .FALSE.
ADDGRID = .TRUE.
LASPH = .TRUE.
LMAXMIX = 4
ISYM = -1
GGA_COMPAT = .FALSE.
LORBIT = 11
ISTART = 0
ICHARG = 2
LWAVE = .FALSE.
LCHARG = .FALSE.
{nbands_line}NCORE = 4
KPAR = 2
"""


def settings_template(profile: str = "benchmark") -> str:
    profiles = {
        "quick": {
            "title": "AMSET quick trend-screening settings template.",
            "note": "Use this first for a cheap yes/no trend test before pilot or benchmark runs.",
            "doping": [
                "-3.0e19",
                "3.0e19",
            ],
            "temperatures": "[300]",
            "interpolation_factor": 2,
            "energy_cutoff": 0.15,
            "deformation_potential": "../04_deformation_potential/deformation_quick_0p15.h5",
            "fd_tol": 0.15,
            "dos_estep": 0.05,
            "write_mesh": "false",
        },
        "pilot": {
            "title": "AMSET pilot-screening settings template.",
            "note": "Use this first to test pressure/doping/temperature trends before any expensive benchmark run.",
            "doping": [
                "-1.0e19",
                "-3.0e19",
                "-1.0e20",
                "1.0e19",
                "3.0e19",
                "1.0e20",
            ],
            "temperatures": "[300, 500, 700]",
            "interpolation_factor": 3,
            "energy_cutoff": 0.5,
            "fd_tol": 0.10,
            "dos_estep": 0.03,
            "write_mesh": "false",
        },
        "benchmark": {
            "title": "AMSET benchmark full-scattering settings template.",
            "note": "Use only after the pilot run shows a publishable trend.",
            "doping": [
                "-1.0e18",
                "-3.0e18",
                "-1.0e19",
                "-3.0e19",
                "-1.0e20",
                "1.0e18",
                "3.0e18",
                "1.0e19",
                "3.0e19",
                "1.0e20",
            ],
            "temperatures": "[300, 400, 500, 600, 700, 800]",
            "interpolation_factor": 6,
            "energy_cutoff": 1.0,
            "fd_tol": 0.05,
            "dos_estep": 0.01,
            "write_mesh": "false",
        },
    }
    if profile not in profiles:
        raise ValueError(f"Unknown AMSET settings profile: {profile}")
    cfg = profiles[profile]
    doping_lines = "\n".join(f"  - {value}" for value in cfg["doping"])
    title = cfg["title"]
    note = cfg["note"]
    temperatures = cfg["temperatures"]
    interpolation_factor = cfg["interpolation_factor"]
    energy_cutoff = cfg["energy_cutoff"]
    fd_tol = cfg["fd_tol"]
    dos_estep = cfg["dos_estep"]
    deformation_potential = cfg.get("deformation_potential", "../04_deformation_potential/deformation.h5")
    write_mesh = cfg["write_mesh"]
    return f"""# {title}
# {note}
# Replace null tensors/frequency after the parameter jobs are complete.
scattering_type:
  - ADP
  - POP
  - IMP
  - PIE
doping:
{doping_lines}
temperatures: {temperatures}
soc: true
zero_weighted_kpoints: prefer
interpolation_factor: {interpolation_factor}
wavefunction_coefficients: wavefunction.h5
use_projections: false
unity_overlap: true
free_carrier_screening: true
high_frequency_dielectric: null
static_dielectric: null
elastic_constant: null
deformation_potential: {deformation_potential}
piezoelectric_constant: null
defect_charge: 1
compensation_factor: 2
pop_frequency: null
energy_cutoff: {energy_cutoff}
fd_tol: {fd_tol}
dos_estep: {dos_estep}
symprec: 0.01
nworkers: 8
cache_wavefunction: false
calculate_mobility: true
separate_mobility: true
file_format: json
write_input: true
write_mesh: {write_mesh}
print_log: true
write_log: true
"""


def amset_run_sh(source_folder: Path, label: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
if [[ ! -f settings.yaml ]]; then
  echo "Create settings.yaml from settings_template.yaml after replacing null material parameters." >&2
  exit 2
fi
CPUSET="${{DFT_CPUSET:-${{DFT_AMSET_CPUSET:-${{AMSET_CPUSET:-16-23}}}}}}"
echo "Running AMSET {label} on CPU cores $CPUSET"
exec taskset -c "$CPUSET" {shlex.quote(AMSET_EXE)} run --directory . --vasprun {shlex.quote(str(source_folder / "vasprun.xml"))} --settings settings.yaml
"""


def workflow_note(source_folder: Path) -> str:
    return f"""# VASP AMSET Full-Scattering Workflow

This folder is for AMSET transport beyond CRTA.

Source electronic calculation:

```bash
{source_folder}
```

BoltzTraP2 comparison:

- Installed BoltzTraP2 supports uniform relaxation time (`--tau`) and uniform mean free path (`--lambda`).
- It does not calculate AMSET-style scattering rates from acoustic deformation potential, polar optical phonons, ionized impurities, or piezoelectric coupling.

Required AMSET scattering inputs:

- `ADP`: deformation potential and full elastic tensor.
- `POP`: polar optical phonon frequency, static and high-frequency dielectric tensors.
- `IMP`: static dielectric tensor, defect charge, compensation factor.
- `PIE`: piezoelectric tensor, elastic tensor, high-frequency dielectric tensor.

Prepared folders:

- `01_wavefunction`: extract `wavefunction.h5` from the completed SOC `WAVECAR`.
- `02_dielectric_pop_frequency`: VASP DFPT input for dielectric tensors, Born charges, piezoelectric tensor, and Gamma phonons.
- `03_elastic_tensor`: VASP elastic tensor input.
- `04_deformation_potential`: no-symmetry undeformed bulk reference, AMSET deformation structures, and VASP static input template.
- `05_amset_quick_screen_run`: very low-cost AMSET trend test for quick yes/no screening.
- `05_amset_screening_run`: low-cost AMSET pilot settings for pressure/doping trend checks.
- `05_amset_full_run`: benchmark AMSET settings for publication-quality selected points.

Decision gate:

1. Run BoltzTraP2/CRTA or the AMSET quick screen first.
2. If the quick trend is useful, run the AMSET pilot screen.
3. Check band-gap trend, dominant carrier type, Seebeck sign/magnitude, mobility, and power factor.
4. Run the benchmark profile only for ambient pressure, transition pressure, and the best pressure point.

Do not treat any `settings_template.yaml` as a completed input.
Copy it to `settings.yaml` only after replacing every `null` value with extracted
first-principles parameters.
"""


def parse_triplet(items: list[str], label: str) -> tuple[int, int, int]:
    if len(items) != 3:
        raise SystemExit(f"{label} requires three integers, e.g. 13 13 7")
    triplet = tuple(int(item) for item in items)
    if any(item <= 0 for item in triplet):
        raise SystemExit(f"{label} values must be positive")
    return triplet  # type: ignore[return-value]


def prepare_full(args: argparse.Namespace) -> int:
    pressure_folder = Path(args.pressure_folder).expanduser().resolve()
    if not pressure_folder.exists():
        raise SystemExit(f"Pressure folder not found: {pressure_folder}")

    source_folder = Path(args.source_folder).expanduser().resolve() if args.source_folder else pressure_folder / "03_dos_pbe_soc"
    if not source_folder.exists():
        raise SystemExit(f"Source VASP folder not found: {source_folder}")

    out = pressure_folder / args.output
    wave = out / "01_wavefunction"
    dielectric = out / "02_dielectric_pop_frequency"
    elastic = out / "03_elastic_tensor"
    deform = out / "04_deformation_potential"
    deform_bulk = deform / "00_bulk_reference"
    quick = out / "05_amset_quick_screen_run"
    pilot = out / "05_amset_screening_run"
    full = out / "05_amset_full_run"
    for folder in (wave, dielectric, elastic, deform, deform_bulk, quick, pilot, full):
        folder.mkdir(parents=True, exist_ok=True)

    poscar = source_folder / "POSCAR"
    if not poscar.exists() and (pressure_folder / "01_relax/CONTCAR").exists():
        poscar = pressure_folder / "01_relax/CONTCAR"
    potcar = source_folder / "POTCAR"
    kmesh = parse_triplet(args.kmesh, "--kmesh")
    nbands = source_nbands(source_folder)

    for target in (dielectric, elastic):
        copy_if_exists(poscar, target / "POSCAR")
        copy_if_exists(potcar, target / "POTCAR")
        write_text(target / "KPOINTS", kpoints_text(kmesh))
        write_text(target / "run.sh", run_sh(args.vasp_exe))
        os.chmod(target / "run.sh", 0o755)
    write_text(dielectric / "INCAR", dielectric_incar())
    write_text(elastic / "INCAR", elastic_incar())

    copy_if_exists(poscar, deform_bulk / "POSCAR")
    copy_if_exists(potcar, deform_bulk / "POTCAR")
    write_text(deform_bulk / "KPOINTS", kpoints_text(kmesh))
    write_text(deform_bulk / "INCAR", deformation_incar(nbands))
    write_text(deform_bulk / "run.sh", run_sh(args.vasp_exe))
    os.chmod(deform_bulk / "run.sh", 0o755)

    write_text(wave / "run_wavefunction.sh", f"""#!/usr/bin/env bash
set -euo pipefail
CPUSET="${{DFT_CPUSET:-${{DFT_AMSET_CPUSET:-${{AMSET_CPUSET:-16-23}}}}}}"
exec taskset -c "$CPUSET" {shlex.quote(AMSET_EXE)} wave --directory {shlex.quote(str(source_folder))} --energy-cutoff {args.energy_cutoff:g} --zero-weighted-kpoints prefer --vasp-type ncl --planewave-cutoff 200 --output wavefunction.h5
""")
    os.chmod(wave / "run_wavefunction.sh", 0o755)

    write_text(deform / "INCAR.template", deformation_incar(nbands))
    write_text(deform / "KPOINTS.template", kpoints_text(kmesh))
    copy_if_exists(potcar, deform / "POTCAR.template")
    copy_if_exists(poscar, deform / "POSCAR")
    write_text(deform / "run_deformation_read.sh", f"""#!/usr/bin/env bash
set -euo pipefail
bulk_folder="${{1:-00_bulk_reference}}"
shift || true
if [[ $# -eq 0 ]]; then
  mapfile -t folders < <(find . -maxdepth 1 -type d -name 'strain-*' | sort)
else
  folders=("$@")
fi
{shlex.quote(AMSET_EXE)} deform read "$bulk_folder" "${{folders[@]}}" --energy-cutoff {args.energy_cutoff:g} --zero-weighted-kpoints prefer --output deformation.h5
""")
    os.chmod(deform / "run_deformation_read.sh", 0o755)

    write_text(quick / "settings_template.yaml", settings_template("quick"))
    write_text(quick / "run_amset_quick.sh", amset_run_sh(source_folder, "quick-screening"))
    os.chmod(quick / "run_amset_quick.sh", 0o755)

    write_text(pilot / "settings_template.yaml", settings_template("pilot"))
    write_text(pilot / "run_amset_screening.sh", amset_run_sh(source_folder, "screening"))
    os.chmod(pilot / "run_amset_screening.sh", 0o755)

    write_text(full / "settings_template.yaml", settings_template("benchmark"))
    write_text(full / "run_amset_full.sh", amset_run_sh(source_folder, "benchmark"))
    os.chmod(full / "run_amset_full.sh", 0o755)
    write_text(out / "AMSET_FULL_WORKFLOW_NOTE.md", workflow_note(source_folder))

    if args.make_deformations:
        deformed_poscars = deform / "deformed_poscars"
        deformed_poscars.mkdir(exist_ok=True)
        rc = run_cmd(
            [
                AMSET_EXE,
                "deform",
                "create",
                "--filename",
                str(poscar),
                "--distance",
                str(args.strain_distance),
                "--directory",
                str(deformed_poscars),
            ]
        )
        if rc != 0:
            return rc
        for poscar_file in sorted(deformed_poscars.glob("POSCAR-*")):
            strain_folder = deform / poscar_file.name.replace("POSCAR-", "strain-")
            strain_folder.mkdir(exist_ok=True)
            shutil.copy2(poscar_file, strain_folder / "POSCAR")
            shutil.copy2(deform / "POTCAR.template", strain_folder / "POTCAR")
            shutil.copy2(deform / "INCAR.template", strain_folder / "INCAR")
            shutil.copy2(deform / "KPOINTS.template", strain_folder / "KPOINTS")
            write_text(strain_folder / "run.sh", run_sh(args.vasp_exe))
            os.chmod(strain_folder / "run.sh", 0o755)

    print(f"\nPrepared AMSET full-scattering workflow:\n{out}")
    print("\nNext steps:")
    print(f"  cd {wave} && bash run_wavefunction.sh")
    print(f"  cd {dielectric} && NPROCS=8 OMP_NUM_THREADS=1 bash run.sh")
    print(f"  cd {elastic} && NPROCS=8 OMP_NUM_THREADS=1 bash run.sh")
    print(f"  cd {deform_bulk} && NPROCS=8 OMP_NUM_THREADS=1 bash run.sh")
    print(f"  cd {deform} && run each strain-*/run.sh, then bash run_deformation_read.sh")
    print(f"  first fill {quick / 'settings_template.yaml'} and run {quick / 'run_amset_quick.sh'}")
    print(f"  if the quick trend is useful, fill {pilot / 'settings_template.yaml'} and run {pilot / 'run_amset_screening.sh'}")
    print(f"  only after a positive pilot trend, fill {full / 'settings_template.yaml'} and run {full / 'run_amset_full.sh'}")
    return 0


def completed_vasp(folder: Path) -> bool:
    outcar = folder / "OUTCAR"
    if not outcar.exists():
        return False
    text = outcar.read_text(errors="ignore")
    return "General timing and accounting informations" in text or "Voluntary context switches" in text


def launch_stage_folders(workflow: Path, stages: str) -> list[Path]:
    stage_map = {
        "dielectric": [workflow / "02_dielectric_pop_frequency"],
        "pop": [workflow / "02_dielectric_pop_frequency"],
        "dielectric_pop_frequency": [workflow / "02_dielectric_pop_frequency"],
        "elastic": [workflow / "03_elastic_tensor"],
        "deformation_bulk": [workflow / "04_deformation_potential" / "00_bulk_reference"],
        "bulk_reference": [workflow / "04_deformation_potential" / "00_bulk_reference"],
        "deformation": [workflow / "04_deformation_potential" / "00_bulk_reference", *sorted((workflow / "04_deformation_potential").glob("strain-*"))],
        "deform": sorted((workflow / "04_deformation_potential").glob("strain-*")),
        "all": [workflow / "02_dielectric_pop_frequency", workflow / "03_elastic_tensor", workflow / "04_deformation_potential" / "00_bulk_reference", *sorted((workflow / "04_deformation_potential").glob("strain-*"))],
    }
    folders: list[Path] = []
    for raw in stages.split(","):
        key = raw.strip().lower()
        if not key:
            continue
        if key not in stage_map:
            raise SystemExit(f"Unknown AMSET launch stage: {raw}")
        folders.extend(stage_map[key])
    seen = set()
    unique = []
    for folder in folders:
        if folder not in seen:
            unique.append(folder)
            seen.add(folder)
    return unique


def launch(args: argparse.Namespace) -> int:
    workflow = Path(args.workflow).expanduser().resolve()
    if not workflow.exists():
        raise SystemExit(f"AMSET workflow folder not found: {workflow}")
    folders = launch_stage_folders(workflow, args.stages)
    if not folders:
        raise SystemExit("No launch folders selected")
    env = os.environ.copy()
    env["NPROCS"] = str(args.nprocs)
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("GOTO_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("BLIS_NUM_THREADS", "1")
    env.setdefault("DFT_CPUSET", os.environ.get("VASP_CPUSET", "16-23"))
    print(f"Launching {len(folders)} AMSET prerequisite VASP folders with {args.nprocs} MPI x {args.omp_threads} OMP on cores {env['DFT_CPUSET']}")
    for folder in folders:
        run_script = folder / "run.sh"
        if not run_script.exists():
            raise SystemExit(f"Missing run.sh: {folder}")
        if completed_vasp(folder) and not args.rerun:
            print(f"SKIP completed: {folder}")
            continue
        print(f"\nRunning VASP folder: {folder}")
        print(f"Command: DFT_CPUSET={env['DFT_CPUSET']} NPROCS={args.nprocs} OMP_NUM_THREADS={args.omp_threads} bash run.sh")
        rc = subprocess.run(["bash", "run.sh"], cwd=str(folder), env=env, check=False).returncode
        if rc != 0:
            print(f"FAILED: {folder} exit code {rc}")
            return rc
        if not completed_vasp(folder):
            print(f"WARNING: run.sh exited but OUTCAR completion marker was not found: {folder}")
            return 3
        print(f"DONE: {folder}")
    return 0


def status(args: argparse.Namespace) -> int:
    workflow = Path(args.workflow).expanduser().resolve()
    folders = launch_stage_folders(workflow, args.stages)
    for folder in folders:
        state = "complete" if completed_vasp(folder) else "pending/running/failed"
        outcar = folder / "OUTCAR"
        vaspout = folder / "vasp.out"
        marker = outcar if outcar.exists() else vaspout
        stamp = ""
        if marker.exists():
            stamp = f" mtime={marker.stat().st_mtime:.0f} size={marker.stat().st_size}"
        print(f"{state:22s} {folder}{stamp}")
    return 0


def passthrough(args: list[str]) -> int:
    if not args:
        return prompt_menu()
    first, rest = args[0], args[1:]
    mapping = {
        "run": ["run"],
        "wave": ["wave"],
        "plot": ["plot"],
        "phonon-frequency": ["phonon-frequency"],
        "phonon_frequency": ["phonon-frequency"],
        "deform": ["deform"],
        "deform-create": ["deform", "create"],
        "deform-read": ["deform", "read"],
    }
    if first in {"-h", "--help", "help"}:
        print_help()
        return 0
    if first not in mapping:
        print_help()
        raise SystemExit(f"Unknown AMSET suboption: {first}")
    cmd = [AMSET_EXE, *mapping[first], *rest]
    if first in {"run", "wave", "plot", "phonon-frequency", "phonon_frequency", "deform", "deform-create", "deform-read"}:
        cpuset = os.environ.get("DFT_CPUSET") or os.environ.get("DFT_AMSET_CPUSET") or os.environ.get("AMSET_CPUSET") or "16-23"
        if cpuset:
            cmd = ["taskset", "-c", cpuset, *cmd]
    return run_cmd(cmd)


def print_help() -> None:
    print(
        """Unified VASP AMSET launcher.

Usage:
  DFT VASP_AMSET
  DFT VASP_AMSET prepare_full --pressure-folder <P0-folder> [--source-folder <03_dos_pbe_soc>]
  DFT VASP_AMSET launch --workflow <08_amset_pbe_soc_full> --stages dielectric,elastic,deformation
  DFT VASP_AMSET status --workflow <08_amset_pbe_soc_full> --stages all
  DFT VASP_AMSET wave [amset wave args...]
  DFT VASP_AMSET run [amset run args...]
  DFT VASP_AMSET plot [amset plot args...]
  DFT VASP_AMSET phonon-frequency [amset phonon-frequency args...]
  DFT VASP_AMSET deform-create [amset deform create args...]
  DFT VASP_AMSET deform-read [amset deform read args...]

Suboptions:
  prepare_full      [Create non-CRTA VASP/AMSET parameter workflow folders.]
  launch            [Run prerequisite VASP parameter folders sequentially.]
  status            [Report completion status of prerequisite VASP folders.]
  wave              [Extract wavefunction.h5 from VASP WAVECAR/vasprun.xml.]
  run               [Run AMSET transport from vasprun.xml and settings.yaml.]
  plot              [Run AMSET plotting commands.]
  phonon-frequency  [Extract AMSET POP frequency from VASP phonon/Born output.]
  deform-create     [Generate AMSET strain POSCAR files.]
  deform-read       [Read deformation calculations and write deformation.h5.]

BoltzTraP2 note: installed BoltzTraP2 has uniform tau and mean-free-path modes,
not AMSET-style first-principles scattering-rate mechanisms.
"""
    )


def prompt_menu() -> int:
    print("VASP AMSET")
    print("One menu option, AMSET workflows:")
    options = [
        ("prepare_full", "Create non-CRTA VASP/AMSET parameter workflow folders"),
        ("launch", "Run prerequisite VASP parameter folders"),
        ("status", "Report prerequisite VASP folder status"),
        ("wave", "Extract wavefunction.h5"),
        ("run", "Run AMSET transport"),
        ("plot", "Plot AMSET output"),
        ("phonon-frequency", "Extract POP frequency"),
        ("deform-create", "Generate deformation structures"),
        ("deform-read", "Read deformation calculations"),
    ]
    for idx, (name, desc) in enumerate(options, 1):
        print(f"  {idx}) {name:<16} [{desc}]")
    choice = ask("Choose option number or name", "prepare_full").lower()
    aliases = {str(idx): name for idx, (name, _) in enumerate(options, 1)}
    key = aliases.get(choice, choice)
    if key == "prepare_full":
        folder = ask("Pressure folder", str(DEFAULT_ROOT))
        source = ask("Completed VASP source folder", "")
        cmd = ["prepare_full", "--pressure-folder", folder]
        if source:
            cmd.extend(["--source-folder", source])
        return main(cmd)
    if key == "launch":
        workflow = ask("AMSET workflow folder", str(DEFAULT_ROOT))
        stages = ask("Stages", "dielectric,elastic,deformation")
        return main(["launch", "--workflow", workflow, "--stages", stages])
    if key == "status":
        workflow = ask("AMSET workflow folder", str(DEFAULT_ROOT))
        stages = ask("Stages", "all")
        return main(["status", "--workflow", workflow, "--stages", stages])
    if key in {name for name, _ in options[3:]}:
        return passthrough([key])
    raise SystemExit("Invalid AMSET option.")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "launch":
        parser = argparse.ArgumentParser(description="Launch VASP parameter folders for AMSET full-scattering workflow.")
        parser.add_argument("launch", nargs="?")
        parser.add_argument("--workflow", required=True)
        parser.add_argument("--stages", default="all")
        parser.add_argument("--nprocs", type=int, default=8)
        parser.add_argument("--omp-threads", type=int, default=1)
        parser.add_argument("--rerun", action="store_true")
        args = parser.parse_args(argv)
        return launch(args)
    if argv and argv[0] == "status":
        parser = argparse.ArgumentParser(description="Show VASP parameter folder status for AMSET full-scattering workflow.")
        parser.add_argument("status", nargs="?")
        parser.add_argument("--workflow", required=True)
        parser.add_argument("--stages", default="all")
        args = parser.parse_args(argv)
        return status(args)
    if argv and argv[0] == "prepare_full":
        parser = argparse.ArgumentParser(description="Prepare VASP/AMSET full-scattering workflow folders.")
        parser.add_argument("prepare_full", nargs="?")
        parser.add_argument("--pressure-folder", required=True)
        parser.add_argument("--source-folder")
        parser.add_argument("--output", default="08_amset_pbe_soc_full")
        parser.add_argument("--kmesh", nargs=3, default=["13", "13", "7"])
        parser.add_argument("--energy-cutoff", type=float, default=1.0)
        parser.add_argument("--strain-distance", type=float, default=0.005)
        parser.add_argument("--make-deformations", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--vasp-exe", default=DEFAULT_VASP)
        args = parser.parse_args(argv)
        return prepare_full(args)
    return passthrough(argv)


if __name__ == "__main__":
    raise SystemExit(main())
