#!/usr/bin/env python3
"""Interactive DFT launcher entry for VASP phono3py thermal conductivity.

With command-line arguments, this wrapper forwards directly to
thermal_conductivity_vasp.py. With no arguments, it prompts for the staged
workflow inputs and then runs the selected stage.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


BACKEND = Path("/home/shahi/bin/VASP/thermal_conductivity_vasp.py")


def default_root() -> str:
    for key in ("DFT_VASP_WORKFLOW_ROOT", "VASP_WORKFLOW_ROOT"):
        value = os.environ.get(key)
        if value:
            return value
    return str(Path.cwd())


def ask(prompt: str, default: str) -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or default


def ask_stage() -> str:
    stages = [
        ("setup", "create thermal-conductivity folder, phono3py displacements, and VASP force inputs"),
        ("launch", "run all fc2/fc3 VASP displacement folders"),
        ("collect", "collect FORCES_FC2 and FORCES_FC3 from completed VASP runs"),
        ("kappa", "run phono3py lattice thermal conductivity"),
        ("plot", "plot kappa_L vs T from completed phono3py kappa output"),
        ("trend", "plot kappa_L pressure trends from completed pressure folders"),
        ("status", "print completed displacement and output-file status"),
        ("all", "setup, launch, collect, and kappa in one sequence"),
    ]
    print("\nStage:")
    for idx, (name, desc) in enumerate(stages, 1):
        print(f"  {idx}) {name:<7} - {desc}")
    while True:
        choice = ask("Choose stage number or name", "status")
        if choice.isdigit() and 1 <= int(choice) <= len(stages):
            return stages[int(choice) - 1][0]
        for name, _ in stages:
            if choice.lower() == name:
                return name
        print("Invalid stage. Choose 1-8 or setup/launch/collect/kappa/plot/trend/status/all.")


def split_triplet(value: str, label: str) -> list[str]:
    parts = value.split()
    if len(parts) != 3 or any(not item.isdigit() for item in parts):
        raise SystemExit(f"{label} must be three positive integers, e.g. 3 3 2")
    return parts


def build_interactive_args() -> list[str]:
    print("VASP phono3py thermal-conductivity workflow")
    print("Backend: /home/shahi/bin/VASP/thermal_conductivity_vasp.py")
    print("General order:")
    print("  1. setup   - create thermal-conductivity folder and all FC2/FC3 inputs")
    print("  2. launch  - run VASP force calculations in generated displacement folders")
    print("  3. collect - create FORCES_FC2/FORCES_FC3 from completed vasprun.xml files")
    print("  4. kappa   - run phono3py lattice thermal conductivity")
    print("  5. plot    - plot kappa_L vs T from completed kappa output")
    print("  6. trend   - plot kappa_L pressure trends from completed pressure folders")
    print("  7. status  - check completed displacements and output files")
    root = ask("Pressure workflow root", default_root())
    pressures = ask("Pressure folders, comma-separated", "P0")
    stage = ask_stage()
    output = ask("Thermal-conductivity output folder to create/use", "07_thermal_conductivity_phono3py")
    dim = split_triplet(ask("FC3 supercell dim", "3 3 2"), "FC3 supercell dim")
    dim_fc2 = split_triplet(ask("FC2 supercell dim", "3 3 2"), "FC2 supercell dim")
    kmesh = split_triplet(ask("VASP force k-mesh", "3 3 3"), "VASP force k-mesh")
    mesh = split_triplet(ask("phono3py kappa q-mesh", "16 16 10"), "phono3py kappa q-mesh")
    tmin = ask("Minimum temperature K", "300")
    tmax = ask("Maximum temperature K", "800")
    tstep = ask("Temperature step K", "100")
    max_fc2 = ask("Pilot cap FC2 displacements; 0 means all", "0")
    max_fc3 = ask("Pilot cap FC3 displacements; 0 means all", "0")

    args = [
        "--root",
        root,
        "--pressures",
        pressures,
        "--stage",
        stage,
        "--output",
        output,
        "--dim",
        *dim,
        "--dim-fc2",
        *dim_fc2,
        "--kmesh",
        *kmesh,
        "--mesh",
        *mesh,
        "--tmin",
        tmin,
        "--tmax",
        tmax,
        "--tstep",
        tstep,
        "--max-fc2-displacements",
        max_fc2,
        "--max-fc3-displacements",
        max_fc3,
    ]
    return args


def run_backend(args: list[str]) -> int:
    cmd = [sys.executable, str(BACKEND), *args]
    print("\nRunning:")
    print(" ".join(shlex.quote(item) for item in cmd))
    return subprocess.run(cmd, check=False).returncode


def main() -> None:
    if not BACKEND.exists():
        raise SystemExit(f"Backend not found: {BACKEND}")

    if len(sys.argv) > 1:
        raise SystemExit(run_backend(sys.argv[1:]))

    args = build_interactive_args()
    confirm = ask("Run this stage now? y/n", "y")
    if confirm.lower() not in {"y", "yes"}:
        print("Cancelled before running backend.")
        return
    raise SystemExit(run_backend(args))


if __name__ == "__main__":
    main()
