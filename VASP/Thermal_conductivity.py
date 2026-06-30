#!/usr/bin/env python3
"""Unified VASP thermal-conductivity launcher for the DFT menu.

This is the single user-facing VASP menu entry. It keeps the three underlying
thermal workflows available as suboptions:

1. vasp_phonopy_setup
2. vasp_thermal_conductivity
3. Thermal_conductivity_phono3py
4. kappa_L plotting
5. pressure-trend plotting
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


DFT = str(Path(__file__).resolve().parents[1] / "DFT")
DEFAULT_THERMAL_ROOT = os.environ.get("DFT_VASP_CALC_ROOT", str(Path.home() / "Dropbox/Linux/VASP"))


def default_root() -> str:
    for key in ("DFT_VASP_WORKFLOW_ROOT", "VASP_WORKFLOW_ROOT"):
        value = os.environ.get(key)
        if value:
            return value
    cwd = Path.cwd()
    if str(cwd).startswith(DEFAULT_THERMAL_ROOT):
        return str(cwd)
    return str(cwd)


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or default


def ask_yes_no(prompt: str, default: str = "n") -> bool:
    value = ask(prompt, default).lower()
    return value in {"y", "yes"}


def split_triplet(value: str, label: str) -> list[str]:
    parts = value.split()
    if len(parts) != 3 or any(not item.isdigit() for item in parts):
        raise SystemExit(f"{label} must be three positive integers, e.g. 3 3 2")
    return parts


def run_dft(tool: str, args: list[str]) -> int:
    cmd = [DFT, tool, *args]
    print("\nRunning:")
    print(" ".join(shlex.quote(item) for item in cmd))
    return subprocess.run(cmd, check=False).returncode


def print_help() -> None:
    print(
        """Unified VASP thermal-conductivity launcher.

Usage:
  DFT Thermal_conductivity
  DFT Thermal_conductivity phonopy [vasp_phonopy_setup args...]
  DFT Thermal_conductivity phono3py [vasp_thermal_conductivity args...]
  DFT Thermal_conductivity stepwise [Thermal_conductivity_phono3py args...]
  DFT Thermal_conductivity plot --root <workflow-root> --pressures <P0,...> --output <thermal-folder> [--kappa-file <file>] [--plot-suffix <name>]
  DFT Thermal_conductivity trend --root <workflow-root> --pressures <P0,...> --output <thermal-folder> [--trend-temperatures 300,400,500]

Suboptions:
  phonopy   [Harmonic phonopy stability workflow using vasp_phonopy_setup.]
  phono3py  [Direct staged phono3py backend using vasp_thermal_conductivity.]
  stepwise  [Interactive phono3py folder/setup/launch/collect/kappa workflow.]
  plot      [Plot kappa_L vs T from phono3py kappa output.]
  trend     [Plot kappa_L pressure trends from completed pressure folders.]

The VASP menu intentionally exposes only this single option; the underlying
scripts remain available for backward-compatible direct use.
"""
    )


def prompt_phonopy() -> int:
    print("\nOption 1: harmonic phonopy stability workflow")
    print("This creates/uses a harmonic folder, generates displacements, and can launch VASP force calculations.")
    root = ask("Pressure workflow root", default_root())
    pressures = ask("Pressure folders, comma-separated", "P0")
    output = ask("Harmonic output folder", "06_phonopy_pbe_harmonic")
    dim = split_triplet(ask("Supercell dim", "3 3 2"), "Supercell dim")
    kmesh = split_triplet(ask("VASP force k-mesh", "3 3 3"), "VASP force k-mesh")
    args = [
        "--root",
        root,
        "--pressures",
        pressures,
        "--dim",
        *dim,
        "--kmesh",
        *kmesh,
        "--output",
        output,
    ]
    if ask_yes_no("Launch VASP displacement calculations now? y/n", "n"):
        args.append("--launch")
    return run_dft("vasp_phonopy_setup", args)


def prompt_phono3py_direct() -> int:
    print("\nOption 2: direct phono3py backend")
    print("Use this for scripted setup/launch/collect/kappa/status stages.")
    root = ask("Pressure workflow root", default_root())
    pressures = ask("Pressure folders, comma-separated", "P0")
    stage = ask("Stage: setup, launch, collect, kappa, plot, trend, status, all", "status")
    output = ask("Thermal-conductivity output folder", "07_thermal_conductivity_phono3py")
    dim = split_triplet(ask("FC3 supercell dim", "3 3 2"), "FC3 supercell dim")
    dim_fc2 = split_triplet(ask("FC2 supercell dim", "3 3 2"), "FC2 supercell dim")
    kmesh = split_triplet(ask("VASP force k-mesh", "3 3 3"), "VASP force k-mesh")
    mesh = split_triplet(ask("phono3py kappa q-mesh", "16 16 10"), "phono3py kappa q-mesh")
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
    ]
    return run_dft("vasp_thermal_conductivity", args)


def prompt_stepwise() -> int:
    print("\nOption 3: step-by-step phono3py workflow")
    print("This opens the guided folder/setup/launch/collect/kappa prompt.")
    return run_dft("Thermal_conductivity_phono3py", [])


def prompt_plot() -> int:
    print("\nOption 4: plot kappa_L vs T")
    print("This reads kappa-m*.hdf5 or kappa_summary*.csv from an existing thermal-conductivity folder.")
    root = ask("Pressure workflow root", default_root())
    pressures = ask("Pressure folders, comma-separated", "P0")
    output = ask("Thermal-conductivity output folder", "07_thermal_conductivity_phono3py")
    suffix = ask("Optional filename suffix", "")
    args = ["--root", root, "--pressures", pressures, "--stage", "plot", "--output", output]
    if suffix:
        args.extend(["--plot-suffix", suffix])
    return run_dft("vasp_thermal_conductivity", args)


def prompt_trend() -> int:
    print("\nOption 5: plot pressure trend")
    print("This reads completed pressure folders and writes kappa_L(P,T) trend figures.")
    root = ask("Pressure workflow root", default_root())
    pressures = ask("Pressure folders, comma-separated", "P0,P3p2,P6")
    output = ask("Thermal-conductivity output folder", "07_thermal_conductivity_phono3py")
    temperatures = ask("Temperatures for kappa_L vs pressure, comma-separated", "300")
    suffix = ask("Optional filename suffix", "")
    args = [
        "--root",
        root,
        "--pressures",
        pressures,
        "--stage",
        "trend",
        "--output",
        output,
        "--trend-temperatures",
        temperatures,
    ]
    if suffix:
        args.extend(["--plot-suffix", suffix])
    return run_dft("vasp_thermal_conductivity", args)


def prompt_menu() -> int:
    options = [
        ("phonopy", "Harmonic phonopy setup/run for stability gate"),
        ("phono3py", "Direct staged phono3py backend"),
        ("stepwise", "Guided phono3py folder/setup/launch/collect/kappa workflow"),
        ("plot", "Plot kappa_L vs T from existing phono3py kappa output"),
        ("trend", "Plot kappa_L pressure trends from completed pressure folders"),
    ]
    print("VASP Thermal Conductivity")
    print("One menu option, five workflows:")
    for idx, (name, desc) in enumerate(options, 1):
        print(f"  {idx}) {name:<8} [{desc}]")
    choice = ask("Choose option number or name", "stepwise").lower()
    if choice in {"1", "phonopy"}:
        return prompt_phonopy()
    if choice in {"2", "phono3py"}:
        return prompt_phono3py_direct()
    if choice in {"3", "stepwise", "thermal_conductivity_phono3py"}:
        return prompt_stepwise()
    if choice in {"4", "plot", "kappa_plot"}:
        return prompt_plot()
    if choice in {"5", "trend", "pressure_trend", "kappa_trend"}:
        return prompt_trend()
    raise SystemExit("Invalid option. Choose 1-5, phonopy, phono3py, stepwise, plot, or trend.")


def main() -> None:
    if len(sys.argv) == 1:
        raise SystemExit(prompt_menu())

    subcommand = sys.argv[1].lower()
    args = sys.argv[2:]
    if subcommand in {"-h", "--help", "help"}:
        print_help()
        return
    if subcommand in {"1", "phonopy", "vasp_phonopy_setup"}:
        raise SystemExit(run_dft("vasp_phonopy_setup", args))
    if subcommand in {"2", "phono3py", "vasp_thermal_conductivity"}:
        raise SystemExit(run_dft("vasp_thermal_conductivity", args))
    if subcommand in {"3", "stepwise", "thermal_conductivity_phono3py"}:
        raise SystemExit(run_dft("Thermal_conductivity_phono3py", args))
    if subcommand in {"4", "plot", "kappa_plot"}:
        raise SystemExit(run_dft("vasp_thermal_conductivity", ["--stage", "plot", *args]))
    if subcommand in {"5", "trend", "pressure_trend", "kappa_trend"}:
        raise SystemExit(run_dft("vasp_thermal_conductivity", ["--stage", "trend", *args]))

    print_help()
    raise SystemExit(f"Unknown suboption: {sys.argv[1]}")


if __name__ == "__main__":
    main()
