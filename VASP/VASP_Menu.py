#!/usr/bin/env python3
"""Unified general VASP launcher for the DFT VASP section."""

from __future__ import annotations

import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


DFT = str(Path(__file__).resolve().parents[1] / "DFT")


@dataclass(frozen=True)
class Option:
    key: str
    tool: str
    description: str
    aliases: tuple[str, ...]


OPTIONS: tuple[Option, ...] = (
    Option(
        "workflow_manager",
        "vasp_workflow_manager",
        "Build INCARs and bulk/slab SCF, DOS, band workflows; includes VASP tag explorer",
        ("1", "workflow", "manager", "main", "old_vasp", "vasp"),
    ),
    Option(
        "merge_outputs",
        "merge",
        "Create a new INCAR by merging INCAR.VASPKIT formatting with INCAR.VASP tag values",
        ("2", "merge", "merge_outputs", "combine"),
    ),
    Option(
        "convergence_test",
        "convergence_test_vasp",
        "Set up/run ENCUT and k-mesh SCF convergence sweeps with CSV and PNG summaries",
        ("3", "convergence", "convergence_test", "convergence_test_vasp"),
    ),
    Option(
        "extract_results",
        "extract_vasp",
        "Parse OUTCAR, OSZICAR, or vasprun.xml for SCF energy, Fermi level, bands, and gap estimate",
        ("4", "extract", "extract_results", "extract_vasp"),
    ),
    Option(
        "plot",
        "vasp_plot_menu",
        "Launch VASP plotting scripts from the current calculation folder",
        ("5", "plot", "plots", "plot_menu", "vasp_plot_menu"),
    ),
    Option(
        "optimize_computer",
        "optimize_vasp",
        "Launch VASP CPU, MPI, OpenMP, and runtime optimization helper scripts",
        ("6", "optimize", "optimize_computer", "optimize_vasp", "core", "thread"),
    ),
    Option(
        "gui",
        "vasp_gui",
        "Desktop GUI for preparing, checking, and running local VASP workflow steps",
        ("7", "gui", "vasp_gui"),
    ),
    Option(
        "vaspkit",
        "vaspkit",
        "Run VASPKIT in a target folder for POSCAR, POTCAR, KPOINTS, KPATH, or analysis tasks",
        ("8", "vaspkit", "kit"),
    ),
    Option(
        "bulk_pressure_workflow",
        "vasp_bulk_pressure",
        "Generate skip-safe pressure-series PBE, SOC, mBJ, DOS, band, and Wannier workflows",
        ("9", "pressure", "bulk_pressure", "bulk_pressure_workflow", "vasp_bulk_pressure", "generator"),
    ),
    Option(
        "defect_workflow",
        "vasp_defect_workflow",
        "Prepare/run defect workflows: non-SOC relax, SOC SCF, DOS, band, and transport eigenvalues",
        ("10", "defect", "vacancy", "defect_workflow", "vasp_defect_workflow"),
    ),
)

DEFAULT = "workflow_manager"
LEGACY = "vasp_workflow_manager"


def alias_map() -> dict[str, Option]:
    mapping: dict[str, Option] = {}
    for option in OPTIONS:
        mapping[option.key] = option
        for alias in option.aliases:
            mapping[alias] = option
    return mapping


def run_dft(tool: str, args: list[str]) -> int:
    cmd = [DFT, tool, *args]
    print("\nRunning:")
    print(" ".join(shlex.quote(part) for part in cmd))
    return subprocess.run(cmd, check=False).returncode


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or default


def print_help() -> None:
    print("Unified VASP general launcher.\n")
    print("Usage:")
    print("  DFT vasp")
    for option in OPTIONS:
        print(f"  DFT vasp {option.key} [args...]")
    print("\nSuboptions:")
    for option in OPTIONS:
        alias_text = ", ".join(alias for alias in option.aliases if not alias.isdigit())
        print(f"  {option.key:<22} [{option.description}]")
        if alias_text:
            print(f"  {'':<22} aliases: {alias_text}")
    print(
        "\nThe VASP section intentionally exposes one general VASP option. "
        "The old backend aliases remain registered for direct scripted use."
    )


def print_suboption_help(option: Option) -> None:
    print(f"vasp {option.key}")
    print(f"  {option.description}\n")
    print("Usage:")
    print(f"  DFT vasp {option.key} [backend args...]")
    print("\nBackend:")
    print(f"  DFT {option.tool} [backend args...]")
    print(
        "\nNote: some legacy backend scripts are interactive and do not provide "
        "their own --help. This wrapper-level help avoids starting them by accident."
    )


def prompt_menu() -> int:
    print("VASP General Tools")
    print("One menu option, general VASP workflows:")
    for idx, option in enumerate(OPTIONS, 1):
        print(f"  {idx}) {option.key:<22} [{option.description}]")
    print("  q) quit")
    choice = ask("Choose option number or name", DEFAULT).lower()
    if choice in {"q", "quit", "b", "back", "exit"}:
        return 0
    option = alias_map().get(choice)
    if not option:
        valid = ", ".join(option.key for option in OPTIONS)
        raise SystemExit(f"Invalid option. Choose one of: {valid}.")
    return run_dft(option.tool, [])


def main() -> None:
    if len(sys.argv) == 1:
        raise SystemExit(prompt_menu())

    first = sys.argv[1].lower()
    remaining = sys.argv[2:]
    if first in {"-h", "--help", "help"}:
        print_help()
        return

    option = alias_map().get(first)
    if option:
        if remaining and remaining[0].lower() in {"-h", "--help", "help"}:
            print_suboption_help(option)
            return
        raise SystemExit(run_dft(option.tool, remaining))

    # Backward compatibility for old calls such as `DFT vasp .`.
    raise SystemExit(run_dft(LEGACY, sys.argv[1:]))


if __name__ == "__main__":
    main()
