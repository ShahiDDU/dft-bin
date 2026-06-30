#!/usr/bin/env python3
"""Unified DFT Wannier-related launchers for VASP, QE, and WIEN2k."""

from __future__ import annotations

import argparse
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


CONFIG: dict[str, dict[str, object]] = {
    "vasp": {
        "label": "VASP",
        "command": "VASP_Wannier",
        "default": "run",
        "legacy": "vasp_wannier_run",
        "options": (
            Option(
                "run",
                "vasp_wannier_run",
                "VASP NSCF -> wannier90.x -> postw90.x setup/run workflow",
                ("1", "run", "setup", "workflow", "wannier", "wannier90"),
            ),
            Option(
                "plot",
                "VASP_Wannier_Plot",
                "Wannier band, DOS, fat-band, and DFT-vs-Wannier overlay plots",
                ("2", "plot", "plots", "overlay", "compare"),
            ),
            Option(
                "topology",
                "VASP_Topology",
                "TRIM/IrRep, Wilson-loop WCC, surface, and postw90 AHC workflow",
                ("3", "topology", "topo", "wcc", "wilson", "wilson_loop", "surface", "ahc", "irrep"),
            ),
            Option(
                "pressure_workflow",
                "vasp_bulk_pressure",
                "Generate pressure DOS/band/Wannier workflow tree",
                ("4", "pressure", "pressure_workflow", "bulk_pressure", "generator", "create"),
            ),
        ),
    },
    "qe": {
        "label": "Quantum ESPRESSO",
        "command": "QE_Wannier",
        "default": "driver",
        "legacy": "qe_wannier_driver",
        "options": (
            Option(
                "driver",
                "qe_wannier_driver",
                "Interactive QE+Wannier90 driver: prepare, validate, run, plot, pressure workflow",
                ("1", "driver", "menu", "workflow", "wannier"),
            ),
            Option(
                "single",
                "wannier",
                "Single-folder QE/NanoLabo -> Wannier90 prepare/run/plot helper",
                ("2", "single", "folder", "prepare", "run", "plot"),
            ),
            Option(
                "pressure_workflow",
                "qe_bulk_pressure",
                "Generate multi-pressure QE DOS/band/Wannier workflow tree",
                ("3", "pressure", "pressure_workflow", "bulk_pressure", "generator", "create"),
            ),
        ),
    },
    "wien2k": {
        "label": "WIEN2k",
        "command": "WIEN2k_Wannier",
        "default": "stepwise",
        "legacy": "wien2k_stepwise_wannier",
        "options": (
            Option(
                "stepwise",
                "wien2k_stepwise_wannier",
                "Install scalar/SOC DOS-band-Wannier stepwise workflow into a case folder",
                ("1", "stepwise", "install", "workflow", "wannier", "dos_band"),
            ),
        ),
    },
}


def options_for(code: str) -> tuple[Option, ...]:
    return CONFIG[code]["options"]  # type: ignore[return-value]


def alias_map(code: str) -> dict[str, Option]:
    mapping: dict[str, Option] = {}
    for option in options_for(code):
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


def print_help(code: str) -> None:
    label = str(CONFIG[code]["label"])
    command = str(CONFIG[code]["command"])
    print(f"Unified {label} Wannier-related launcher.\n")
    print("Usage:")
    print(f"  DFT {command}")
    for option in options_for(code):
        print(f"  DFT {command} {option.key} [args...]")
    print("\nSuboptions:")
    for option in options_for(code):
        alias_text = ", ".join(a for a in option.aliases if not a.isdigit())
        print(f"  {option.key:<18} [{option.description}]")
        if alias_text:
            print(f"  {'':<18} aliases: {alias_text}")
    print(
        "\nThe code menu intentionally exposes one Wannier-related option. "
        "The backend aliases remain registered for direct scripted use."
    )


def print_suboption_help(code: str, option: Option) -> None:
    command = str(CONFIG[code]["command"])
    print(f"{command} {option.key}")
    print(f"  {option.description}\n")
    print("Usage:")
    print(f"  DFT {command} {option.key} [backend args...]")
    print("\nBackend:")
    print(f"  DFT {option.tool} [backend args...]")
    print(
        "\nNote: some legacy backend scripts are interactive and do not provide "
        "their own --help. This wrapper-level help avoids starting them by accident."
    )


def prompt_menu(code: str) -> int:
    cfg = CONFIG[code]
    label = str(cfg["label"])
    default_key = str(cfg["default"])
    print(f"{label} Wannier")
    print("One menu option, related workflows:")
    for idx, option in enumerate(options_for(code), 1):
        print(f"  {idx}) {option.key:<18} [{option.description}]")
    choice = ask("Choose option number or name", default_key).lower()
    option = alias_map(code).get(choice)
    if not option:
        valid = ", ".join(option.key for option in options_for(code))
        raise SystemExit(f"Invalid option. Choose one of: {valid}.")
    return run_dft(option.tool, [])


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--code", choices=sorted(CONFIG), required=True)
    parsed, remaining = parser.parse_known_args()
    code = parsed.code

    if not remaining:
        raise SystemExit(prompt_menu(code))

    first = remaining[0].lower()
    if first in {"-h", "--help", "help"}:
        print_help(code)
        return

    option = alias_map(code).get(first)
    if option:
        if len(remaining) >= 2 and remaining[1].lower() in {"-h", "--help", "help"}:
            print_suboption_help(code, option)
            return
        raise SystemExit(run_dft(option.tool, remaining[1:]))

    # Backward compatibility for old scripted calls such as:
    #   DFT QE_Wannier --prepare-from-qe .
    #   DFT VASP_Wannier --some-existing-backend-flag
    legacy_tool = str(CONFIG[code]["legacy"])
    raise SystemExit(run_dft(legacy_tool, remaining))


if __name__ == "__main__":
    main()
