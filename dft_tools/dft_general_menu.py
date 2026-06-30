#!/usr/bin/env python3
"""Unified general launchers for QE, WIEN2k, and shared DFT tools."""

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
    "qe": {
        "label": "Quantum ESPRESSO",
        "command": "qe",
        "default": "input_workflow",
        "legacy": "qe_input_workflow",
        "options": (
            Option(
                "input_workflow",
                "qe_input_workflow",
                "Build QE relax/vc-relax, SCF, DOS/PDOS, and band inputs with QE doc explorer",
                ("1", "input", "workflow", "builder", "main", "qe"),
            ),
            Option(
                "qe_relax_input_generator",
                "qe_relax_input_generator",
                "Generate QE relax/vc-relax pw.x input from a geometry/template file",
                ("2", "relax_input", "relax", "vc_relax", "qe_relax_input_generator", "opt"),
            ),
            Option(
                "update_inputs",
                "qe_up",
                "Patch existing QE inputs: pseudo/outdir/wfcdir, template tags, phonon helper files",
                ("3", "update", "qe_up", "patch"),
            ),
            Option(
                "run_workflow",
                "run_qe",
                "Run menu-driven QE workflows: SCF, relax, DOS/PDOS, bands, phonons, fat bands, Fermi surface",
                ("4", "run", "runner", "run_qe"),
            ),
            Option(
                "convergence_test",
                "convergence_test_qe",
                "Run ecutwfc/ecutrho and k-point convergence sweeps with CSV and PNG summaries",
                ("5", "convergence", "convergence_test", "convergence_test_qe"),
            ),
            Option(
                "extract_results",
                "extract_qe",
                "Extract QE energies, Fermi level, HOMO/LUMO, gap, DOS Fermi energy, and band ticks",
                ("6", "extract", "extract_results", "extract_qe"),
            ),
            Option(
                "fatband",
                "fatband",
                "Launch QE fat-band/k-resolved PDOS helper scripts",
                ("7", "fatband", "fat_band", "kpdos"),
            ),
            Option(
                "optimize_helpers",
                "optimize_qe",
                "Launch QE optimization helper scripts from the QE optimize folder",
                ("8", "optimize", "optimize_helpers", "optimize_qe"),
            ),
            Option(
                "vca_pseudopotential",
                "vca",
                "Build virtual-crystal UPF pseudopotentials and ATOMIC_SPECIES blocks with virtual_v2.x",
                ("9", "vca", "virtual_crystal", "pseudopotential"),
            ),
            Option(
                "effective_mass",
                "effmass",
                "Fit QE band curvatures for 1D or tensor effective masses from bands.x output",
                ("10", "effmass", "effective_mass", "mass"),
            ),
            Option(
                "plot_dos_pdos",
                "plot_qe",
                "Plot publication-quality QE DOS/PDOS with Fermi-level shift and SOC/PDOS handling",
                ("11", "plot", "dos", "pdos", "plot_qe"),
            ),
            Option(
                "gui",
                "qe_gui",
                "Open desktop GUI for QE input generation, running, and output parsing",
                ("12", "gui", "qe_gui"),
            ),
            Option(
                "ldos_pdos",
                "ldos",
                "Run QE LDOS-in-boxes plus PDOS workflow and plotting",
                ("13", "ldos", "pdos_boxes", "ldos_pdos"),
            ),
            Option(
                "scf_kmesh",
                "scf_qe",
                "Generate SCF input from relaxed geometry and optionally run SCF or k-mesh scans",
                ("14", "scf", "kmesh", "scf_kmesh", "scf_qe"),
            ),
            Option(
                "pwgui",
                "pwgui",
                "Open QE 7.5 PWgui input-builder GUI",
                ("15", "pwgui", "pw_gui", "pwscf_gui"),
            ),
        ),
    },
    "wien2k": {
        "label": "WIEN2k",
        "command": "wien2k",
        "default": "structure_from_cif",
        "legacy": "wien2k_structure_builder",
        "options": (
            Option(
                "structure_from_cif",
                "wien2k_structure_builder",
                "Create WIEN2k case directory and generate case.struct from CIF via cif2struct",
                ("1", "structure", "struct", "case", "cif", "wien2k"),
            ),
            Option(
                "dos_band_workflow",
                "dos_band_nonmagnetic",
                "Run WIEN2k phase workflow for PBE, SOC, mBJ, DOS, and band calculations",
                ("2", "dos", "band", "dos_band", "dos_band_nonmagnetic"),
            ),
        ),
    },
    "shared": {
        "label": "Shared DFT Tools",
        "command": "DFT_Tools",
        "default": "boltztrap2_helper",
        "legacy": "bpt2",
        "options": (
            Option(
                "boltztrap2_helper",
                "bpt2",
                "Create BoltzTraP2 config/scripts and postprocess transport outputs for VASP, QE, or WIEN2k",
                ("1", "bpt2", "boltztrap2", "transport"),
            ),
            Option(
                "gnuplot_matplotlib_plot",
                "bpt2_plot_gnu",
                "Plot BoltzTraP2 postprocessed .dat tables with matplotlib or export gnuplot scripts",
                ("2", "gnuplot", "matplotlib", "bpt2_plot_gnu"),
            ),
            Option(
                "plotly_browser_plot",
                "bpt2_plot_plotly",
                "Open Streamlit/Plotly browser app for interactive BoltzTraP2 transport plots",
                ("3", "plotly", "browser", "streamlit", "bpt2_plot_plotly"),
            ),
            Option(
                "notifications",
                "notify_test",
                "Configure or test DFT email notifications and SMTP helper",
                ("4", "notify", "notify_test", "notifications", "email"),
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
    cfg = CONFIG[code]
    label = str(cfg["label"])
    command = str(cfg["command"])
    print(f"Unified {label} launcher.\n")
    print("Usage:")
    print(f"  DFT {command}")
    for option in options_for(code):
        print(f"  DFT {command} {option.key} [args...]")
    print("\nSuboptions:")
    for option in options_for(code):
        alias_text = ", ".join(alias for alias in option.aliases if not alias.isdigit())
        print(f"  {option.key:<26} [{option.description}]")
        if alias_text:
            print(f"  {'':<26} aliases: {alias_text}")
    print(
        "\nThe code section intentionally exposes one general option. "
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
    print(label)
    print("One menu option, grouped workflows:")
    for idx, option in enumerate(options_for(code), 1):
        print(f"  {idx}) {option.key:<26} [{option.description}]")
    print("  q) quit")
    choice = ask("Choose option number or name", default_key).lower()
    if choice in {"q", "quit", "b", "back", "exit"}:
        return 0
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

    legacy_tool = str(CONFIG[code]["legacy"])
    raise SystemExit(run_dft(legacy_tool, remaining))


if __name__ == "__main__":
    main()
