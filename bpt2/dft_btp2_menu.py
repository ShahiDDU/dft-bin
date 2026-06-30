#!/usr/bin/env python3
"""Unified DFT BoltzTraP2 launcher for VASP, QE, and WIEN2k sections."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


DFT = str(Path(__file__).resolve().parents[1] / "DFT")

CONFIG = {
    "vasp": {
        "label": "VASP",
        "command": "VASP_BoltzTraP2",
        "calculate": "vasp_btp2_calculate",
        "btj_plot": "vasp_btp2_btj_plot",
        "doping_plot": "vasp_btp2_doping_plot",
        "trace_plot": "vasp_btp2_trace_plot",
    },
    "qe": {
        "label": "Quantum ESPRESSO",
        "command": "QE_BoltzTraP2",
        "calculate": "qe_btp2_calculate",
        "btj_plot": "qe_btp2_btj_plot",
        "doping_plot": "qe_btp2_doping_plot",
        "trace_plot": "qe_btp2_trace_plot",
    },
    "wien2k": {
        "label": "WIEN2k",
        "command": "WIEN2k_BoltzTraP2",
        "calculate": "wien2k_btp2_calculate",
        "btj_plot": "wien2k_btp2_btj_plot",
        "doping_plot": "wien2k_btp2_doping_plot",
        "trace_plot": "wien2k_btp2_trace_plot",
    },
}

ALIASES = {
    "1": "calculate",
    "calc": "calculate",
    "calculate": "calculate",
    "run": "calculate",
    "2": "btj_plot",
    "btj": "btj_plot",
    "btj_plot": "btj_plot",
    "native_plot": "btj_plot",
    "3": "doping_plot",
    "doping": "doping_plot",
    "dope": "doping_plot",
    "doping_plot": "doping_plot",
    "4": "trace_plot",
    "trace": "trace_plot",
    "onsager": "trace_plot",
    "trace_plot": "trace_plot",
}

DESCRIPTIONS = {
    "calculate": "BoltzTraP2 interpolate/integrate/dope calculation runner",
    "btj_plot": "native-style plots from integrated .btj files",
    "doping_plot": "doping-dependent plots from .dope.trace files",
    "trace_plot": "Onsager/transport plots from .trace files",
}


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
    label = CONFIG[code]["label"]
    command = CONFIG[code]["command"]
    print(
        f"""Unified {label} BoltzTraP2 launcher.

Usage:
  DFT {command}
  DFT {command} calculate [args...]
  DFT {command} btj_plot [args...]
  DFT {command} doping_plot [args...]
  DFT {command} trace_plot [args...]

Suboptions:
  calculate    [{DESCRIPTIONS["calculate"]}]
  btj_plot     [{DESCRIPTIONS["btj_plot"]}]
  doping_plot  [{DESCRIPTIONS["doping_plot"]}]
  trace_plot   [{DESCRIPTIONS["trace_plot"]}]

The code menu intentionally exposes one BoltzTraP2 option. The old direct
aliases remain registered for backward-compatible direct use.
"""
    )


def prompt_menu(code: str) -> int:
    cfg = CONFIG[code]
    print(f"{cfg['label']} BoltzTraP2")
    print("One menu option, four workflows:")
    keys = ["calculate", "btj_plot", "doping_plot", "trace_plot"]
    for idx, key in enumerate(keys, 1):
        print(f"  {idx}) {key:<12} [{DESCRIPTIONS[key]}]")
    choice = ask("Choose option number or name", "calculate").lower()
    key = ALIASES.get(choice)
    if not key:
        raise SystemExit("Invalid option. Choose calculate, btj_plot, doping_plot, or trace_plot.")
    tool = cfg[key]
    return run_dft(tool, [])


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
    key = ALIASES.get(first)
    if not key:
        print_help(code)
        raise SystemExit(f"Unknown BoltzTraP2 suboption: {remaining[0]}")
    tool = CONFIG[code][key]
    raise SystemExit(run_dft(tool, remaining[1:]))


if __name__ == "__main__":
    main()
