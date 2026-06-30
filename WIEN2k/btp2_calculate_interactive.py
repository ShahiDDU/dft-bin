#!/usr/bin/env python3
"""Interactive WIEN2k -> BoltzTraP2 calculation runner.

This script prepares and runs the calculation steps that produce .bt2,
.trace/.btj, and .dope.trace outputs. It intentionally does not plot.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable


DEFAULT_KGEN_INPUT = "5000\n1"
DEFAULT_NWORKERS = 8
DEFAULT_EMIN = "-0.2"
DEFAULT_EMAX = "0.2"
DEFAULT_MULTIPLIER = "5"
DEFAULT_INTEGRATE_T = "10:300:10"
DEFAULT_DOPE_T = "50:400:10"
DEFAULT_DOPING = "1e+18,1e+17,1e+16,1e+15,-1e+17,-1e+16,-1e+15,-1e+18"
DEFAULT_VERBOSE = "-vv"
DEFAULT_WIENROOT = "/home/shahi/software/gnu/WIEN2k"


@dataclass
class Detection:
    folder: str
    case: str
    struct_files: list[str]
    has_machines: bool
    has_inso: bool
    scf_spin_text: str
    spin_polarized: bool
    soc_in_scf: bool
    has_energy: bool
    has_energyso: bool
    has_energyup: bool
    has_energydn: bool
    has_energyso_parts: bool
    has_scalar_energy_parts: bool
    has_spin_energy_parts: bool
    has_mommat2: bool
    has_bt2: bool
    has_trace: bool
    has_dope_trace: bool
    recommended_mode: str
    notes: list[str] = field(default_factory=list)


@dataclass
class Step:
    name: str
    description: str
    command: list[str]
    stdin_text: str = ""
    expected: list[str] = field(default_factory=list)
    cwd: str = "."


def eprint(text: str) -> None:
    print(text, file=sys.stderr)


def target_btp2_env() -> str:
    return os.environ.get("DFT_BTP2_ENV") or os.environ.get("BTP2_CONDA_ENV") or "btp2-src"


def ensure_btp2_conda_env() -> None:
    target_env = target_btp2_env()
    if os.environ.get("CONDA_DEFAULT_ENV") == target_env:
        return
    if os.environ.get("BTP2_WIEN_CALC_NO_CONDA_REEXEC") == "1":
        return
    conda = shutil.which("conda")
    if not conda:
        return
    os.environ["BTP2_WIEN_CALC_NO_CONDA_REEXEC"] = "1"
    os.execvp(conda, [conda, "run", "-n", target_env, "python", __file__, *sys.argv[1:]])


ensure_btp2_conda_env()


def read_text(path: Path, max_bytes: int = 2_000_000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        data = handle.read(max_bytes)
    return data.decode("utf-8", errors="replace")


def find_case(folder: Path, explicit: str | None) -> tuple[str, list[str]]:
    structs = sorted(p.name for p in folder.glob("*.struct"))
    if explicit:
        if not (folder / f"{explicit}.struct").exists():
            raise FileNotFoundError(f"Case struct not found: {folder / (explicit + '.struct')}")
        return explicit, structs
    if not structs:
        raise FileNotFoundError(f"No *.struct file found in {folder}")
    folder_name = folder.name
    if f"{folder_name}.struct" in structs:
        return folder_name, structs
    return structs[0][: -len(".struct")], structs


def nonempty_any(folder: Path, patterns: list[str]) -> bool:
    for pattern in patterns:
        for path in folder.glob(pattern):
            if path.is_file() and path.stat().st_size > 0:
                return True
    return False


def detect_folder(folder: Path, case: str) -> Detection:
    scf_text = read_text(folder / f"{case}.scf")
    scf_upper = scf_text.upper()
    has_nonspin = "NON-SPINPOLARIZED" in scf_upper or "NON-SPIN-POLARIZED" in scf_upper
    has_spin = ("SPIN-POLARIZED" in scf_upper or "SPIN POLARIZED" in scf_upper) and not has_nonspin
    soc_in_scf = "SPIN-ORBIT EIGENVALUES" in scf_upper or ":SO" in scf_upper
    has_inso = (folder / f"{case}.inso").is_file()
    has_machines = (folder / ".machines").is_file() or (folder / ".processes").is_file()
    has_energy = (folder / f"{case}.energy").is_file() and (folder / f"{case}.energy").stat().st_size > 0
    has_energyso = (folder / f"{case}.energyso").is_file() and (folder / f"{case}.energyso").stat().st_size > 0
    has_energyup = (folder / f"{case}.energyup").is_file() and (folder / f"{case}.energyup").stat().st_size > 0
    has_energydn = (folder / f"{case}.energydn").is_file() and (folder / f"{case}.energydn").stat().st_size > 0
    has_energyso_parts = nonempty_any(folder, [f"{case}.energyso_*", f"{case}.energysoup_*", f"{case}.energysodn_*"])
    has_scalar_parts = nonempty_any(folder, [f"{case}.energy_[0-9]*"])
    has_spin_parts = nonempty_any(folder, [f"{case}.energyup_*", f"{case}.energydn_*"])
    has_mommat2 = (folder / f"{case}.mommat2").is_file() and (folder / f"{case}.mommat2").stat().st_size > 0
    has_bt2 = (folder / f"{case}.bt2").is_file()
    has_trace = (folder / f"{case}.trace").is_file()
    has_dope_trace = (folder / f"{case}.dope.trace").is_file()

    if has_spin and (has_inso or soc_in_scf or has_energyso_parts):
        recommended = "spin_soc"
    elif has_spin:
        recommended = "spin_scalar"
    elif has_inso or soc_in_scf or has_energyso_parts or has_energyso:
        recommended = "nonspin_soc"
    else:
        recommended = "nonspin_scalar"

    notes: list[str] = []
    if not has_machines:
        notes.append("No .machines/.processes file found; parallel -p WIEN2k steps should be disabled or created first.")
    if has_inso:
        notes.append("case.inso exists; gather_energy.pl will write/read SOC-style case.energyso.")
    if has_spin_parts and not has_spin:
        notes.append("Spin-suffixed energy parts exist, but case.scf reports non-spin-polarized; verify old files are not stale.")
    if has_bt2 or has_trace or has_dope_trace:
        notes.append("Existing BoltzTraP2 outputs found; archive or overwrite policy should be chosen before running.")

    return Detection(
        folder=str(folder),
        case=case,
        struct_files=sorted(p.name for p in folder.glob("*.struct")),
        has_machines=has_machines,
        has_inso=has_inso,
        scf_spin_text="spin-polarized" if has_spin else "non-spin-polarized" if has_nonspin else "unknown",
        spin_polarized=has_spin,
        soc_in_scf=soc_in_scf,
        has_energy=has_energy,
        has_energyso=has_energyso,
        has_energyup=has_energyup,
        has_energydn=has_energydn,
        has_energyso_parts=has_energyso_parts,
        has_scalar_energy_parts=has_scalar_parts,
        has_spin_energy_parts=has_spin_parts,
        has_mommat2=has_mommat2,
        has_bt2=has_bt2,
        has_trace=has_trace,
        has_dope_trace=has_dope_trace,
        recommended_mode=recommended,
        notes=notes,
    )


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def explain_workflow() -> None:
    print_header("WIEN2k -> BoltzTraP2 Interactive Calculation Runner")
    print(
        "This script runs calculation steps only: dense WIEN2k eigenvalues, "
        "energy gathering, btp2 interpolate, btp2 integrate, and btp2 dope."
    )
    print("It does not plot. Use the already installed DFT btp2 plotting helpers for figures.")
    print("\nMeaning of main steps:")
    print("  x kgen      : prepares a denser k mesh for transport.")
    print("  x lapw1     : creates scalar-relativistic eigenvalues on that mesh.")
    print("  x lapwso    : creates spin-orbit eigenvalues when SOC is active.")
    print("  gather_energy.pl : joins parallel WIEN2k energy_* files into case.energy or case.energyso.")
    print("  btp2 interpolate : reads DFT eigenvalues and saves interpolation in case.bt2.")
    print("  btp2 integrate   : computes transport coefficients versus chemical potential/temperature.")
    print("  btp2 dope        : computes transport coefficients at specified carrier concentrations.")


def ensure_environment(folder: Path) -> None:
    wienroot = os.environ.get("WIENROOT", DEFAULT_WIENROOT)
    os.environ["WIENROOT"] = wienroot
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if wienroot and wienroot not in path_parts:
        path_parts.insert(0, wienroot)
    os.environ["PATH"] = os.pathsep.join(path_parts)
    os.environ.setdefault("SCRATCH", str(folder))
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")


def print_detection(d: Detection) -> None:
    print_header("Detected Calculation State")
    print(f"Folder                 : {d.folder}")
    print(f"Case                   : {d.case}")
    print(f"Struct files           : {', '.join(d.struct_files)}")
    print(f"Parallel file present  : {'yes' if d.has_machines else 'no'}")
    print(f"SCF spin text          : {d.scf_spin_text}")
    print(f"SOC input case.inso    : {'yes' if d.has_inso else 'no'}")
    print(f"SOC seen in case.scf   : {'yes' if d.soc_in_scf else 'no'}")
    print(f"energy parts           : scalar={d.has_scalar_energy_parts}, spin={d.has_spin_energy_parts}, SOC={d.has_energyso_parts}")
    print(f"joined energies        : energy={d.has_energy}, energyso={d.has_energyso}, energyup={d.has_energyup}, energydn={d.has_energydn}")
    print(f"derivative file        : mommat2={'yes' if d.has_mommat2 else 'no'}")
    print(f"existing btp2 outputs  : bt2={d.has_bt2}, trace={d.has_trace}, dope.trace={d.has_dope_trace}")
    print(f"Recommended mode       : {d.recommended_mode}")
    if d.notes:
        print("Notes:")
        for note in d.notes:
            print(f"  - {note}")


def ask(prompt: str, default: str | None = None, validator: Callable[[str], bool] | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    while True:
        answer = input(f"{prompt}{suffix}: ").strip()
        if not answer and default is not None:
            answer = default
        if validator is None or validator(answer):
            return answer
        print("Invalid value. Try again.")


def ask_yes(prompt: str, default: bool = True) -> bool:
    default_text = "Y/n" if default else "y/N"
    while True:
        answer = input(f"{prompt} [{default_text}]: ").strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Answer yes or no.")


def choose(prompt: str, choices: list[str], default: str) -> str:
    print(prompt)
    for i, item in enumerate(choices, 1):
        mark = " (default)" if item == default else ""
        print(f"  {i}. {item}{mark}")
    while True:
        raw = input("Choose number or value: ").strip()
        if not raw:
            return default
        if raw.isdigit() and 1 <= int(raw) <= len(choices):
            return choices[int(raw) - 1]
        if raw in choices:
            return raw
        print("Invalid choice.")


def require_float(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def normalize_kgen_input(text: str) -> str:
    """Convert GUI-style '5000 1' input into the two reads expected by kgen."""
    parts = [part for part in re.split(r"[\s,]+", text.strip()) if part]
    if len(parts) == 0:
        return ""
    if len(parts) == 1:
        return parts[0] + "\n"
    return "\n".join(parts[:2]) + "\n"


def maybe_disable_derivatives(cfg: dict[str, object], detection: Detection, *, interactive: bool) -> None:
    if not bool(cfg.get("derivatives")):
        return
    if detection.has_mommat2:
        return
    message = (
        "Derivative interpolation (-d) was requested, but case.mommat2 was not found. "
        "BoltzTraP2 will fail with 'no derivative information found' in this case."
    )
    if interactive:
        print("\nWARNING:", message)
        if ask_yes("Disable -d and continue?", default=True):
            cfg["derivatives"] = False
            return
    raise RuntimeError(message)


def parse_noninteractive(args: argparse.Namespace, detection: Detection) -> dict[str, object]:
    mode = args.mode or detection.recommended_mode
    return {
        "mode": mode,
        "spin_channel": args.spin_channel,
        "parallel": args.parallel if args.parallel is not None else detection.has_machines,
        "run_kgen": args.run_kgen,
        "kgen_input": args.kgen_input,
        "run_lapw1": args.run_lapw1,
        "run_lapwso": args.run_lapwso,
        "run_gather": args.run_gather,
        "run_interpolate": args.run_interpolate,
        "run_integrate": args.run_integrate,
        "run_dope": args.run_dope,
        "nworkers": args.nworkers,
        "emin": args.emin,
        "emax": args.emax,
        "absolute": args.absolute,
        "derivatives": args.derivatives,
        "kpoints": args.kpoints,
        "multiplier": args.multiplier,
        "integrate_temperature": args.integrate_temperature,
        "dope_temperature": args.dope_temperature,
        "doping": args.doping,
        "bins": args.bins,
        "scissor": args.scissor,
        "transport_model": args.transport_model,
        "prefix": args.prefix,
        "overwrite_policy": args.overwrite_policy,
    }


def interactive_config(args: argparse.Namespace, detection: Detection) -> dict[str, object]:
    print_header("Choose Workflow Options")
    print("Workflow mode meaning:")
    print("  nonspin_scalar : no spin polarization, no SOC; uses x lapw1 and case.energy.")
    print("  nonspin_soc    : no spin polarization, SOC active; uses x lapw1, x lapwso, case.energyso.")
    print("  spin_scalar    : spin-polarized scalar; uses selected spin channel via safe temp input mapping.")
    print("  spin_soc       : spin-polarized SOC; uses x lapw1 -up/-dn and x lapwso -up.")
    mode = choose(
        "Select workflow mode",
        ["nonspin_scalar", "nonspin_soc", "spin_scalar", "spin_soc"],
        args.mode or detection.recommended_mode,
    )
    spin_channel = args.spin_channel
    if mode.startswith("spin"):
        spin_channel = choose("Select spin channel for WIEN2k spin-suffixed steps", ["up", "dn", "both"], spin_channel)
    parallel_default = args.parallel if args.parallel is not None else detection.has_machines
    print("\nParallel -p means WIEN2k will use .machines/.processes. Use only when that file exists and is correct.")
    parallel = ask_yes("Use WIEN2k parallel -p where available?", bool(parallel_default))

    print("\nDense k mesh:")
    print("  x kgen prepares case.klist for the dense transport mesh.")
    print("  Default GUI input is '5000 1'.")
    run_kgen = ask_yes("Run x kgen?", args.run_kgen)
    kgen_input = ask("kgen input values: number-of-kpoints shift(0/1)", " ".join(normalize_kgen_input(args.kgen_input).split()))

    run_lapw1 = ask_yes("Run x lapw1 eigenvalue step?", args.run_lapw1)
    needs_soc = mode.endswith("soc")
    run_lapwso = ask_yes("Run x lapwso SOC eigenvalue step?", args.run_lapwso if needs_soc else False) if needs_soc else False
    run_gather = ask_yes("Run gather_energy.pl after eigenvalues?", args.run_gather)

    print_header("BoltzTraP2 Interpolate Options")
    print("  -n/--nworkers: parallel Python workers used by btp2.")
    print("  -e/-E: interpolation energy window in Ha relative to EF unless --absolute is used.")
    print("  -m: multiplier relative to DFT irreducible k mesh; GUI default is 5.")
    print("  -k: approximate number of irreducible interpolation k points. Choose either -m or -k, not both.")
    run_interpolate = ask_yes("Run btp2 interpolate?", args.run_interpolate)
    nworkers = int(ask("btp2 workers", str(args.nworkers), lambda x: x.isdigit() and int(x) > 0))
    emin = ask("Emin in Ha", args.emin, require_float)
    emax = ask("Emax in Ha", args.emax, require_float)
    absolute = ask_yes("Use absolute energy window (-a)?", args.absolute)
    derivatives = ask_yes("Use band derivatives (-d) if available?", args.derivatives)
    interp_choice = choose("Choose interpolation mesh control", ["multiplier", "kpoints"], "multiplier" if args.multiplier else "kpoints")
    multiplier = ""
    kpoints = ""
    if interp_choice == "multiplier":
        multiplier = ask("Multiplier -m", args.multiplier or DEFAULT_MULTIPLIER)
    else:
        kpoints = ask("Kpoints -k", args.kpoints or "")

    print_header("BoltzTraP2 Integrate Options")
    print("Temperature can be a single value, a range like 10:300:10, or comma-separated values/ranges.")
    print("Transport model: default/tau means uniform relaxation time; lambda means uniform mean free path.")
    run_integrate = ask_yes("Run btp2 integrate?", args.run_integrate)
    integrate_temperature = ask("Integrate temperature", args.integrate_temperature)
    bins = ask("DOS bins -b (blank for default)", args.bins or "")
    scissor = ask("Scissor gap -s in eV (blank for none)", args.scissor or "")
    transport_model = choose("Transport model", ["default", "tau", "lambda"], args.transport_model)
    prefix = ask("Output prefix -p (blank for default)", args.prefix or "")

    print_header("BoltzTraP2 Dope Options")
    print("Doping levels are in 1/cm^3. Use comma lists and/or ranges.")
    print(f"Default list: {DEFAULT_DOPING}")
    run_dope = ask_yes("Run btp2 dope?", args.run_dope)
    dope_temperature = ask("Dope temperature", args.dope_temperature)
    doping = ask("Doping levels", args.doping)

    print_header("Overwrite Policy")
    print("archive: move old .bt2/.btj/.trace/.dope.trace into a timestamped archive before running.")
    print("skip: skip steps whose expected output already exists.")
    print("overwrite: run commands even if outputs already exist.")
    overwrite_policy = choose("Choose overwrite policy", ["archive", "skip", "overwrite"], args.overwrite_policy)

    return {
        "mode": mode,
        "spin_channel": spin_channel,
        "parallel": parallel,
        "run_kgen": run_kgen,
        "kgen_input": kgen_input,
        "run_lapw1": run_lapw1,
        "run_lapwso": run_lapwso,
        "run_gather": run_gather,
        "run_interpolate": run_interpolate,
        "run_integrate": run_integrate,
        "run_dope": run_dope,
        "nworkers": nworkers,
        "emin": emin,
        "emax": emax,
        "absolute": absolute,
        "derivatives": derivatives,
        "kpoints": kpoints,
        "multiplier": multiplier,
        "integrate_temperature": integrate_temperature,
        "dope_temperature": dope_temperature,
        "doping": doping,
        "bins": bins,
        "scissor": scissor,
        "transport_model": transport_model,
        "prefix": prefix,
        "overwrite_policy": overwrite_policy,
    }


def flags_parallel(parallel: bool) -> list[str]:
    return ["-p"] if parallel else []


def btp2_common(nworkers: int) -> list[str]:
    return ["btp2", DEFAULT_VERBOSE, "-n", str(nworkers)]


def add_integrate_dope_options(command: list[str], cfg: dict[str, object]) -> list[str]:
    prefix = str(cfg.get("prefix") or "")
    bins = str(cfg.get("bins") or "")
    scissor = str(cfg.get("scissor") or "")
    model = str(cfg.get("transport_model") or "default")
    if prefix:
        command.extend(["-p", prefix])
    if bins:
        command.extend(["-b", bins])
    if scissor:
        command.extend(["-s", scissor])
    if model == "tau":
        command.append("-t")
    elif model == "lambda":
        command.append("-l")
    return command


def make_steps(folder: Path, case: str, cfg: dict[str, object]) -> list[Step]:
    mode = str(cfg["mode"])
    parallel = bool(cfg["parallel"])
    steps: list[Step] = []
    bt2_name = f"{case}.bt2"

    if bool(cfg["run_kgen"]):
        steps.append(
            Step(
                "kgen",
                "Prepare denser WIEN2k k mesh.",
                ["x", "kgen", *flags_parallel(parallel)],
                stdin_text=normalize_kgen_input(str(cfg["kgen_input"])),
                expected=[f"{case}.klist"],
                cwd=str(folder),
            )
        )

    spin = str(cfg["spin_channel"])
    spin_channels = ["up", "dn"] if spin == "both" else [spin]
    if bool(cfg["run_lapw1"]):
        if mode.startswith("spin"):
            for channel in spin_channels:
                steps.append(
                    Step(
                        f"lapw1-{channel}",
                        f"Create scalar eigenvalues for spin {channel}.",
                        ["x", "lapw1", f"-{channel}", *flags_parallel(parallel)],
                        expected=[f"{case}.energy{channel}_1"],
                        cwd=str(folder),
                    )
                )
        else:
            steps.append(
                Step(
                    "lapw1",
                    "Create scalar eigenvalues.",
                    ["x", "lapw1", *flags_parallel(parallel)],
                    expected=[f"{case}.energy_1"],
                    cwd=str(folder),
                )
            )

    if bool(cfg["run_lapwso"]):
        if mode == "spin_soc":
            steps.append(
                Step(
                    "lapwso-up",
                    "Create SOC eigenvalues for spin-polarized calculation; WIEN2k uses -up because SOC mixes spin channels.",
                    ["x", "lapwso", "-up", *flags_parallel(parallel)],
                    expected=[f"{case}.energyso_1"],
                    cwd=str(folder),
                )
            )
        else:
            steps.append(
                Step(
                    "lapwso",
                    "Create SOC eigenvalues.",
                    ["x", "lapwso", *flags_parallel(parallel)],
                    expected=[f"{case}.energyso_1"],
                    cwd=str(folder),
                )
            )

    if bool(cfg["run_gather"]):
        if mode == "spin_scalar":
            for channel in spin_channels:
                steps.append(
                    Step(
                        f"gather-energy-{channel}",
                        f"Gather parallel spin-{channel} energy files.",
                        ["gather_energy.pl", case, f"-{channel}"],
                        expected=[f"{case}.energy{channel}"],
                        cwd=str(folder),
                    )
                )
        elif mode == "spin_soc":
            steps.append(
                Step(
                    "gather-energy-spin-soc",
                    "Gather SOC energy files after spin-polarized SOC step.",
                    ["gather_energy.pl", case, "-up"],
                    expected=[f"{case}.energyso"],
                    cwd=str(folder),
                )
            )
        else:
            steps.append(
                Step(
                    "gather-energy",
                    "Gather parallel energy files; case.inso determines energyso vs energy output.",
                    ["gather_energy.pl", case],
                    expected=[f"{case}.energyso" if mode.endswith("soc") else f"{case}.energy"],
                    cwd=str(folder),
                )
            )

    btp_input_folder = folder
    if mode == "spin_scalar":
        btp_input_folder = folder / f"btp2_input_{spin_channels[0]}"
        steps.append(
            Step(
                "prepare-spin-input",
                "Create safe temporary BoltzTraP2 input folder mapping selected spin energy to case.energy.",
                [sys.executable, __file__, "--_prepare-spin-input", str(folder), case, spin_channels[0], str(btp_input_folder)],
                expected=[str(btp_input_folder / f"{case}.energy")],
                cwd=str(folder),
            )
        )

    if bool(cfg["run_interpolate"]):
        command = [*btp2_common(int(cfg["nworkers"])), "interpolate", "-o", bt2_name, "-e", str(cfg["emin"]), "-E", str(cfg["emax"])]
        if bool(cfg["absolute"]):
            command.append("-a")
        if bool(cfg["derivatives"]):
            command.append("-d")
        if str(cfg.get("kpoints") or ""):
            command.extend(["-k", str(cfg["kpoints"])])
        else:
            command.extend(["-m", str(cfg.get("multiplier") or DEFAULT_MULTIPLIER)])
        command.append("./")
        steps.append(
            Step(
                "btp2-interpolate",
                "Interpolate DFT eigenvalues and save .bt2.",
                command,
                expected=[bt2_name],
                cwd=str(btp_input_folder),
            )
        )

    if bool(cfg["run_integrate"]):
        command = [*btp2_common(int(cfg["nworkers"])), "integrate"]
        command = add_integrate_dope_options(command, cfg)
        command.extend([bt2_name, str(cfg["integrate_temperature"])])
        steps.append(
            Step(
                "btp2-integrate",
                "Compute Onsager transport coefficients from .bt2.",
                command,
                expected=[f"{case}.trace", f"{case}.btj"],
                cwd=str(btp_input_folder),
            )
        )

    if bool(cfg["run_dope"]):
        command = [*btp2_common(int(cfg["nworkers"])), "dope"]
        command = add_integrate_dope_options(command, cfg)
        command.extend([bt2_name, str(cfg["dope_temperature"]), str(cfg["doping"])])
        steps.append(
            Step(
                "btp2-dope",
                "Compute transport coefficients at explicit doping levels.",
                command,
                expected=[f"{case}.dope.trace"],
                cwd=str(btp_input_folder),
            )
        )

    return steps


def prepare_spin_input(src_folder: Path, case: str, channel: str, dst_folder: Path) -> int:
    dst_folder.mkdir(parents=True, exist_ok=True)
    required = [f"{case}.struct", f"{case}.scf"]
    for name in required:
        src = src_folder / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, dst_folder / name)
    energy_src = src_folder / f"{case}.energy{channel}"
    if not energy_src.exists() or energy_src.stat().st_size == 0:
        raise FileNotFoundError(f"Missing nonempty spin energy file: {energy_src}")
    shutil.copy2(energy_src, dst_folder / f"{case}.energy")
    mommat = src_folder / f"{case}.mommat2"
    if mommat.exists():
        shutil.copy2(mommat, dst_folder / mommat.name)
    print(f"Prepared {dst_folder} using {energy_src.name} -> {case}.energy")
    return 0


def archive_outputs(folder: Path, case: str, run_dir: Path) -> list[str]:
    archive_dir = run_dir / "archive_before_run"
    patterns = [
        f"{case}.bt2",
        f"{case}.btj",
        f"{case}.trace",
        f"{case}.condtens",
        f"{case}.halltens",
        f"{case}.dope.trace",
        f"{case}.dope.condtens",
        f"{case}.dope.halltens",
        f"{case}.btj.gz",
    ]
    archived: list[str] = []
    for pattern in patterns:
        path = folder / pattern
        if path.exists():
            archive_dir.mkdir(parents=True, exist_ok=True)
            dst = archive_dir / path.name
            shutil.move(str(path), str(dst))
            archived.append(str(dst))
    return archived


def expected_paths(step: Step) -> list[Path]:
    out: list[Path] = []
    for item in step.expected:
        path = Path(item)
        if not path.is_absolute():
            path = Path(step.cwd) / path
        out.append(path)
    return out


def output_exists(step: Step) -> bool:
    paths = expected_paths(step)
    return bool(paths) and all(path.exists() and path.stat().st_size > 0 for path in paths)


def quote_command(command: list[str]) -> str:
    import shlex

    return " ".join(shlex.quote(part) for part in command)


def run_step(step: Step, log_handle, dry_run: bool) -> int:
    print_header(f"Running Step: {step.name}")
    print(step.description)
    print(f"CWD: {step.cwd}")
    print(f"Command: {quote_command(step.command)}")
    if step.stdin_text:
        print(f"Program input: {step.stdin_text.strip()!r}")
    log_handle.write(f"\n### {step.name}\n")
    log_handle.write(f"CWD: {step.cwd}\n")
    log_handle.write(f"Command: {quote_command(step.command)}\n")
    if step.stdin_text:
        log_handle.write(f"STDIN: {step.stdin_text!r}\n")
    log_handle.flush()
    if dry_run:
        print("DRY RUN: command not executed.")
        return 0
    start_time = time.time()
    process = subprocess.Popen(
        step.command,
        cwd=step.cwd,
        stdin=subprocess.PIPE if step.stdin_text else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR", "/tmp/matplotlib-codex")},
    )
    if step.stdin_text and process.stdin:
        process.stdin.write(step.stdin_text)
        process.stdin.close()
    assert process.stdout is not None
    output_lines: list[str] = []
    for line in process.stdout:
        print(line, end="")
        log_handle.write(line)
        output_lines.append(line)
    rc = process.wait()
    output_text = "".join(output_lines)
    detected_failure = detect_failure_text(output_text)
    log_handle.write(f"\nExit code: {rc}\n")
    if detected_failure:
        log_handle.write(f"Detected failure text: {detected_failure}\n")
    log_handle.flush()
    if rc != 0 or detected_failure:
        if detected_failure:
            print(f"Detected failure text: {detected_failure}")
        print(f"Step failed with exit code {rc}: {step.name}")
        return rc or 1
    missing = []
    for path in expected_paths(step):
        if not path.exists() or path.stat().st_size == 0:
            missing.append(str(path))
        elif path.stat().st_mtime < start_time - 1:
            missing.append(f"{path} (exists but was not updated by this step)")
    if missing:
        print("WARNING: expected output missing or empty:")
        for item in missing:
            print(f"  {item}")
        print("Treating this as a failed step to avoid continuing with stale files.")
        return 1
    else:
        print("Expected outputs found.")
    return 0


def detect_failure_text(output_text: str) -> str:
    checks = [
        "Fortran runtime error",
        "Traceback (most recent call last)",
        "ValueError:",
        "Error termination. Backtrace:",
        "command  ",
    ]
    for needle in checks:
        if needle in output_text:
            if needle == "command  " and " failed" not in output_text:
                continue
            return needle
    for line in output_text.splitlines():
        stripped = line.strip().lower()
        if stripped.startswith("error:") or stripped.startswith("error "):
            return line.strip()
    return ""


def write_command_script(path: Path, steps: list[Step]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("#!/usr/bin/env bash\nset -euo pipefail\n\n")
        for step in steps:
            handle.write(f"# {step.name}: {step.description}\n")
            handle.write(f"cd {quote_command([step.cwd])}\n")
            if step.stdin_text:
                handle.write(f"printf %s {quote_command([step.stdin_text])} | {quote_command(step.command)}\n\n")
            else:
                handle.write(f"{quote_command(step.command)}\n\n")
    path.chmod(0o755)


def write_run_config(run_dir: Path, detection: Detection, cfg: dict[str, object], steps: list[Step], status: list[dict[str, object]]) -> None:
    with (run_dir / "btp2_calculate_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "detection": asdict(detection),
                "config": cfg,
                "steps": [asdict(step) for step in steps],
                "status": status,
            },
            handle,
            indent=2,
        )
    with (run_dir / "status.json").open("w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2)


def write_markdown_report(
    report_path: Path,
    detection: Detection,
    cfg: dict[str, object],
    steps: list[Step],
    status: list[dict[str, object]],
    *,
    title: str = "WIEN2k BoltzTraP2 Stepwise Run Report",
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    status_map = {str(item.get("step")): item for item in status}
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {title}\n\n")
        handle.write(f"- Updated: {datetime.now().isoformat(timespec='seconds')}\n")
        handle.write(f"- Folder: `{detection.folder}`\n")
        handle.write(f"- Case: `{detection.case}`\n")
        handle.write(f"- Recommended mode: `{detection.recommended_mode}`\n")
        handle.write(f"- Selected mode: `{cfg.get('mode', '')}`\n")
        handle.write(f"- Parallel: `{cfg.get('parallel', '')}`\n")
        handle.write(f"- Overwrite policy: `{cfg.get('overwrite_policy', '')}`\n")
        handle.write("\n## Detection\n\n")
        handle.write(f"- SCF spin text: `{detection.scf_spin_text}`\n")
        handle.write(f"- SOC input `case.inso`: `{detection.has_inso}`\n")
        handle.write(f"- SOC seen in `case.scf`: `{detection.soc_in_scf}`\n")
        handle.write(f"- `.machines`/`.processes`: `{detection.has_machines}`\n")
        handle.write(f"- Derivative file `case.mommat2`: `{detection.has_mommat2}`\n")
        handle.write(f"- Existing `.bt2`: `{detection.has_bt2}`\n")
        handle.write(f"- Existing `.trace`: `{detection.has_trace}`\n")
        handle.write(f"- Existing `.dope.trace`: `{detection.has_dope_trace}`\n")
        if detection.notes:
            handle.write("\nNotes:\n")
            for note in detection.notes:
                handle.write(f"- {note}\n")
        handle.write("\n## Chosen Values\n\n")
        for key in sorted(cfg):
            handle.write(f"- `{key}`: `{cfg[key]}`\n")
        handle.write("\n## Steps\n\n")
        if not steps:
            handle.write("No steps have been run yet.\n")
        for i, step in enumerate(steps, 1):
            item = status_map.get(step.name, {})
            handle.write(f"### {i}. {step.name}\n\n")
            handle.write(f"- Description: {step.description}\n")
            handle.write(f"- CWD: `{step.cwd}`\n")
            handle.write(f"- Command: `{quote_command(step.command)}`\n")
            if step.stdin_text:
                handle.write("- Program input:\n\n")
                handle.write("```text\n")
                handle.write(step.stdin_text)
                if not step.stdin_text.endswith("\n"):
                    handle.write("\n")
                handle.write("```\n\n")
            handle.write(f"- Expected outputs: `{', '.join(step.expected)}`\n")
            handle.write(f"- Status: `{item.get('status', 'planned')}`\n")
            if "exit_code" in item:
                handle.write(f"- Exit code: `{item['exit_code']}`\n")
            if "error" in item:
                handle.write(f"- Error: `{item['error']}`\n")
            handle.write("\n")


def run_interactive_stepwise(args: argparse.Namespace, folder: Path, case: str, detection: Detection) -> int:
    print_header("Stepwise Interactive Mode")
    print("The script will ask values for one step, show the exact command, run it, and only then continue.")
    mode = choose(
        "Select workflow mode",
        ["nonspin_scalar", "nonspin_soc", "spin_scalar", "spin_soc"],
        args.mode or detection.recommended_mode,
    )
    spin_channel = args.spin_channel
    if mode.startswith("spin"):
        spin_channel = choose("Select spin channel", ["up", "dn", "both"], spin_channel)
    parallel_default = args.parallel if args.parallel is not None else detection.has_machines
    parallel = ask_yes("Use WIEN2k parallel -p where available?", bool(parallel_default))
    overwrite_policy = choose("Choose overwrite policy for existing outputs", ["archive", "skip", "overwrite"], args.overwrite_policy)

    cfg: dict[str, object] = {
        **parse_noninteractive(args, detection),
        "mode": mode,
        "spin_channel": spin_channel,
        "parallel": parallel,
        "overwrite_policy": overwrite_policy,
    }
    for key in ("run_kgen", "run_lapw1", "run_lapwso", "run_gather", "run_interpolate", "run_integrate", "run_dope"):
        cfg[key] = False

    run_name = args.run_name or f"BoltzTraP2_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = folder / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    steps_done: list[Step] = []
    status: list[dict[str, object]] = []
    report_path = run_dir / "btp2_stepwise_report.md"
    latest_report_path = folder / "btp2_stepwise_report.md"
    write_markdown_report(report_path, detection, cfg, steps_done, status)
    write_markdown_report(latest_report_path, detection, cfg, steps_done, status)
    archived_once = False

    def execute_new_steps(new_steps: list[Step], log_handle) -> bool:
        nonlocal archived_once
        if not new_steps:
            return True
        for step in new_steps:
            print_header(f"Ready To Run: {step.name}")
            print(step.description)
            print(f"CWD: {step.cwd}")
            print(f"Command: {quote_command(step.command)}")
            if step.stdin_text:
                print(f"Program input lines:\n{step.stdin_text.rstrip()}")
            if not ask_yes("Run this step now?", default=True):
                status.append({"step": step.name, "status": "skipped_user"})
                continue
            if cfg["overwrite_policy"] == "archive" and not args.dry_run and not archived_once:
                archived = archive_outputs(folder, case, run_dir)
                archived_once = True
                if archived:
                    print("Archived existing outputs:")
                    for path in archived:
                        print(f"  {path}")
            if cfg["overwrite_policy"] == "skip" and output_exists(step):
                print(f"Skipping {step.name}; expected output already exists.")
                status.append({"step": step.name, "status": "skipped_existing"})
                continue
            steps_done.append(step)
            write_command_script(run_dir / "btp2_commands.sh", steps_done)
            write_run_config(run_dir, detection, cfg, steps_done, status)
            write_markdown_report(report_path, detection, cfg, steps_done, status)
            write_markdown_report(latest_report_path, detection, cfg, steps_done, status)
            rc = run_step(step, log_handle, args.dry_run)
            status_name = "dry_run" if args.dry_run and rc == 0 else "ok" if rc == 0 else "failed"
            status.append({"step": step.name, "status": status_name, "exit_code": rc})
            write_run_config(run_dir, detection, cfg, steps_done, status)
            write_markdown_report(report_path, detection, cfg, steps_done, status)
            write_markdown_report(latest_report_path, detection, cfg, steps_done, status)
            if rc != 0:
                print(f"Markdown report: {report_path}")
                print(f"Latest report copy: {latest_report_path}")
                return False
        return True

    with (run_dir / "btp2_run.log").open("w", encoding="utf-8") as log_handle:
        log_handle.write(f"Started: {datetime.now().isoformat(timespec='seconds')}\n")

        print_header("Step 1: kgen")
        print("x kgen prepares the dense WIEN2k k mesh. It asks for number of k-points, then shift option.")
        if ask_yes("Run x kgen?", default=args.run_kgen):
            cfg.update({"run_kgen": True, "kgen_input": ask("kgen values: number-of-kpoints shift(0/1)", " ".join(normalize_kgen_input(args.kgen_input).split()))})
            if not execute_new_steps(make_steps(folder, case, cfg), log_handle):
                return 1
            cfg["run_kgen"] = False

        print_header("Step 2: lapw1")
        print("x lapw1 creates scalar eigenvalues on the dense k mesh.")
        if ask_yes("Run x lapw1?", default=args.run_lapw1):
            cfg["run_lapw1"] = True
            if not execute_new_steps(make_steps(folder, case, cfg), log_handle):
                return 1
            cfg["run_lapw1"] = False

        if mode.endswith("soc"):
            print_header("Step 3: lapwso")
            print("x lapwso creates SOC eigenvalues. For spin-polarized SOC WIEN2k normally uses -up.")
            if ask_yes("Run x lapwso?", default=args.run_lapwso):
                cfg["run_lapwso"] = True
                if not execute_new_steps(make_steps(folder, case, cfg), log_handle):
                    return 1
                cfg["run_lapwso"] = False

        print_header("Step 4: gather_energy.pl")
        print("gather_energy.pl joins parallel energy files. If case.inso exists, it writes case.energyso.")
        if ask_yes("Run gather_energy.pl?", default=args.run_gather):
            cfg["run_gather"] = True
            if not execute_new_steps(make_steps(folder, case, cfg), log_handle):
                return 1
            cfg["run_gather"] = False

        print_header("Step 5: btp2 interpolate")
        print("This creates case.bt2. Choose either multiplier -m or kpoints -k, not both.")
        if ask_yes("Run btp2 interpolate?", default=args.run_interpolate):
            cfg["nworkers"] = int(ask("btp2 workers", str(args.nworkers), lambda x: x.isdigit() and int(x) > 0))
            cfg["emin"] = ask("Emin in Ha", args.emin, require_float)
            cfg["emax"] = ask("Emax in Ha", args.emax, require_float)
            cfg["absolute"] = ask_yes("Use absolute energy window (-a)?", args.absolute)
            derivative_default = args.derivatives and detection.has_mommat2
            cfg["derivatives"] = ask_yes("Use derivatives (-d)? Only choose yes if case.mommat2 exists.", derivative_default)
            maybe_disable_derivatives(cfg, detection, interactive=True)
            mesh_choice = choose("Interpolation mesh control", ["multiplier", "kpoints"], "multiplier")
            if mesh_choice == "multiplier":
                cfg["multiplier"] = ask("Multiplier -m", args.multiplier or DEFAULT_MULTIPLIER)
                cfg["kpoints"] = ""
            else:
                cfg["kpoints"] = ask("Kpoints -k", args.kpoints or "")
                cfg["multiplier"] = ""
            cfg["run_interpolate"] = True
            if not execute_new_steps(make_steps(folder, case, cfg), log_handle):
                return 1
            cfg["run_interpolate"] = False

        print_header("Step 6: btp2 integrate")
        print("This creates .trace/.btj transport outputs versus temperature and chemical potential.")
        if ask_yes("Run btp2 integrate?", default=args.run_integrate):
            cfg["integrate_temperature"] = ask("Integrate temperature", args.integrate_temperature)
            cfg["bins"] = ask("DOS bins -b (blank for default)", str(cfg.get("bins") or ""))
            cfg["scissor"] = ask("Scissor -s in eV (blank for none)", str(cfg.get("scissor") or ""))
            cfg["transport_model"] = choose("Transport model", ["default", "tau", "lambda"], str(cfg.get("transport_model") or "default"))
            cfg["prefix"] = ask("Output prefix -p (blank for default)", str(cfg.get("prefix") or ""))
            cfg["run_integrate"] = True
            if not execute_new_steps(make_steps(folder, case, cfg), log_handle):
                return 1
            cfg["run_integrate"] = False

        print_header("Step 7: btp2 dope")
        print("This creates doping-dependent transport outputs. Doping units are 1/cm^3.")
        if ask_yes("Run btp2 dope?", default=args.run_dope):
            cfg["dope_temperature"] = ask("Dope temperature", args.dope_temperature)
            cfg["doping"] = ask("Doping levels", args.doping)
            cfg["run_dope"] = True
            if not execute_new_steps(make_steps(folder, case, cfg), log_handle):
                return 1
            cfg["run_dope"] = False

        log_handle.write(f"Finished: {datetime.now().isoformat(timespec='seconds')}\n")

    write_command_script(run_dir / "btp2_commands.sh", steps_done)
    write_run_config(run_dir, detection, cfg, steps_done, status)
    write_markdown_report(report_path, detection, cfg, steps_done, status)
    write_markdown_report(latest_report_path, detection, cfg, steps_done, status)
    print_header("Finished")
    print(f"Log: {run_dir / 'btp2_run.log'}")
    print(f"Status: {run_dir / 'status.json'}")
    print(f"Markdown report: {report_path}")
    print(f"Latest report copy: {latest_report_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive WIEN2k/BoltzTraP2 runner for .bt2, .trace, and .dope.trace calculations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  DFT wien2k_btp2_calculate --folder /home/shahi/WIEN2k/ZrTe5_Amb_Transport --dry-run\n"
            "  DFT wien2k_btp2_calculate --folder . --non-interactive --mode nonspin_soc --dry-run\n"
            "  DFT wien2k_btp2_calculate --folder . --non-interactive --mode nonspin_soc --yes\n"
            "\n"
            "Default non-spin SOC sequence mirrors the GUI:\n"
            "  x kgen -p  with input '5000 1'\n"
            "  x lapw1 -p\n"
            "  x lapwso -p\n"
            "  gather_energy.pl case\n"
            "  btp2 -vv -n 8 interpolate -o case.bt2 -e -0.2 -E 0.2 -m 5 ./\n"
            "  btp2 -vv -n 8 integrate case.bt2 10:300:10\n"
            "  btp2 -vv -n 8 dope case.bt2 50:400:10 1e+18,1e+17,1e+16,1e+15,-1e+17,-1e+16,-1e+15,-1e+18\n"
        ),
    )
    parser.add_argument("--folder", default=".", help="WIEN2k calculation folder.")
    parser.add_argument("--case", default=None, help="WIEN2k case name. Auto-detected from *.struct if omitted.")
    parser.add_argument("--mode", choices=["nonspin_scalar", "nonspin_soc", "spin_scalar", "spin_soc"], default=None)
    parser.add_argument("--spin-channel", choices=["up", "dn", "both"], default="up")
    parser.add_argument("--parallel", dest="parallel", action="store_true", default=None, help="Force WIEN2k -p.")
    parser.add_argument("--serial", dest="parallel", action="store_false", help="Disable WIEN2k -p.")
    parser.add_argument("--run-kgen", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kgen-input", default=DEFAULT_KGEN_INPUT)
    parser.add_argument("--run-lapw1", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-lapwso", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-gather", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-interpolate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-integrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-dope", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nworkers", type=int, default=DEFAULT_NWORKERS)
    parser.add_argument("--emin", default=DEFAULT_EMIN)
    parser.add_argument("--emax", default=DEFAULT_EMAX)
    parser.add_argument("--absolute", action="store_true")
    parser.add_argument("--derivatives", action="store_true")
    parser.add_argument("--kpoints", default="")
    parser.add_argument("--multiplier", default=DEFAULT_MULTIPLIER)
    parser.add_argument("--integrate-temperature", default=DEFAULT_INTEGRATE_T)
    parser.add_argument("--dope-temperature", default=DEFAULT_DOPE_T)
    parser.add_argument("--doping", default=DEFAULT_DOPING)
    parser.add_argument("--bins", default="")
    parser.add_argument("--scissor", default="")
    parser.add_argument("--transport-model", choices=["default", "tau", "lambda"], default="default")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--overwrite-policy", choices=["archive", "skip", "overwrite"], default="archive")
    parser.add_argument("--non-interactive", action="store_true", help="Use CLI/default values without prompts.")
    parser.add_argument("--yes", action="store_true", help="Do not ask final confirmation.")
    parser.add_argument("--dry-run", action="store_true", help="Print/log commands but do not execute them.")
    parser.add_argument("--run-name", default=None, help="Run log folder name. Default: BoltzTraP2_run_TIMESTAMP.")
    parser.add_argument("--_prepare-spin-input", nargs=4, metavar=("SRC", "CASE", "CHANNEL", "DST"), help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args._prepare_spin_input:
        src, case, channel, dst = args._prepare_spin_input
        return prepare_spin_input(Path(src).resolve(), case, channel, Path(dst).resolve())

    folder = Path(args.folder).expanduser().resolve()
    ensure_environment(folder)
    case, _ = find_case(folder, args.case)
    detection = detect_folder(folder, case)
    explain_workflow()
    print_detection(detection)
    if not args.non_interactive:
        return run_interactive_stepwise(args, folder, case, detection)
    cfg = parse_noninteractive(args, detection)
    maybe_disable_derivatives(cfg, detection, interactive=False)
    if cfg["mode"].endswith("soc") and not detection.has_inso:
        print("WARNING: SOC mode selected but case.inso was not detected.")
    if cfg["parallel"] and not detection.has_machines:
        print("WARNING: parallel -p selected but no .machines/.processes file was detected.")

    run_name = args.run_name or f"BoltzTraP2_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = folder / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    steps = make_steps(folder, case, cfg)
    write_command_script(run_dir / "btp2_commands.sh", steps)
    status: list[dict[str, object]] = []
    report_path = run_dir / "btp2_stepwise_report.md"
    latest_report_path = folder / "btp2_stepwise_report.md"
    write_run_config(run_dir, detection, cfg, steps, status)
    write_markdown_report(report_path, detection, cfg, steps, status, title="WIEN2k BoltzTraP2 Run Report")
    write_markdown_report(latest_report_path, detection, cfg, steps, status, title="WIEN2k BoltzTraP2 Latest Run Report")

    print_header("Planned Commands")
    for i, step in enumerate(steps, 1):
        stdin = f"  input={step.stdin_text.strip()!r}" if step.stdin_text else ""
        print(f"{i}. [{step.name}] cd {step.cwd} ; {quote_command(step.command)}{stdin}")
    print(f"\nRun directory: {run_dir}")
    print(f"Command script: {run_dir / 'btp2_commands.sh'}")

    if not args.yes:
        if not ask_yes("Proceed with these steps?", default=False):
            print("Stopped before execution.")
            return 0

    if cfg["overwrite_policy"] == "archive" and not args.dry_run:
        archived = archive_outputs(folder, case, run_dir)
        if archived:
            print("Archived existing outputs:")
            for path in archived:
                print(f"  {path}")

    with (run_dir / "btp2_run.log").open("w", encoding="utf-8") as log_handle:
        log_handle.write(f"Started: {datetime.now().isoformat(timespec='seconds')}\n")
        for step in steps:
            if cfg["overwrite_policy"] == "skip" and output_exists(step):
                print(f"Skipping {step.name}; expected output already exists.")
                status.append({"step": step.name, "status": "skipped_existing"})
                continue
            rc = run_step(step, log_handle, args.dry_run)
            status_name = "dry_run" if args.dry_run and rc == 0 else "ok" if rc == 0 else "failed"
            status.append({"step": step.name, "status": status_name, "exit_code": rc})
            write_run_config(run_dir, detection, cfg, steps, status)
            write_markdown_report(report_path, detection, cfg, steps, status, title="WIEN2k BoltzTraP2 Run Report")
            write_markdown_report(latest_report_path, detection, cfg, steps, status, title="WIEN2k BoltzTraP2 Latest Run Report")
            if rc != 0:
                return rc
        log_handle.write(f"Finished: {datetime.now().isoformat(timespec='seconds')}\n")

    print_header("Finished")
    if args.dry_run:
        print("Dry-run complete; no calculation commands were executed.")
    else:
        print("All selected steps completed.")
    print(f"Log: {run_dir / 'btp2_run.log'}")
    print(f"Status: {run_dir / 'status.json'}")
    print(f"Markdown report: {report_path}")
    print(f"Latest report copy: {latest_report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
