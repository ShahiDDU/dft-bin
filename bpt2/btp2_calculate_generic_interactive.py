#!/usr/bin/env python3
"""Generic BoltzTraP2 calculation runner for completed VASP/QE folders.

This runner intentionally does not launch DFT eigenvalue calculations. It only
runs portable BoltzTraP2 steps:

    btp2 interpolate
    btp2 integrate
    btp2 dope

Use the WIEN2k-specific runner when `x kgen`, `x lapw1`, `x lapwso`, or
`gather_energy.pl` are required.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable


DEFAULT_NWORKERS = 8
DEFAULT_EMIN = "-0.2"
DEFAULT_EMAX = "0.2"
DEFAULT_MULTIPLIER = "5"
DEFAULT_INTEGRATE_T = "10:300:10"
DEFAULT_DOPE_T = "50:400:10"
DEFAULT_DOPING = "1e+18,1e+17,1e+16,1e+15,-1e+17,-1e+16,-1e+15,-1e+18"


def target_btp2_env() -> str:
    return os.environ.get("DFT_BTP2_ENV") or os.environ.get("BTP2_CONDA_ENV") or "btp2-src"


def ensure_btp2_conda_env() -> None:
    target_env = target_btp2_env()
    if os.environ.get("CONDA_DEFAULT_ENV") == target_env:
        return
    if os.environ.get("BTP2_GENERIC_CALC_NO_CONDA_REEXEC") == "1":
        return
    conda = shutil.which("conda")
    if not conda:
        return
    os.environ["BTP2_GENERIC_CALC_NO_CONDA_REEXEC"] = "1"
    os.execvp(conda, [conda, "run", "-n", target_env, "python", __file__, *sys.argv[1:]])


ensure_btp2_conda_env()


@dataclass
class Detection:
    folder: str
    input_dir: str
    case: str
    code_guess: str
    markers: list[str]
    has_bt2: bool
    has_btj: bool
    has_trace: bool
    has_dope_trace: bool
    notes: list[str] = field(default_factory=list)


@dataclass
class Step:
    name: str
    description: str
    command: list[str]
    cwd: str
    expected: list[str] = field(default_factory=list)


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def quote_command(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value if value else default


def ask_yes(prompt: str, default: bool = True) -> bool:
    suffix = "Y/n" if default else "y/N"
    while True:
        value = input(f"{prompt} [{suffix}]: ").strip().lower()
        if not value:
            return default
        if value in {"y", "yes"}:
            return True
        if value in {"n", "no"}:
            return False
        print("Answer yes or no.")


def choose(prompt: str, choices: list[str], default: str) -> str:
    print(prompt)
    for index, item in enumerate(choices, 1):
        mark = " (default)" if item == default else ""
        print(f"  {index}. {item}{mark}")
    while True:
        value = input("Choose number or value: ").strip()
        if not value:
            return default
        if value.isdigit() and 1 <= int(value) <= len(choices):
            return choices[int(value) - 1]
        if value in choices:
            return value
        print("Invalid choice.")


def require_float(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def infer_case(folder: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    if (folder / "vasprun.xml").exists():
        return folder.name
    for path in sorted(folder.glob("*.bt2")):
        return path.stem
    for path in sorted(folder.glob("*.xml")):
        if path.name not in {"data-file-schema.xml"}:
            return path.stem
    return folder.name


def detect_folder(folder: Path, input_dir: Path, case: str) -> Detection:
    markers: list[str] = []
    code_guess = "unknown"
    for name in ("vasprun.xml", "OUTCAR", "EIGENVAL", "KPOINTS"):
        if (input_dir / name).exists():
            markers.append(name)
    if "vasprun.xml" in markers or "OUTCAR" in markers:
        code_guess = "vasp"
    qe_markers = sorted(input_dir.glob("*.save")) + sorted(input_dir.glob("*.xml"))
    for marker in qe_markers[:8]:
        markers.append(marker.name)
    if any(m.endswith(".save") for m in markers) or any(m.endswith(".xml") for m in markers):
        if code_guess == "unknown":
            code_guess = "qe"

    prefix = folder / case
    notes: list[str] = []
    if code_guess == "unknown":
        notes.append(
            "No obvious VASP/QE markers detected. BoltzTraP2 may still work if the directory is readable by DFTData."
        )
    if (input_dir / f"{case}.bt2").exists():
        notes.append("A .bt2 file already exists in the input directory; choose skip/overwrite/archive carefully.")
    return Detection(
        folder=str(folder),
        input_dir=str(input_dir),
        case=case,
        code_guess=code_guess,
        markers=markers,
        has_bt2=(prefix.with_suffix(".bt2")).exists(),
        has_btj=(prefix.with_suffix(".btj")).exists(),
        has_trace=(prefix.with_suffix(".trace")).exists(),
        has_dope_trace=(folder / f"{case}.dope.trace").exists(),
        notes=notes,
    )


def explain_workflow() -> None:
    print_header("Generic BoltzTraP2 Calculation Runner")
    print("This script is for already completed VASP/QE transport input folders.")
    print("It does not run VASP, QE, WIEN2k, k-mesh generation, or eigenvalue calculations.")
    print("\nPortable steps:")
    print("  btp2 interpolate : reads DFT outputs and creates case.bt2")
    print("  btp2 integrate   : creates case.btj, case.trace, case.condtens, case.halltens")
    print("  btp2 dope        : creates case.dope.trace and doping tensor outputs")
    print("\nImportant:")
    print("  btp2 plot reads .btj, not .bt2. Use *_btp2_btj_plot after integrate.")
    print("  If interpolate fails, inspect whether the VASP/QE folder has the files BoltzTraP2 expects.")


def print_detection(detection: Detection) -> None:
    print_header("Detected State")
    print(f"Output folder       : {detection.folder}")
    print(f"DFT input directory : {detection.input_dir}")
    print(f"Case/output prefix  : {detection.case}")
    print(f"Code guess          : {detection.code_guess}")
    print(f"Markers             : {', '.join(detection.markers) if detection.markers else '(none)'}")
    print(f"Existing outputs    : bt2={detection.has_bt2}, btj={detection.has_btj}, trace={detection.has_trace}, dope.trace={detection.has_dope_trace}")
    for note in detection.notes:
        print(f"Note: {note}")


def parse_bool_defaults(args: argparse.Namespace) -> dict[str, object]:
    return {
        "run_interpolate": args.interpolate,
        "run_integrate": args.integrate,
        "run_dope": args.dope,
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


def interactive_config(args: argparse.Namespace) -> dict[str, object]:
    cfg = parse_bool_defaults(args)
    print_header("Choose BoltzTraP2 Steps")
    cfg["run_interpolate"] = ask_yes("Run btp2 interpolate to create .bt2?", bool(cfg["run_interpolate"]))
    cfg["run_integrate"] = ask_yes("Run btp2 integrate to create .btj/.trace?", bool(cfg["run_integrate"]))
    cfg["run_dope"] = ask_yes("Run btp2 dope for explicit carrier concentrations?", bool(cfg["run_dope"]))

    print_header("Interpolate Options")
    print("Examples:")
    print("  Workers: 8")
    print("  Energy window: Emin=-0.2, Emax=0.2 Ha")
    print("  Mesh: multiplier=5 OR kpoints=20000, not both")
    cfg["nworkers"] = int(ask("btp2 workers", str(cfg["nworkers"])))
    cfg["emin"] = ask("Emin in Ha", str(cfg["emin"]))
    cfg["emax"] = ask("Emax in Ha", str(cfg["emax"]))
    cfg["absolute"] = ask_yes("Use absolute energy window (-a)?", bool(cfg["absolute"]))
    cfg["derivatives"] = ask_yes("Use derivatives (-d)? Only yes if derivative info exists", bool(cfg["derivatives"]))
    mesh = choose("Interpolation mesh control", ["multiplier", "kpoints"], "kpoints" if cfg["kpoints"] else "multiplier")
    if mesh == "multiplier":
        cfg["multiplier"] = ask("Multiplier -m", str(cfg["multiplier"] or DEFAULT_MULTIPLIER))
        cfg["kpoints"] = ""
    else:
        cfg["kpoints"] = ask("Kpoints -k", str(cfg["kpoints"] or ""))
        cfg["multiplier"] = ""

    print_header("Integrate/Dope Options")
    print("Temperature examples: 300 or 10:300:10 or 100,200,300")
    print(f"Doping example: {DEFAULT_DOPING}")
    cfg["integrate_temperature"] = ask("Integrate temperature grid", str(cfg["integrate_temperature"]))
    cfg["dope_temperature"] = ask("Dope temperature grid", str(cfg["dope_temperature"]))
    cfg["doping"] = ask("Doping levels [1/cm^3]", str(cfg["doping"]))
    cfg["bins"] = ask("DOS bins -b (blank = default)", str(cfg["bins"] or ""))
    cfg["scissor"] = ask("Scissor gap -s in eV (blank = none)", str(cfg["scissor"] or ""))
    cfg["transport_model"] = choose("Transport model", ["default", "tau", "lambda"], str(cfg["transport_model"]))
    cfg["prefix"] = ask("Output prefix -p (blank = case name)", str(cfg["prefix"] or ""))
    cfg["overwrite_policy"] = choose("Existing output policy", ["archive", "skip", "overwrite"], str(cfg["overwrite_policy"]))
    return cfg


def btp2_common(nworkers: int) -> list[str]:
    return ["btp2", "-vv", "-n", str(nworkers)]


def add_integrate_options(command: list[str], cfg: dict[str, object]) -> list[str]:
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


def make_steps(folder: Path, input_dir: Path, case: str, cfg: dict[str, object]) -> list[Step]:
    steps: list[Step] = []
    output_prefix = str(cfg.get("prefix") or case)
    # Some BoltzTraP2 builds ignore -p for `dope` and derive the output stem
    # from the input .bt2 file. Use a prefixed .bt2 whenever a prefix is set.
    bt2_name = f"{output_prefix}.bt2"
    input_arg = "./" if input_dir.resolve() == folder.resolve() else str(input_dir)

    if bool(cfg["run_interpolate"]):
        command = [*btp2_common(int(cfg["nworkers"])), "interpolate", "-o", bt2_name, "-e", str(cfg["emin"]), "-E", str(cfg["emax"])]
        if bool(cfg.get("absolute")):
            command.append("-a")
        if bool(cfg.get("derivatives")):
            command.append("-d")
        if str(cfg.get("kpoints") or ""):
            command.extend(["-k", str(cfg["kpoints"])])
        else:
            command.extend(["-m", str(cfg.get("multiplier") or DEFAULT_MULTIPLIER)])
        command.append(input_arg)
        steps.append(
            Step(
                name="btp2-interpolate",
                description="Read DFT outputs and create the interpolation file .bt2.",
                command=command,
                cwd=str(folder),
                expected=[bt2_name],
            )
        )

    if bool(cfg["run_integrate"]):
        command = [*btp2_common(int(cfg["nworkers"])), "integrate"]
        add_integrate_options(command, cfg)
        command.extend([bt2_name, str(cfg["integrate_temperature"])])
        steps.append(
            Step(
                name="btp2-integrate",
                description="Create .btj/.trace Onsager transport outputs from .bt2.",
                command=command,
                cwd=str(folder),
                expected=[f"{output_prefix}.btj", f"{output_prefix}.trace"],
            )
        )

    if bool(cfg["run_dope"]):
        command = [*btp2_common(int(cfg["nworkers"])), "dope"]
        add_integrate_options(command, cfg)
        command.extend([bt2_name, str(cfg["dope_temperature"]), str(cfg["doping"])])
        steps.append(
            Step(
                name="btp2-dope",
                description="Create doping-dependent transport outputs from .bt2.",
                command=command,
                cwd=str(folder),
                expected=[f"{output_prefix}.dope.trace"],
            )
        )
    return steps


def expected_paths(step: Step) -> list[Path]:
    return [Path(item) if Path(item).is_absolute() else Path(step.cwd) / item for item in step.expected]


def output_exists(step: Step) -> bool:
    paths = expected_paths(step)
    return bool(paths) and all(path.exists() and path.stat().st_size > 0 for path in paths)


def detect_failure_text(output_text: str) -> str:
    checks = [
        "Traceback (most recent call last)",
        "ValueError:",
        "RuntimeError:",
        "Error:",
        "error:",
        "No such file",
        "failed",
    ]
    for needle in checks:
        if needle in output_text:
            return needle
    return ""


def run_step(step: Step, log_handle, dry_run: bool) -> int:
    print_header(f"Running Step: {step.name}")
    print(step.description)
    print(f"CWD: {step.cwd}")
    print(f"Command: {quote_command(step.command)}")
    log_handle.write(f"\n### {step.name}\n")
    log_handle.write(f"CWD: {step.cwd}\n")
    log_handle.write(f"Command: {quote_command(step.command)}\n")
    log_handle.flush()
    if dry_run:
        print("DRY RUN: command not executed.")
        return 0
    start_time = time.time()
    process = subprocess.Popen(
        step.command,
        cwd=step.cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR", "/tmp/matplotlib-codex")},
    )
    assert process.stdout is not None
    lines: list[str] = []
    for line in process.stdout:
        print(line, end="")
        log_handle.write(line)
        lines.append(line)
    rc = process.wait()
    output_text = "".join(lines)
    failure = detect_failure_text(output_text)
    log_handle.write(f"\nExit code: {rc}\n")
    if failure:
        log_handle.write(f"Detected failure text: {failure}\n")
    log_handle.flush()
    if rc != 0 or failure:
        if failure:
            print(f"Detected failure text: {failure}")
        print(f"Step failed: {step.name}")
        return rc or 1
    missing: list[str] = []
    for path in expected_paths(step):
        if not path.exists() or path.stat().st_size == 0:
            missing.append(str(path))
        elif path.stat().st_mtime < start_time - 1:
            missing.append(f"{path} (exists but was not updated by this step)")
    if missing:
        print("Expected output missing/stale; stopping to avoid using old files:")
        for item in missing:
            print(f"  {item}")
        return 1
    print("Expected outputs found.")
    return 0


def archive_outputs(folder: Path, case: str, output_prefix: str, run_dir: Path) -> list[str]:
    archive_dir = run_dir / "archive_before_run"
    names = {
        f"{case}.bt2",
        f"{case}.btj",
        f"{case}.trace",
        f"{case}.condtens",
        f"{case}.halltens",
        f"{case}.dope.trace",
        f"{case}.dope.condtens",
        f"{case}.dope.halltens",
        f"{output_prefix}.btj",
        f"{output_prefix}.bt2",
        f"{output_prefix}.trace",
        f"{output_prefix}.condtens",
        f"{output_prefix}.halltens",
        f"{output_prefix}.dope.trace",
        f"{output_prefix}.dope.condtens",
        f"{output_prefix}.dope.halltens",
    }
    archived: list[str] = []
    for name in sorted(names):
        path = folder / name
        if path.exists():
            archive_dir.mkdir(parents=True, exist_ok=True)
            dst = archive_dir / path.name
            shutil.move(str(path), str(dst))
            archived.append(str(dst))
    return archived


def prepare_prefixed_bt2(folder: Path, case: str, cfg: dict[str, object]) -> None:
    output_prefix = str(cfg.get("prefix") or "")
    if not output_prefix or output_prefix == case or bool(cfg["run_interpolate"]):
        return
    if not (bool(cfg["run_integrate"]) or bool(cfg["run_dope"])):
        return
    src = folder / f"{case}.bt2"
    dst = folder / f"{output_prefix}.bt2"
    if dst.exists() and dst.stat().st_size > 0:
        return
    if not src.exists() or src.stat().st_size == 0:
        raise FileNotFoundError(f"Cannot prepare prefixed BoltzTraP2 input; missing source .bt2: {src}")
    shutil.copy2(src, dst)


def write_command_script(path: Path, steps: list[Step]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("#!/usr/bin/env bash\nset -euo pipefail\n\n")
        handle.write("export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib-codex}\n\n")
        for step in steps:
            handle.write(f"# {step.name}: {step.description}\n")
            handle.write(f"cd {shlex.quote(step.cwd)}\n")
            handle.write(f"{quote_command(step.command)}\n\n")
    path.chmod(0o755)


def write_report(report_path: Path, detection: Detection, cfg: dict[str, object], steps: list[Step], status: list[dict[str, object]]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    status_map = {str(item.get("step")): item for item in status}
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write("# Generic BoltzTraP2 Calculation Report\n\n")
        handle.write(f"- Updated: {datetime.now().isoformat(timespec='seconds')}\n")
        handle.write(f"- Output folder: `{detection.folder}`\n")
        handle.write(f"- DFT input directory: `{detection.input_dir}`\n")
        handle.write(f"- Case/output prefix: `{detection.case}`\n")
        handle.write(f"- Code guess: `{detection.code_guess}`\n")
        handle.write(f"- Markers: `{', '.join(detection.markers) if detection.markers else '(none)'}`\n")
        handle.write(f"- Overwrite policy: `{cfg.get('overwrite_policy')}`\n")
        handle.write("\n## Chosen Values\n\n")
        for key in sorted(cfg):
            handle.write(f"- `{key}`: `{cfg[key]}`\n")
        handle.write("\n## Steps\n\n")
        for index, step in enumerate(steps, 1):
            item = status_map.get(step.name, {})
            handle.write(f"### {index}. {step.name}\n\n")
            handle.write(f"- Description: {step.description}\n")
            handle.write(f"- CWD: `{step.cwd}`\n")
            handle.write(f"- Command: `{quote_command(step.command)}`\n")
            handle.write(f"- Expected outputs: `{', '.join(step.expected)}`\n")
            handle.write(f"- Status: `{item.get('status', 'planned')}`\n")
            if "exit_code" in item:
                handle.write(f"- Exit code: `{item['exit_code']}`\n")
            handle.write("\n")
        handle.write("## Usage Notes\n\n")
        handle.write("- This runner does not run VASP/QE/WIEN2k eigenvalue calculations.\n")
        handle.write("- Use `*_btp2_btj_plot --btj <case.btj>` after `btp2-integrate` succeeds.\n")
        handle.write("- Use `*_btp2_doping_plot --trace <case.dope.trace>` after `btp2-dope` succeeds.\n")


def write_json(path: Path, detection: Detection, cfg: dict[str, object], steps: list[Step], status: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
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


def execute(args: argparse.Namespace, folder: Path, input_dir: Path, case: str, detection: Detection, cfg: dict[str, object]) -> int:
    run_name = args.run_name or f"BoltzTraP2_generic_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = folder / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    prepare_prefixed_bt2(folder, case, cfg)
    steps = make_steps(folder, input_dir, case, cfg)
    status: list[dict[str, object]] = []
    output_prefix = str(cfg.get("prefix") or case)
    report_path = run_dir / "btp2_generic_calculate_report.md"
    latest_report_path = folder / "btp2_generic_calculate_report.md"
    write_command_script(run_dir / "btp2_commands.sh", steps)
    write_json(run_dir / "btp2_generic_config.json", detection, cfg, steps, status)
    write_report(report_path, detection, cfg, steps, status)
    write_report(latest_report_path, detection, cfg, steps, status)

    archived_once = False
    with (run_dir / "btp2_run.log").open("w", encoding="utf-8") as log_handle:
        for step in steps:
            if str(cfg["overwrite_policy"]) == "skip" and output_exists(step):
                print(f"Skipping {step.name}; expected output already exists.")
                status.append({"step": step.name, "status": "skipped_existing"})
                continue
            if str(cfg["overwrite_policy"]) == "archive" and not archived_once and not args.dry_run:
                archived = archive_outputs(folder, case, output_prefix, run_dir)
                archived_once = True
                if archived:
                    print("Archived old outputs:")
                    for path in archived:
                        print(f"  {path}")
            if args.interactive and not ask_yes(f"Run {step.name} now?", default=True):
                status.append({"step": step.name, "status": "skipped_user"})
                continue
            rc = run_step(step, log_handle, args.dry_run)
            status_name = "dry_run" if args.dry_run and rc == 0 else "ok" if rc == 0 else "failed"
            status.append({"step": step.name, "status": status_name, "exit_code": rc})
            write_json(run_dir / "btp2_generic_config.json", detection, cfg, steps, status)
            write_report(report_path, detection, cfg, steps, status)
            write_report(latest_report_path, detection, cfg, steps, status)
            if rc != 0:
                print(f"Report: {report_path}")
                return rc

    print(f"Run folder: {run_dir}")
    print(f"Report: {report_path}")
    print(f"Latest report copy: {latest_report_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generic VASP/QE BoltzTraP2 interpolate/integrate/dope runner.")
    parser.add_argument("--folder", default=".", help="Output/run folder. Default: current directory.")
    parser.add_argument("--input-dir", default="", help="DFT input directory read by btp2 interpolate. Default: --folder.")
    parser.add_argument("--case", default="", help="Output prefix/case name. Default: folder name or existing .bt2 stem.")
    parser.add_argument("--run-name", default="", help="Run subfolder name.")
    parser.add_argument("--interactive", action="store_true", help="Ask for values and confirm each step.")
    parser.add_argument("--non-interactive", action="store_true", help="Do not ask questions.")
    parser.add_argument("--dry-run", action="store_true", help="Write commands/report but do not run btp2.")
    parser.add_argument("--interpolate", action=argparse.BooleanOptionalAction, default=True, help="Run btp2 interpolate.")
    parser.add_argument("--integrate", action=argparse.BooleanOptionalAction, default=True, help="Run btp2 integrate.")
    parser.add_argument("--dope", action=argparse.BooleanOptionalAction, default=True, help="Run btp2 dope.")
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
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.nworkers < 1:
        parser.error("--nworkers must be >= 1")
    if args.kpoints and args.multiplier:
        # Prefer explicit kpoints when both are provided.
        args.multiplier = ""
    for value, name in ((args.emin, "--emin"), (args.emax, "--emax")):
        if not require_float(str(value)):
            parser.error(f"{name} must be a number")
    if not args.non_interactive and sys.stdin.isatty() and not any(a in sys.argv[1:] for a in ("--dry-run", "--non-interactive")):
        args.interactive = True

    folder = Path(args.folder).expanduser().resolve()
    input_dir = Path(args.input_dir).expanduser().resolve() if args.input_dir else folder
    if not folder.exists():
        parser.error(f"Folder does not exist: {folder}")
    if not input_dir.exists():
        parser.error(f"Input directory does not exist: {input_dir}")
    case = infer_case(folder, args.case or None)
    detection = detect_folder(folder, input_dir, case)
    explain_workflow()
    print_detection(detection)
    cfg = interactive_config(args) if args.interactive else parse_bool_defaults(args)
    steps = make_steps(folder, input_dir, case, cfg)
    if not steps:
        parser.error("No steps selected. Enable --interpolate, --integrate, or --dope.")
    print_header("Commands To Be Used")
    for step in steps:
        print(f"{step.name}: {quote_command(step.command)}")
    return execute(args, folder, input_dir, case, detection, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
