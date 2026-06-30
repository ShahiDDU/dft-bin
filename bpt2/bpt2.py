#!/usr/bin/env python3
"""
bpt2_transport_helper.py

Interactive workflow assistant for BoltzTraP2 transport calculations with
VASP, Quantum ESPRESSO, or WIEN2k. It can:

1. Ask for workflow settings interactively.
2. Generate:
   - a JSON config file,
   - a runnable shell script for BoltzTraP2,
   - optional backend-specific template inputs/checklists.
3. Postprocess BoltzTraP2 outputs into plot-ready .dat files.

Design goals:
- Standard-library only.
- Conservative command generation.
- Robust text parsing for .trace/.dope.trace/.condtens tables.
- Easy to adapt to local cluster/job-script workflows.

This helper does not run DFT itself. It assumes the DFT outputs already exist
in a directory that BoltzTraP2 can read.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import shlex
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

RY_TO_EV = 13.605693009
HA_TO_EV = 27.211386245988


# ---------------------------- prompt helpers ---------------------------- #

def prompt_str(message: str, default: Optional[str] = None, allow_empty: bool = False) -> str:
    while True:
        suffix = f" [{default}]" if default is not None else ""
        value = input(f"{message}{suffix}: ").strip()
        if value:
            return value
        if default is not None:
            return default
        if allow_empty:
            return ""
        print("Please enter a value.")


def prompt_choice(message: str, choices: Sequence[str], default: Optional[str] = None) -> str:
    choices_l = [c.lower() for c in choices]
    while True:
        value = prompt_str(message + f" ({'/'.join(choices)})", default=default)
        if value.lower() in choices_l:
            return choices[choices_l.index(value.lower())]
        print(f"Choose one of: {', '.join(choices)}")


def prompt_int(message: str, default: Optional[int] = None, minimum: Optional[int] = None) -> int:
    while True:
        raw = prompt_str(message, default=None if default is None else str(default))
        try:
            value = int(raw)
        except ValueError:
            print("Please enter an integer.")
            continue
        if minimum is not None and value < minimum:
            print(f"Please enter a value >= {minimum}.")
            continue
        return value


def prompt_float(message: str, default: Optional[float] = None) -> float:
    while True:
        raw = prompt_str(message, default=None if default is None else f"{default}")
        try:
            return float(raw)
        except ValueError:
            print("Please enter a valid number.")


def prompt_optional_float(message: str, default: Optional[float] = None) -> Optional[float]:
    shown = "" if default is None else f"{default}"
    raw = prompt_str(message + " (blank to skip)", default=shown, allow_empty=True)
    if raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        print("Invalid number. Leaving it blank.")
        return None


def prompt_optional_int(message: str, default: Optional[int] = None) -> Optional[int]:
    shown = "" if default is None else str(default)
    raw = prompt_str(message + " (blank to skip)", default=shown, allow_empty=True)
    if raw == "":
        return None
    try:
        return int(raw)
    except ValueError:
        print("Invalid integer. Leaving it blank.")
        return None


def prompt_bool(message: str, default: bool = True) -> bool:
    default_str = "y" if default else "n"
    while True:
        raw = prompt_str(message + " (y/n)", default=default_str)
        raw_l = raw.lower()
        if raw_l in {"y", "yes"}:
            return True
        if raw_l in {"n", "no"}:
            return False
        print("Please answer y or n.")


# ---------------------------- configuration ---------------------------- #

def sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned or "transport_job"


def split_csv_like(spec: str) -> List[str]:
    return [part.strip() for part in spec.split(",") if part.strip()]


def format_num_for_filename(value: float) -> str:
    txt = f"{value:.3e}"
    txt = txt.replace("+", "p").replace("-", "m").replace(".", "p")
    return txt


def build_interactive_config() -> Dict[str, object]:
    print("\nBoltzTraP2 transport workflow wizard\n")
    backend = prompt_choice("DFT backend", ["vasp", "qe", "wien2k"], default="vasp")
    dft_path = prompt_str("Path to the DFT output directory", default=".")
    job_name = sanitize_name(prompt_str("Base job name / output stem", default="interpolation"))

    print("\nInterpolation settings (energy window in Hartree, as commonly used by btp2 interpolate)\n")
    multiplier = prompt_int("Interpolation k-mesh multiplier (-m)", default=5, minimum=1)
    emin_ha = prompt_float("Lower band window relative to Ef (-e, Ha)", default=-0.2)
    emax_ha = prompt_float("Upper band window relative to Ef (-E, Ha)", default=0.2)

    print("\nTransport workflow selection\n")
    mode = prompt_choice("Mode", ["mu_scan", "fixed_doping", "both"], default="both")
    temperature_spec = prompt_str(
        "Temperature spec passed to btp2 (single value, min:max:step, or comma list)",
        default="300:900:50",
    )
    bins = prompt_optional_int("Histogram/bin count (-b)")
    scissor = prompt_optional_float(
        "Scissor value (-s). Leave blank if unused or if you want to set it manually later"
    )

    doping_spec = ""
    if mode in {"fixed_doping", "both"}:
        print(
            "\nEnter the doping levels exactly as you want them passed to btp2 dope.\n"
            "Examples: -1e19,-5e19,-1e20 or 1e19,5e19,1e20 depending on your convention/version.\n"
        )
        doping_spec = prompt_str("Doping spec", default="-1e19,-5e19,-1e20")

    generate_templates = prompt_bool("Generate backend template/checklist files", default=True)

    config = {
        "schema_version": 1,
        "backend": backend,
        "dft_path": dft_path,
        "job_name": job_name,
        "interpolate": {
            "bt2_file": f"{job_name}.bt2",
            "multiplier": multiplier,
            "emin_ha": emin_ha,
            "emax_ha": emax_ha,
        },
        "transport": {
            "mode": mode,
            "temperature_spec": temperature_spec,
            "doping_spec": doping_spec,
            "bins": bins,
            "scissor": scissor,
        },
        "templates": {
            "generate_backend_templates": generate_templates,
        },
    }
    return config


# ---------------------------- generation ---------------------------- #

def write_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def quoted(path_or_text: str) -> str:
    return shlex.quote(path_or_text)


def generate_config_file(config: Dict[str, object], outdir: pathlib.Path) -> pathlib.Path:
    cfg_path = outdir / "job_config.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return cfg_path


def generate_backend_templates(config: Dict[str, object], outdir: pathlib.Path) -> List[pathlib.Path]:
    backend = str(config["backend"]).lower()
    paths: List[pathlib.Path] = []
    template_dir = outdir / "templates"
    template_dir.mkdir(parents=True, exist_ok=True)

    if backend == "vasp":
        incar = """\
SYSTEM = transport_nscf
ISTART = 1
ICHARG = 11
ENCUT = 520
PREC = Accurate
EDIFF = 1E-8
ISMEAR = 0
SIGMA = 0.05
LREAL = .FALSE.
LWAVE = .FALSE.
LCHARG = .FALSE.
NSW = 0
IBRION = -1
ISIF = 2
ISYM = 0
NEDOS = 4001

# Adjust ENCUT, NBANDS, smearing, symmetry handling, and any SOC/+U settings
# to match your converged production setup.
"""
        kpoints = """\
Automatic mesh
0
Gamma
24 24 24
0 0 0

# Replace 24x24x24 with a k-mesh dense enough for transport convergence.
"""
        notes = """\
VASP transport checklist
========================
1. Start from a converged relaxed structure.
2. Run a dense static/NSCF calculation on a uniform k-mesh.
3. Keep vasprun.xml in the folder passed to btp2 interpolate.
4. Some workflows also keep IBZKPT/KPOINTS together with vasprun.xml.
5. Then run the generated run_btp2.sh script.
"""
        p1 = template_dir / "INCAR.transport_nscf"
        p2 = template_dir / "KPOINTS.transport"
        p3 = template_dir / "VASP_transport_checklist.txt"
        write_text(p1, textwrap_dedent(incar))
        write_text(p2, textwrap_dedent(kpoints))
        write_text(p3, textwrap_dedent(notes))
        paths.extend([p1, p2, p3])

    elif backend == "qe":
        qe = """\
&CONTROL
  calculation = 'nscf',
  prefix = 'YOUR_PREFIX',
  outdir = './tmp',
  pseudo_dir = './pseudo',
  verbosity = 'high',
  wf_collect = .true.,
/
&SYSTEM
  ibrav = 0,
  nat = 0,
  ntyp = 0,
  ecutwfc = 0.0,
  ecutrho = 0.0,
  occupations = 'tetrahedra',
  nbnd = 0,
/
&ELECTRONS
  conv_thr = 1.0d-10,
  mixing_beta = 0.3,
/

ATOMIC_SPECIES
! Fill this section

CELL_PARAMETERS angstrom
! Fill this section

ATOMIC_POSITIONS crystal
! Fill this section

K_POINTS automatic
24 24 24 0 0 0

# Replace placeholders and choose a transport-converged uniform k-mesh.
# Keep the XML output directory intact for BoltzTraP2.
"""
        notes = """\
Quantum ESPRESSO transport checklist
====================================
1. Run a dense SCF/NSCF workflow that produces the XML output BoltzTraP2 reads.
2. Use a transport-converged uniform k-mesh.
3. Point the wizard's DFT path to the directory containing the QE XML output.
4. Then run the generated run_btp2.sh script.
"""
        p1 = template_dir / "qe_transport_nscf.in"
        p2 = template_dir / "QE_transport_checklist.txt"
        write_text(p1, textwrap_dedent(qe))
        write_text(p2, textwrap_dedent(notes))
        paths.extend([p1, p2])

    elif backend == "wien2k":
        notes = """\
WIEN2k transport checklist
==========================
BoltzTraP2 typically needs the following WIEN2k files in the interpolation folder:
- case.struct
- case.energy
- case.scf

Optional for derivative/momentum-matrix based workflows:
- case.mommat2

General steps:
1. Converge the WIEN2k calculation on a dense mesh suitable for transport.
2. Ensure the files above are present together in one directory.
3. Point the wizard's DFT path to that directory.
4. Run the generated run_btp2.sh script.
"""
        p1 = template_dir / "WIEN2k_transport_checklist.txt"
        write_text(p1, textwrap_dedent(notes))
        paths.append(p1)

    return paths


def textwrap_dedent(s: str) -> str:
    import textwrap
    return textwrap.dedent(s).lstrip("\n").rstrip() + "\n"


def generate_run_script(config: Dict[str, object], outdir: pathlib.Path) -> pathlib.Path:
    backend = str(config["backend"]).lower()
    dft_path = str(config["dft_path"])
    bt2_file = str(config["interpolate"]["bt2_file"])
    multiplier = int(config["interpolate"]["multiplier"])
    emin_ha = float(config["interpolate"]["emin_ha"])
    emax_ha = float(config["interpolate"]["emax_ha"])

    mode = str(config["transport"]["mode"])
    temp_spec = str(config["transport"]["temperature_spec"])
    doping_spec = str(config["transport"].get("doping_spec", "") or "")
    bins = config["transport"].get("bins", None)
    scissor = config["transport"].get("scissor", None)

    extra = []
    if bins not in (None, ""):
        extra += ["-b", str(bins)]
    if scissor not in (None, ""):
        extra += ["-s", str(scissor)]
    extra_str = " ".join(quoted(x) for x in extra)

    check_lines = {
        "vasp": [
            f'if [ ! -f {quoted(os.path.join(dft_path, "vasprun.xml"))} ]; then',
            '  echo "Expected vasprun.xml was not found. Check the DFT path." >&2',
            "  exit 1",
            "fi",
        ],
        "qe": [
            f'if ! ls {quoted(dft_path)}/*.xml >/dev/null 2>&1; then',
            '  echo "No XML file found in the QE directory. Check the DFT path." >&2',
            "  exit 1",
            "fi",
        ],
        "wien2k": [
            f'if ! ls {quoted(dft_path)}/*.struct >/dev/null 2>&1; then',
            '  echo "No case.struct-like file found in the WIEN2k directory." >&2',
            "  exit 1",
            "fi",
            f'if ! ls {quoted(dft_path)}/*.energy* >/dev/null 2>&1; then',
            '  echo "No case.energy-like file found in the WIEN2k directory." >&2',
            "  exit 1",
            "fi",
            f'if ! ls {quoted(dft_path)}/*.scf* >/dev/null 2>&1; then',
            '  echo "No case.scf-like file found in the WIEN2k directory." >&2',
            "  exit 1",
            "fi",
        ],
    }[backend]

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        "cd \"$SCRIPT_DIR\"",
        "",
        'BTP2_CONDA_ENV="${BTP2_CONDA_ENV:-${DFT_BTP2_ENV:-btp2-src}}"',
        'if command -v conda >/dev/null 2>&1; then',
        '  BTP2=(conda run -n "$BTP2_CONDA_ENV" btp2)',
        "else",
        "  command -v btp2 >/dev/null 2>&1 || { echo 'btp2 not found in PATH and conda is unavailable' >&2; exit 1; }",
        "  BTP2=(btp2)",
        "fi",
        "command -v python3 >/dev/null 2>&1 || { echo 'python3 not found in PATH' >&2; exit 1; }",
        "",
    ]
    lines.extend(check_lines)
    lines += [
        "",
        "# 1) Interpolate the DFT bands onto a denser grid",
        " ".join(
            [
                '"${BTP2[@]}"',
                "interpolate",
                "-m",
                quoted(str(multiplier)),
                "-e",
                quoted(str(emin_ha)),
                "-E",
                quoted(str(emax_ha)),
                "-o",
                quoted(bt2_file),
                quoted(dft_path),
            ]
        ),
        "",
    ]

    if mode in {"mu_scan", "both"}:
        cmd = ['"${BTP2[@]}"', "integrate"]
        if extra_str:
            cmd.append(extra_str)
        cmd.extend([quoted(bt2_file), quoted(temp_spec)])
        lines += [
            "# 2a) Chemical-potential scan / Onsager transport tables",
            " ".join(cmd),
            "",
        ]

    if mode in {"fixed_doping", "both"}:
        cmd = ['"${BTP2[@]}"', "dope"]
        if extra_str:
            cmd.append(extra_str)
        cmd.extend([quoted(bt2_file), quoted(temp_spec), quoted(doping_spec)])
        lines += [
            "# 2b) Fixed-doping transport tables versus temperature",
            " ".join(cmd),
            "",
        ]

    lines += [
        "# 3) Convert BoltzTraP2 outputs into plot-ready .dat tables",
        f'python3 "$SCRIPT_DIR/{quoted(pathlib.Path(__file__).name)}" postprocess "$SCRIPT_DIR/job_config.json"',
        "",
        'echo "Done. See postprocessed/ for cleaned .dat files."',
        "",
    ]

    script_path = outdir / "run_btp2.sh"
    write_text(script_path, "\n".join(lines))
    os.chmod(script_path, 0o755)
    return script_path


def generate_readme(config: Dict[str, object], outdir: pathlib.Path) -> pathlib.Path:
    mode = str(config["transport"]["mode"])
    readme = f"""\
BoltzTraP2 Transport Helper Bundle
==================================

Generated files
---------------
- job_config.json         : saved wizard answers
- run_btp2.sh            : shell workflow (interpolate + transport + postprocess)
- bpt2_transport_helper.py : the helper itself
- templates/             : backend-specific starting templates or checklists
- postprocessed/         : created after you run the workflow

Workflow
--------
1. Keep this folder together.
2. By default `run_btp2.sh` uses `conda run -n btp2-src btp2`; override with `BTP2_CONDA_ENV=<env>` if needed.
3. Inspect job_config.json and, if needed, edit run_btp2.sh.
4. Run:
     bash run_btp2.sh
5. Plot the generated .dat files in postprocessed/.

Mode
----
Selected mode: {mode}

Common output folders
---------------------
For mu-scan runs:
- postprocessed/mu_scan/by_temperature/
- postprocessed/mu_scan/condtens_by_temperature/

For fixed-doping runs:
- postprocessed/fixed_doping/by_doping/
- postprocessed/fixed_doping/by_temperature/
- postprocessed/fixed_doping/condtens_by_doping/

Notes
-----
- This helper automates a rigid-band BoltzTraP2 workflow only.
- It does not create physically doped structures; substitutional/alloyed systems
  must be recalculated at the DFT level first.
- If your local BoltzTraP2 version uses a different option syntax, edit run_btp2.sh.
"""
    path = outdir / "README_BPT2_helper.txt"
    write_text(path, textwrap_dedent(readme))
    return path


# ---------------------------- parsing helpers ---------------------------- #

def _clean_token(tok: str) -> str:
    return tok.replace("D", "E").replace("d", "e")


def try_parse_floats(tokens: Sequence[str]) -> Optional[List[float]]:
    out: List[float] = []
    try:
        for tok in tokens:
            out.append(float(_clean_token(tok)))
        return out
    except ValueError:
        return None


def read_numeric_table(path: pathlib.Path) -> Tuple[List[str], List[List[float]], List[str]]:
    """
    Read text tables like .trace/.dope.trace/.condtens.

    Returns:
        header_tokens, rows, comment_lines
    """
    header_tokens: List[str] = []
    comment_lines: List[str] = []
    rows: List[List[float]] = []

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if set(line) <= {"-", "=", "_"}:
                continue
            if line.startswith("#"):
                candidate = line.lstrip("#").strip()
                if candidate:
                    comment_lines.append(candidate)
                else:
                    comment_lines.append(line.lstrip("#"))
                if candidate:
                    tokens = candidate.split()
                    if tokens and not try_parse_floats(tokens):
                        header_tokens = tokens
                continue

            tokens = line.split()
            parsed = try_parse_floats(tokens)
            if parsed is not None:
                rows.append(parsed)
            else:
                comment_lines.append(line)
                if tokens and not rows:
                    header_tokens = tokens

    return header_tokens, rows, comment_lines


def infer_energy_factor(header_tokens: Sequence[str], filename: str, ncols: int) -> Tuple[float, str]:
    joined = " ".join(header_tokens)
    if "(eV)" in joined or "[eV]" in joined or "eV" in joined:
        return 1.0, "eV"
    if "(Ry)" in joined or "[Ry]" in joined or "Ry" in joined:
        return RY_TO_EV, "Ry"
    if "(Ha)" in joined or "[Ha]" in joined or "Ha" in joined:
        return HA_TO_EV, "Ha"
    if ".dope.trace" in filename and ncols == 20:
        return 1.0, "eV"
    return 1.0, "unknown"


def guess_trace_columns(path: pathlib.Path, header_tokens: Sequence[str], ncols: int) -> Tuple[List[str], Dict[str, str]]:
    """
    Return standardized column names and metadata.
    """
    meta: Dict[str, str] = {}
    factor, unit = infer_energy_factor(header_tokens, path.name, ncols)
    meta["energy_unit_inferred"] = unit
    meta["energy_to_eV_factor"] = f"{factor:.16g}"

    if ncols == 10:
        cols = [
            "mu_like_raw",
            "T_K",
            "N_e_per_uc",
            "DOS_at_mu",
            "S_V_per_K",
            "sigma_over_tau_S_per_m_s",
            "RH_m3_per_C",
            "kappae_over_tau_W_per_m_K_s",
            "cv_J_per_molatom_K",
            "chi_m3_per_mol",
        ]
    elif ncols == 20:
        cols = [
            "mu_minus_Ef_raw",
            "T_K",
            "N_e_per_uc",
            "DOS_at_mu",
            "S_V_per_K",
            "sigma_over_tau_S_per_m_s",
            "RH_m3_per_C",
            "kappae_over_tau_W_per_m_K_s",
            "C_mu_J_per_molatom_K",
            "chi_m3_per_mol",
            "C_el_J_per_molatom_K",
            "S_thermo_V_per_K",
            "n_eff_cm3",
            "Lorenz_W_ohm_per_K2",
            "sigma_h",
            "sigma_e",
            "n_h_cm3",
            "n_e_cm3",
            "N_h_test",
            "N_e_test",
        ]
    else:
        cols = [f"col_{i+1}" for i in range(ncols)]

    # Add normalized x column in eV when useful.
    # Always expose an eV-normalized energy column for plotting convenience.
    cols.insert(1, "mu_like_eV")

    return cols, meta


def insert_energy_column(rows: List[List[float]], factor: float, known_eV: bool) -> List[List[float]]:
    if known_eV:
        return [[r[0], r[0], *r[1:]] for r in rows]
    return [[r[0], r[0] * factor, *r[1:]] for r in rows]


def guess_condtens_columns(ncols: int, header_tokens: Sequence[str], path: pathlib.Path) -> Tuple[List[str], Dict[str, str]]:
    meta: Dict[str, str] = {}
    factor, unit = infer_energy_factor(header_tokens, path.name, ncols)
    meta["energy_unit_inferred"] = unit
    meta["energy_to_eV_factor"] = f"{factor:.16g}"

    if ncols == 30:
        cols = [
            "mu_like_raw",
            "T_K",
            "N_e_per_uc",
            "sigma_xx", "sigma_xy", "sigma_xz", "sigma_yx", "sigma_yy", "sigma_yz", "sigma_zx", "sigma_zy", "sigma_zz",
            "S_xx", "S_xy", "S_xz", "S_yx", "S_yy", "S_yz", "S_zx", "S_zy", "S_zz",
            "kappae_xx", "kappae_xy", "kappae_xz", "kappae_yx", "kappae_yy", "kappae_yz", "kappae_zx", "kappae_zy", "kappae_zz",
        ]
        cols.insert(1, "mu_like_eV")
    else:
        cols = [f"col_{i+1}" for i in range(ncols)]
        cols.insert(1, "mu_like_eV")

    return cols, meta


def write_dat(path: pathlib.Path, header: Sequence[str], rows: Sequence[Sequence[float]], comments: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        if comments:
            for line in comments:
                handle.write(f"# {line}\n")
        handle.write("# " + " ".join(header) + "\n")
        for row in rows:
            handle.write(" ".join(f"{x:.16g}" for x in row) + "\n")


def rounded_groups(rows: Sequence[Sequence[float]], index: int, ndigits: int = 8) -> Dict[float, List[List[float]]]:
    groups: Dict[float, List[List[float]]] = {}
    for row in rows:
        key = round(float(row[index]), ndigits)
        groups.setdefault(key, []).append(list(row))
    return dict(sorted(groups.items(), key=lambda kv: kv[0]))


def col_index(columns: Sequence[str], name: str) -> Optional[int]:
    try:
        return list(columns).index(name)
    except ValueError:
        return None


def add_power_factor(rows: List[List[float]], columns: List[str], s_name: str, sigma_name: str, out_name: str) -> Tuple[List[List[float]], List[str]]:
    si = col_index(columns, s_name)
    ci = col_index(columns, sigma_name)
    if si is None or ci is None or out_name in columns:
        return rows, columns
    new_rows = [list(r) + [r[si] ** 2 * r[ci]] for r in rows]
    new_cols = list(columns) + [out_name]
    return new_rows, new_cols


def add_diag_averages(rows: List[List[float]], columns: List[str]) -> Tuple[List[List[float]], List[str]]:
    needed = {
        "sigma_avg_diag": ["sigma_xx", "sigma_yy", "sigma_zz"],
        "S_avg_diag": ["S_xx", "S_yy", "S_zz"],
        "kappae_avg_diag": ["kappae_xx", "kappae_yy", "kappae_zz"],
    }
    idx_map = {}
    for out_name, in_names in needed.items():
        idxs = [col_index(columns, name) for name in in_names]
        if any(i is None for i in idxs):
            continue
        idx_map[out_name] = [int(i) for i in idxs]  # type: ignore[arg-type]

    new_rows = [list(r) for r in rows]
    new_cols = list(columns)
    for out_name, idxs in idx_map.items():
        if out_name in new_cols:
            continue
        for r in new_rows:
            r.append(sum(r[i] for i in idxs) / 3.0)
        new_cols.append(out_name)

    # average power factor
    si = col_index(new_cols, "S_avg_diag")
    ci = col_index(new_cols, "sigma_avg_diag")
    if si is not None and ci is not None and "PF_avg_diag" not in new_cols:
        for r in new_rows:
            r.append(r[si] ** 2 * r[ci])
        new_cols.append("PF_avg_diag")

    return new_rows, new_cols


def describe_generated(paths: Sequence[pathlib.Path]) -> str:
    lines = []
    for p in paths:
        lines.append(str(p))
    return "\n".join(lines)


# ---------------------------- postprocessing ---------------------------- #

def process_trace_file(path: pathlib.Path, outdir: pathlib.Path, kind: str) -> List[pathlib.Path]:
    """
    kind: 'mu_scan' or 'fixed_doping'
    """
    generated: List[pathlib.Path] = []
    header_tokens, raw_rows, comments = read_numeric_table(path)
    if not raw_rows:
        return generated

    ncols = len(raw_rows[0])
    columns, meta = guess_trace_columns(path, header_tokens, ncols)

    factor = float(meta["energy_to_eV_factor"])
    known_eV = ("mu_minus_Ef_raw" in columns)
    rows = insert_energy_column(raw_rows, factor, known_eV)

    rows, columns = add_power_factor(
        rows,
        columns,
        "S_V_per_K",
        "sigma_over_tau_S_per_m_s",
        "power_factor_over_tau_W_per_m_K2_s",
    )

    clean_path = outdir / f"{path.name}.clean.dat"
    comments_out = list(comments) + [f"{k}={v}" for k, v in meta.items()]
    write_dat(clean_path, columns, rows, comments_out)
    generated.append(clean_path)

    t_idx = col_index(columns, "T_K")
    mu_idx = col_index(columns, "mu_like_eV")
    n_uc_idx = col_index(columns, "N_e_per_uc")
    n_eff_idx = col_index(columns, "n_eff_cm3")
    s_idx = col_index(columns, "S_V_per_K")
    sigma_idx = col_index(columns, "sigma_over_tau_S_per_m_s")
    kappa_idx = col_index(columns, "kappae_over_tau_W_per_m_K_s")
    pf_idx = col_index(columns, "power_factor_over_tau_W_per_m_K2_s")
    rh_idx = col_index(columns, "RH_m3_per_C")

    if t_idx is None or mu_idx is None:
        return generated

    # by temperature
    by_temp = rounded_groups(rows, t_idx)
    temp_dir = outdir / "by_temperature"
    for temp, group in by_temp.items():
        group = sorted(group, key=lambda r: r[mu_idx])
        base = temp_dir / f"T_{temp:.3f}K_summary.dat"
        write_dat(base, columns, group, comments_out)
        generated.append(base)

        if s_idx is not None:
            p = temp_dir / f"S_vs_mu_T_{temp:.3f}K.dat"
            write_dat(p, ["mu_eV", "S_V_per_K"], [[r[mu_idx], r[s_idx]] for r in group])
            generated.append(p)
        if sigma_idx is not None:
            p = temp_dir / f"sigma_vs_mu_T_{temp:.3f}K.dat"
            write_dat(p, ["mu_eV", "sigma_over_tau_S_per_m_s"], [[r[mu_idx], r[sigma_idx]] for r in group])
            generated.append(p)
        if kappa_idx is not None:
            p = temp_dir / f"kappae_vs_mu_T_{temp:.3f}K.dat"
            write_dat(p, ["mu_eV", "kappae_over_tau_W_per_m_K_s"], [[r[mu_idx], r[kappa_idx]] for r in group])
            generated.append(p)
        if pf_idx is not None:
            p = temp_dir / f"PF_vs_mu_T_{temp:.3f}K.dat"
            write_dat(p, ["mu_eV", "power_factor_over_tau_W_per_m_K2_s"], [[r[mu_idx], r[pf_idx]] for r in group])
            generated.append(p)

    if kind == "fixed_doping" and n_uc_idx is not None:
        dope_dir = outdir / "by_doping"
        by_n = rounded_groups(rows, n_uc_idx)
        for n_uc, group in by_n.items():
            group = sorted(group, key=lambda r: r[t_idx])
            label = f"Nuc_{format_num_for_filename(n_uc)}"
            if n_eff_idx is not None:
                avg_eff = sum(r[n_eff_idx] for r in group) / len(group)
                label = f"neff_{format_num_for_filename(avg_eff)}_Nuc_{format_num_for_filename(n_uc)}"
            base = dope_dir / f"{label}_summary.dat"
            write_dat(base, columns, group, comments_out)
            generated.append(base)

            # convenience T sweeps
            conv_cols = ["T_K"]
            conv_rows = []
            keep_indices = [t_idx]
            names = []
            for name, idx in [
                ("mu_eV", mu_idx),
                ("S_V_per_K", s_idx),
                ("sigma_over_tau_S_per_m_s", sigma_idx),
                ("kappae_over_tau_W_per_m_K_s", kappa_idx),
                ("power_factor_over_tau_W_per_m_K2_s", pf_idx),
                ("RH_m3_per_C", rh_idx),
                ("n_eff_cm3", n_eff_idx),
                ("N_e_per_uc", n_uc_idx),
            ]:
                if idx is not None:
                    keep_indices.append(idx)
                    names.append(name)
            conv_cols.extend(names)
            for r in group:
                conv_rows.append([r[i] for i in keep_indices])
            p = dope_dir / f"{label}_transport_vs_T.dat"
            write_dat(p, conv_cols, conv_rows)
            generated.append(p)

    return generated


def process_condtens_file(path: pathlib.Path, outdir: pathlib.Path, fixed_doping: bool) -> List[pathlib.Path]:
    generated: List[pathlib.Path] = []
    header_tokens, raw_rows, comments = read_numeric_table(path)
    if not raw_rows:
        return generated

    ncols = len(raw_rows[0])
    columns, meta = guess_condtens_columns(ncols, header_tokens, path)
    factor = float(meta["energy_to_eV_factor"])
    rows = insert_energy_column(raw_rows, factor, known_eV=False)
    rows, columns = add_diag_averages(rows, columns)

    clean_path = outdir / f"{path.name}.clean.dat"
    comments_out = list(comments) + [f"{k}={v}" for k, v in meta.items()]
    write_dat(clean_path, columns, rows, comments_out)
    generated.append(clean_path)

    t_idx = col_index(columns, "T_K")
    mu_idx = col_index(columns, "mu_like_eV")
    n_uc_idx = col_index(columns, "N_e_per_uc")
    if t_idx is None or mu_idx is None:
        return generated

    temp_dir = outdir / "condtens_by_temperature"
    by_temp = rounded_groups(rows, t_idx)
    for temp, group in by_temp.items():
        group = sorted(group, key=lambda r: r[mu_idx])
        p = temp_dir / f"T_{temp:.3f}K_directional.dat"
        write_dat(p, columns, group, comments_out)
        generated.append(p)

        s_avg = col_index(columns, "S_avg_diag")
        sig_avg = col_index(columns, "sigma_avg_diag")
        kap_avg = col_index(columns, "kappae_avg_diag")
        pf_avg = col_index(columns, "PF_avg_diag")
        for name, idx in [
            ("Savg_vs_mu", s_avg),
            ("sigmaavg_vs_mu", sig_avg),
            ("kappaeavg_vs_mu", kap_avg),
            ("PFavg_vs_mu", pf_avg),
        ]:
            if idx is None:
                continue
            q = temp_dir / f"{name}_T_{temp:.3f}K.dat"
            write_dat(q, ["mu_eV", name], [[r[mu_idx], r[idx]] for r in group])
            generated.append(q)

    if fixed_doping and n_uc_idx is not None:
        dope_dir = outdir / "condtens_by_doping"
        by_n = rounded_groups(rows, n_uc_idx)
        for n_uc, group in by_n.items():
            group = sorted(group, key=lambda r: r[t_idx])
            p = dope_dir / f"Nuc_{format_num_for_filename(n_uc)}_directional_vs_T.dat"
            write_dat(p, columns, group, comments_out)
            generated.append(p)

    return generated


def process_two_column_file(path: pathlib.Path, outdir: pathlib.Path) -> List[pathlib.Path]:
    generated: List[pathlib.Path] = []
    header_tokens, rows, comments = read_numeric_table(path)
    if not rows:
        return generated
    ncols = len(rows[0])
    columns = header_tokens if header_tokens and len(header_tokens) == ncols else [f"col_{i+1}" for i in range(ncols)]
    p = outdir / f"{path.name}.clean.dat"
    write_dat(p, columns, rows, comments)
    generated.append(p)
    return generated


def postprocess_from_config(config_path: pathlib.Path) -> int:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base_dir = config_path.parent
    bt2_file = pathlib.Path(str(config["interpolate"]["bt2_file"]))
    stem = bt2_file.stem
    mode = str(config["transport"]["mode"])

    generated: List[pathlib.Path] = []
    post_dir = base_dir / "postprocessed"
    post_dir.mkdir(parents=True, exist_ok=True)

    # Standard integrate outputs
    if mode in {"mu_scan", "both"}:
        mu_dir = post_dir / "mu_scan"
        for fname in [
            f"{stem}.trace",
            f"{stem}.condtens",
            f"{stem}.halltens",
            f"{stem}.btj",
            f"{stem}.dos",
            f"{stem}.dos.raw",
        ]:
            src = base_dir / fname
            if not src.exists():
                continue
            if src.suffix == ".trace":
                generated.extend(process_trace_file(src, mu_dir, kind="mu_scan"))
            elif src.suffix == ".condtens":
                generated.extend(process_condtens_file(src, mu_dir, fixed_doping=False))
            elif src.name.endswith(".dos") or src.name.endswith(".dos.raw"):
                generated.extend(process_two_column_file(src, mu_dir / "dos"))
            elif src.suffix in {".halltens", ".btj"}:
                # Keep a note rather than parse nontrivial formats.
                note = mu_dir / f"{src.name}.note.txt"
                write_text(note, f"File present but not converted automatically: {src.name}\n")
                generated.append(note)

    # Fixed-doping outputs
    if mode in {"fixed_doping", "both"}:
        dope_dir = post_dir / "fixed_doping"
        for fname in [
            f"{stem}.dope.trace",
            f"{stem}.dope.condtens",
            f"{stem}.dope.halltens",
            f"{stem}.dope.dos",
            f"{stem}.dope.dos.raw",
        ]:
            src = base_dir / fname
            if not src.exists():
                continue
            if src.name.endswith(".dope.trace"):
                generated.extend(process_trace_file(src, dope_dir, kind="fixed_doping"))
            elif src.name.endswith(".dope.condtens"):
                generated.extend(process_condtens_file(src, dope_dir, fixed_doping=True))
            elif src.name.endswith(".dope.dos") or src.name.endswith(".dope.dos.raw"):
                generated.extend(process_two_column_file(src, dope_dir / "dos"))
            elif src.name.endswith(".dope.halltens"):
                note = dope_dir / f"{src.name}.note.txt"
                write_text(note, f"File present but not converted automatically: {src.name}\n")
                generated.append(note)

    manifest = post_dir / "generated_files.txt"
    write_text(manifest, describe_generated(generated) + ("\n" if generated else ""))
    print(f"Generated {len(generated)} files.")
    print(f"Manifest: {manifest}")
    return 0


# ---------------------------- CLI ---------------------------- #

def generate_bundle_here(config: Dict[str, object], outdir: pathlib.Path) -> List[pathlib.Path]:
    generated: List[pathlib.Path] = []
    cfg = generate_config_file(config, outdir)
    generated.append(cfg)
    script_copy = outdir / pathlib.Path(__file__).name
    if pathlib.Path(__file__).resolve() != script_copy.resolve():
        script_copy.write_text(pathlib.Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
        os.chmod(script_copy, 0o755)
        generated.append(script_copy)
    run_script = generate_run_script(config, outdir)
    generated.append(run_script)
    readme = generate_readme(config, outdir)
    generated.append(readme)
    if bool(config.get("templates", {}).get("generate_backend_templates", False)):
        generated.extend(generate_backend_templates(config, outdir))
    return generated


def cmd_wizard(args: argparse.Namespace) -> int:
    outdir = pathlib.Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    config = build_interactive_config()
    generated = generate_bundle_here(config, outdir)
    print("\nGenerated files:\n")
    for p in generated:
        print(" -", p)
    print("\nNext step:\n  cd", outdir)
    print("  bash run_btp2.sh\n")
    return 0


def cmd_postprocess(args: argparse.Namespace) -> int:
    config_path = pathlib.Path(args.config).resolve()
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 1
    return postprocess_from_config(config_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive BoltzTraP2 workflow assistant and postprocessor."
    )
    sub = parser.add_subparsers(dest="subcmd")

    p_wiz = sub.add_parser("wizard", help="start the interactive wizard")
    p_wiz.add_argument("--outdir", default=".", help="output directory for the generated bundle")
    p_wiz.set_defaults(func=cmd_wizard)

    p_post = sub.add_parser("postprocess", help="convert BoltzTraP2 outputs into .dat tables")
    p_post.add_argument("config", help="path to job_config.json")
    p_post.set_defaults(func=cmd_postprocess)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.subcmd:
        # Default to the wizard if launched without arguments.
        args = parser.parse_args(["wizard"])
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
