#!/usr/bin/env python3
"""
Interactive QE pressure DOS/band/Wannier workflow generator.

This is intentionally separate from QE.py.  QE.py is a broad wizard; this file
is a focused, patchable generator analogous to the VASP pressure workflow.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from QE import (  # type: ignore
        CardBlock,
        QEGeometry,
        geom_to_lattice_vectors,
        geom_to_seekpath_positions_numbers,
        parse_structure_file,
        strip_quotes,
        write_qe_input,
    )
except Exception as exc:  # pragma: no cover - import error shown to user
    raise SystemExit(f"ERROR: could not import QE.py helper functions: {exc}") from exc


QE_ROOT_DEFAULT = Path("/home/shahi/software/gnu/q-e-qe-7.4")
PW_DEFAULT = QE_ROOT_DEFAULT / "PW/src/pw.x"
DOS_DEFAULT = QE_ROOT_DEFAULT / "PP/src/dos.x"
PROJWFC_DEFAULT = QE_ROOT_DEFAULT / "PP/src/projwfc.x"
BANDS_DEFAULT = QE_ROOT_DEFAULT / "PP/src/bands.x"
PW2WAN_DEFAULT = QE_ROOT_DEFAULT / "PP/src/pw2wannier90.x"
W90_DEFAULT = QE_ROOT_DEFAULT / "external/wannier90/wannier90.x"
POSTW90_DEFAULT = QE_ROOT_DEFAULT / "external/wannier90/postw90.x"
KMESH_DEFAULT = QE_ROOT_DEFAULT / "external/wannier90/utility/kmesh.pl"

VALID_PIPELINES = ("pbe", "pbe_soc", "pbe_tb09", "pbe_tb09_soc")


@dataclass
class Config:
    source: Path
    target_root: Path
    workflow_name: str
    system_name: str
    prefix_base: str
    pseudo_dir: Path
    pressures_gpa: List[str]
    pipelines: List[str]
    wannier_mode: bool
    wannier_pipelines: List[str]
    ecutwfc: float
    ecutrho: float
    nbnd: Optional[int]
    occupations: str
    smearing: str
    degauss: float
    conv_thr: str
    mixing_beta: float
    relax_mesh: Tuple[int, int, int]
    scf_mesh: Tuple[int, int, int]
    dos_mesh: Tuple[int, int, int]
    wannier_mesh: Tuple[int, int, int]
    nprocs: int
    qe_launch: str
    wannier_num_wann: int
    wannier_projections: str
    dis_win: Tuple[float, float]
    dis_froz: Tuple[float, float]
    dos_range: Tuple[float, float]
    dos_deltae: float
    wannier_dos_kmesh: Tuple[int, int, int]
    # 2026-05-20: reference E_F used to shift the E_F-relative offsets in dis_win / dis_froz
    # to absolute eV for the .win file. None means the offsets are written as-is and the user
    # must patch the .win after each pressure's SCF completes.
    reference_fermi: Optional[float] = None


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    ans = input(f"{prompt}{suffix}: ").strip()
    return ans if ans else default


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    suffix = "Y/n" if default else "y/N"
    while True:
        ans = input(f"{prompt} ({suffix}): ").strip().lower()
        if not ans:
            return default
        if ans in {"y", "yes"}:
            return True
        if ans in {"n", "no"}:
            return False
        print("Please answer y or n.")


def parse_mesh(text: str) -> Tuple[int, int, int]:
    parts = text.lower().replace("x", " ").split()
    if len(parts) != 3:
        raise ValueError(f"invalid mesh '{text}'")
    vals = tuple(int(x) for x in parts)
    if any(v <= 0 for v in vals):
        raise ValueError(f"invalid mesh '{text}'")
    return vals  # type: ignore[return-value]


def parse_float_pair(text: str) -> Tuple[float, float]:
    parts = text.replace(",", " ").split()
    if len(parts) != 2:
        raise ValueError(f"expected two numbers, got '{text}'")
    return float(parts[0]), float(parts[1])


def mesh_str(mesh: Tuple[int, int, int]) -> str:
    return f"{mesh[0]} {mesh[1]} {mesh[2]}"


def mesh_token(mesh: Tuple[int, int, int]) -> str:
    return f"{mesh[0]}x{mesh[1]}x{mesh[2]}"


def detect_cores() -> int:
    try:
        return max(1, int(subprocess.check_output(["nproc"], text=True).strip()))
    except Exception:
        return 1


def detect_mem_gb() -> int:
    try:
        out = subprocess.check_output(["free", "-g"], text=True)
        for line in out.splitlines():
            if line.startswith("Mem:"):
                return max(1, int(line.split()[1]))
    except Exception:
        pass
    return 8


def recommend_meshes(cores: int, mem_gb: int) -> Tuple[Tuple[int, int, int], ...]:
    if cores <= 2:
        if mem_gb < 16:
            return (7, 7, 5), (9, 9, 5), (11, 11, 7), (9, 9, 5)
        return (9, 9, 5), (11, 11, 7), (15, 15, 9), (11, 11, 7)
    if cores <= 8:
        if mem_gb < 32:
            return (9, 9, 5), (11, 11, 7), (17, 17, 9), (11, 11, 7)
        return (11, 11, 7), (13, 13, 9), (19, 19, 11), (13, 13, 9)
    if mem_gb < 64:
        return (11, 11, 7), (13, 13, 9), (21, 21, 11), (13, 13, 9)
    return (13, 13, 9), (15, 15, 11), (25, 25, 15), (15, 15, 11)


def pipeline_label(pipeline: str) -> str:
    return {
        "pbe": "PBE",
        "pbe_soc": "PBE+SOC",
        "pbe_tb09": "PBE+TB09(mBJ)",
        "pbe_tb09_soc": "PBE+TB09(mBJ)+SOC",
    }[pipeline]


def needs_soc(pipeline: str) -> bool:
    return pipeline.endswith("_soc")


def needs_tb09(pipeline: str) -> bool:
    return "_tb09" in pipeline


def pressure_label(p_gpa: str) -> str:
    return "P" + p_gpa.replace(".", "p")


def pressure_kbar(p_gpa: str) -> float:
    return 10.0 * float(p_gpa)


def qe_str(value: str | Path) -> str:
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


def get_symbols(geom: QEGeometry) -> List[str]:
    symbols: List[str] = []
    pos = geom.get_card("ATOMIC_POSITIONS")
    if pos:
        for line in pos.lines:
            parts = line.split()
            if len(parts) >= 4:
                sym = re.sub(r"\d+$", "", parts[0]).capitalize()
                if sym not in symbols:
                    symbols.append(sym)
    for sym, _, _ in geom.atomic_species():
        sym = re.sub(r"\d+$", "", sym).capitalize()
        if sym not in symbols:
            symbols.append(sym)
    return symbols


def atomic_masses_from_geom(geom: QEGeometry) -> Dict[str, float]:
    masses: Dict[str, float] = {}
    for sym, mass, _pseudo in geom.atomic_species():
        masses[sym.capitalize()] = mass
    return masses


def pseudo_candidates(pseudo_dir: Path, symbol: str, need_soc: bool) -> List[Path]:
    files = sorted(pseudo_dir.glob("*.UPF")) + sorted(pseudo_dir.glob("*.upf"))
    sym_re = re.compile(rf"(^|[^A-Za-z]){re.escape(symbol)}([^A-Za-z]|$)", re.I)
    cands = [p for p in files if sym_re.search(p.name)]
    if need_soc:
        soc_words = ("rel", "fr", "fully", "spin", "soc", "j")
        cands.sort(key=lambda p: (not any(w in p.name.lower() for w in soc_words), p.name.lower()))
    else:
        cands.sort(key=lambda p: p.name.lower())
    return cands


def choose_pseudos_interactive(geom: QEGeometry, pseudo_dir: Path, need_soc: bool) -> CardBlock:
    symbols = get_symbols(geom)
    if not symbols:
        raise SystemExit("ERROR: no elements found in ATOMIC_POSITIONS/ATOMIC_SPECIES.")
    masses = atomic_masses_from_geom(geom)
    lines: List[str] = []
    print("\nPseudopotential selection")
    print(f"Directory: {pseudo_dir}")
    print("SOC selected in at least one pipeline:", "yes" if need_soc else "no")
    for sym in symbols:
        cands = pseudo_candidates(pseudo_dir, sym, need_soc)
        if not cands:
            pseudo = ask(f"No UPF found for {sym}. Enter pseudo filename manually", f"{sym}.UPF")
        else:
            print(f"\n{sym} candidates:")
            for i, p in enumerate(cands[:20], start=1):
                print(f"  {i:2d}) {p.name}")
            choice = ask(f"Choose pseudo for {sym}", "1")
            try:
                idx = max(1, min(len(cands), int(choice))) - 1
                pseudo = cands[idx].name
            except ValueError:
                pseudo = choice
        mass = masses.get(sym, 0.0)
        if mass <= 0:
            mass_text = ask(f"Atomic mass for {sym}", "1.0")
            mass = float(mass_text)
        lines.append(f"{sym:<3s}  {mass:12.6f}  {pseudo}")
    return CardBlock("ATOMIC_SPECIES", lines)


def replace_or_add_card(cards: List[CardBlock], new_card: CardBlock) -> List[CardBlock]:
    out: List[CardBlock] = []
    replaced = False
    for card in cards:
        if card.name.upper() == new_card.name.upper():
            if not replaced:
                out.append(new_card)
                replaced = True
            continue
        if card.name.upper() == "K_POINTS":
            continue
        out.append(card)
    if not replaced:
        out.insert(0, new_card)
    return out


def base_cards_for_pw(geom: QEGeometry, species_card: CardBlock) -> List[CardBlock]:
    return replace_or_add_card(geom.cards, species_card)


def kpoints_automatic(mesh: Tuple[int, int, int]) -> CardBlock:
    return CardBlock("K_POINTS automatic", [f"{mesh[0]} {mesh[1]} {mesh[2]} 0 0 0"])


def kpoints_crystal_b() -> CardBlock:
    return CardBlock(
        "K_POINTS crystal_b",
        [
            "4",
            "0.000000 0.000000 0.000000 40 ! G",
            "0.500000 0.000000 0.000000 40 ! X",
            "0.500000 0.500000 0.000000 40 ! M",
            "0.000000 0.000000 0.000000 1  ! G",
        ],
    )


def kmesh_qe_card(kmesh_pl: Path, mesh: Tuple[int, int, int]) -> CardBlock:
    out = subprocess.check_output([str(kmesh_pl), str(mesh[0]), str(mesh[1]), str(mesh[2])], text=True)
    lines = out.strip().splitlines()
    if not lines or not lines[0].lower().startswith("k_points"):
        raise RuntimeError("kmesh.pl did not return QE K_POINTS output")
    return CardBlock(lines[0], lines[1:])


def kmesh_wannier_lines(kmesh_pl: Path, mesh: Tuple[int, int, int]) -> List[str]:
    out = subprocess.check_output(
        [str(kmesh_pl), str(mesh[0]), str(mesh[1]), str(mesh[2]), "wannier"],
        text=True,
    )
    return [line.rstrip() for line in out.splitlines() if line.strip()]


def make_pw_namelists(
    cfg: Config,
    geom: QEGeometry,
    pipeline: str,
    calculation: str,
    pressure: Optional[float],
    outdir: Path,
    prefix: str,
) -> List[Tuple[str, Dict[str, str]]]:
    old_system = {k.lower(): v for k, v in geom.namelists.get("SYSTEM", {}).items()}
    nat = old_system.get("nat", str(geom.nat()))
    ntyp = old_system.get("ntyp", str(geom.ntyp()))
    ibrav = old_system.get("ibrav", "0")

    control = {
        "calculation": qe_str(calculation),
        "prefix": qe_str(prefix),
        "outdir": qe_str(outdir),
        "pseudo_dir": qe_str(cfg.pseudo_dir),
        "tstress": ".true.",
        "tprnfor": ".true.",
        "verbosity": qe_str("high"),
    }
    system = {
        "ibrav": strip_quotes(ibrav),
        "nat": strip_quotes(nat),
        "ntyp": strip_quotes(ntyp),
        "ecutwfc": f"{cfg.ecutwfc:g}",
        "ecutrho": f"{cfg.ecutrho:g}",
        "occupations": qe_str(cfg.occupations),
        "smearing": qe_str(cfg.smearing),
        "degauss": f"{cfg.degauss:g}",
    }
    if cfg.nbnd:
        system["nbnd"] = str(cfg.nbnd)
    if needs_tb09(pipeline):
        system["input_dft"] = qe_str("tb09")
    else:
        system["input_dft"] = qe_str("PBE")
    if needs_soc(pipeline):
        system["noncolin"] = ".true."
        system["lspinorb"] = ".true."
    if calculation in {"nscf", "bands"}:
        system["nosym"] = ".true."
        system["noinv"] = ".true."

    electrons = {
        "conv_thr": cfg.conv_thr,
        "mixing_beta": f"{cfg.mixing_beta:g}",
        "electron_maxstep": "200",
    }
    out: List[Tuple[str, Dict[str, str]]] = [("CONTROL", control), ("SYSTEM", system), ("ELECTRONS", electrons)]
    if calculation == "vc-relax":
        out.append(("IONS", {"ion_dynamics": qe_str("bfgs")}))
        out.append(
            (
                "CELL",
                {
                    "cell_dynamics": qe_str("bfgs"),
                    "press": f"{pressure or 0.0:g}",
                    "press_conv_thr": "0.5",
                },
            )
        )
    return out


def write_run_script(path: Path, exe: Path, input_name: str, output_name: str) -> None:
    path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
EXE="{exe}"
if [[ ! -x "$EXE" ]]; then
  echo "ERROR: executable not found: $EXE" >&2
  exit 2
fi
if [[ -n "${{QE_LAUNCH:-}}" ]]; then
  ${{QE_LAUNCH}} "$EXE" -in "{input_name}" > "{output_name}" 2>&1
else
  "$EXE" -in "{input_name}" > "{output_name}" 2>&1
fi
""",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | 0o755)


def write_simple_run_script(path: Path, commands: str) -> None:
    path.write_text(commands, encoding="utf-8")
    path.chmod(path.stat().st_mode | 0o755)


def fractional_positions_for_win(geom: QEGeometry) -> List[Tuple[str, float, float, float]]:
    lattice = geom_to_lattice_vectors(geom)
    frac, _numbers = geom_to_seekpath_positions_numbers(geom, lattice=lattice)
    pos = geom.get_card("ATOMIC_POSITIONS")
    if not pos:
        return []
    symbols: List[str] = []
    for line in pos.lines:
        parts = line.split()
        if len(parts) >= 4:
            symbols.append(re.sub(r"\d+$", "", parts[0]).capitalize())
    out: List[Tuple[str, float, float, float]] = []
    for sym, xyz in zip(symbols, frac):
        out.append((sym, xyz[0], xyz[1], xyz[2]))
    return out


def write_wannier_win(path: Path, cfg: Config, geom: QEGeometry, pipeline: str, kmesh_lines: List[str], fermi: Optional[float] = None) -> None:
    lattice = geom_to_lattice_vectors(geom)
    positions = fractional_positions_for_win(geom)
    # 2026-05-20: cfg.dis_win / cfg.dis_froz are E_F-relative offsets.
    # The .win file needs absolute eV. Add E_F here if available.
    if fermi is not None:
        dis_win_abs  = (fermi + cfg.dis_win[0],  fermi + cfg.dis_win[1])
        dis_froz_abs = (fermi + cfg.dis_froz[0], fermi + cfg.dis_froz[1])
    else:
        # Fall back to absolute interpretation with a warning printed by caller.
        dis_win_abs  = cfg.dis_win
        dis_froz_abs = cfg.dis_froz
    lines: List[str] = [
        f"num_wann = {cfg.wannier_num_wann}",
    ]
    if cfg.nbnd:
        lines.append(f"num_bands = {cfg.nbnd}")
    lines.extend(
        [
            "num_iter = 400",
            "dis_num_iter = 500",
            "dis_mix_ratio = 0.5",
            f"dis_win_min = {dis_win_abs[0]:g}",
            f"dis_win_max = {dis_win_abs[1]:g}",
            f"dis_froz_min = {dis_froz_abs[0]:g}",
            f"dis_froz_max = {dis_froz_abs[1]:g}",
            "guiding_centres = true",
            f"mp_grid = {mesh_str(cfg.wannier_mesh)}",
            "bands_plot = true",
            "bands_num_points = 120",
            "bands_plot_format = gnuplot",
            "dos = true",
            f"dos_energy_min = {cfg.dos_range[0]:g}",
            f"dos_energy_max = {cfg.dos_range[1]:g}",
            f"dos_energy_step = {cfg.dos_deltae:g}",
            f"dos_kmesh = {mesh_str(cfg.wannier_dos_kmesh)}",
            "dos_adpt_smr = true",
            "kpath = true",
            "kpath_task = bands",
            "kpath_num_points = 120",
        ]
    )
    if needs_soc(pipeline):
        lines.append("spinors = true")
    if lattice:
        lines.extend(["", "begin unit_cell_cart", "angstrom"])
        for v in lattice:
            lines.append(f"{v[0]: .10f} {v[1]: .10f} {v[2]: .10f}")
        lines.append("end unit_cell_cart")
    if positions:
        lines.extend(["", "begin atoms_frac"])
        for sym, x, y, z in positions:
            lines.append(f"{sym:<3s} {x: .10f} {y: .10f} {z: .10f}")
        lines.append("end atoms_frac")
    lines.extend(
        [
            "",
            "begin kpoint_path",
            "G 0.000000 0.000000 0.000000 X 0.500000 0.000000 0.000000",
            "X 0.500000 0.000000 0.000000 S 0.500000 0.000000 0.146774",
            "S 0.500000 0.000000 0.146774 Y 0.000000 0.000000 0.146774",
            "Y 0.000000 0.000000 0.146774 G 0.000000 0.000000 0.000000",
            "G 0.000000 0.000000 0.000000 Z 0.000000 0.138257 0.000000",
            "Z 0.000000 0.138257 0.000000 U 0.500000 0.138257 0.000000",
            "U 0.500000 0.138257 0.000000 R 0.500000 0.138257 0.146774",
            "R 0.500000 0.138257 0.146774 T 0.000000 0.138257 0.146774",
            "T 0.000000 0.138257 0.146774 Z 0.000000 0.138257 0.000000",
            "Y 0.000000 0.000000 0.146774 T 0.000000 0.138257 0.146774",
            "U 0.500000 0.138257 0.000000 X 0.500000 0.000000 0.000000",
            "S 0.500000 0.000000 0.146774 R 0.500000 0.138257 0.146774",
            "end kpoint_path",
            "",
            "begin projections",
        ]
    )
    for item in cfg.wannier_projections.split(";"):
        item = item.strip()
        if item:
            lines.append(item)
    lines.extend(["end projections", "", "begin kpoints"])
    lines.extend(kmesh_lines)
    lines.append("end kpoints")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pw2wan(path: Path, cfg: Config, prefix: str, outdir: Path, pipeline: str) -> None:
    extra = "  write_spn = .true.\n" if needs_soc(pipeline) else ""
    path.write_text(
        f"""&INPUTPP
  outdir = {qe_str(outdir)}
  prefix = {qe_str(prefix)}
  seedname = 'wannier90'
  spin_component = 'none'
  wan_mode = 'standalone'
  write_mmn = .true.
  write_amn = .true.
  write_unk = .false.
{extra}/
""",
        encoding="utf-8",
    )


def write_sync_helper(case_dir: Path, nat: int) -> None:
    helper = case_dir / "sync_relaxed_structure.py"
    helper.write_text(
        f"""#!/usr/bin/env python3
from pathlib import Path
import sys

NAT = {nat}
CARDS = ("ATOMIC_SPECIES", "ATOMIC_POSITIONS", "K_POINTS", "CELL_PARAMETERS", "HUBBARD")

def read_final(path):
    lines = Path(path).read_text(errors="ignore").splitlines()
    start = 0
    for i, line in enumerate(lines):
        if "Begin final coordinates" in line:
            start = i
    cell = []
    pos = []
    i = start
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("CELL_PARAMETERS"):
            cell = [lines[i].strip(), lines[i+1].strip(), lines[i+2].strip(), lines[i+3].strip()]
            i += 4
            continue
        if s.startswith("ATOMIC_POSITIONS"):
            pos = [lines[i].strip()]
            j = i + 1
            while j < len(lines) and len(pos) <= NAT:
                if lines[j].strip() and not lines[j].strip().startswith("End final"):
                    pos.append(lines[j].strip())
                j += 1
            i = j
            continue
        i += 1
    if not cell or not pos:
        raise SystemExit(f"Could not extract final CELL_PARAMETERS/ATOMIC_POSITIONS from {{path}}")
    return cell, pos

def replace_card(lines, block):
    name = block[0].split()[0].upper()
    out = []
    i = 0
    replaced = False
    while i < len(lines):
        first = lines[i].strip().split()[0].upper() if lines[i].strip() else ""
        if first == name:
            out.extend(block)
            replaced = True
            i += 1
            while i < len(lines):
                s = lines[i].strip()
                token = s.split()[0].upper() if s else ""
                if s.startswith("&") or token in CARDS:
                    break
                i += 1
            continue
        out.append(lines[i])
        i += 1
    if not replaced:
        out.extend([""] + block)
    return out

def patch(path, cell, pos):
    p = Path(path)
    lines = p.read_text(errors="ignore").splitlines()
    lines = replace_card(lines, cell)
    lines = replace_card(lines, pos)
    p.write_text("\\n".join(lines).rstrip() + "\\n")

if __name__ == "__main__":
    cell, pos = read_final("01_vc_relax/pw.out")
    for arg in sys.argv[1:]:
        patch(arg, cell, pos)
""",
        encoding="utf-8",
    )
    helper.chmod(helper.stat().st_mode | 0o755)


def write_case_readme(case_dir: Path, cfg: Config, label: str, pressure: str) -> None:
    (case_dir / "README_case.md").write_text(
        f"""# {cfg.system_name} QE Pressure Case {label}

- Pressure: {pressure} GPa
- QE `press`: {pressure_kbar(pressure):g} kbar
- Pipelines: {", ".join(cfg.pipelines)}
- Wannier pipelines: {", ".join(cfg.wannier_pipelines) if cfg.wannier_mode else "disabled"}

Run one direct DOS/band workflow:

```bash
bash run_everything.sh pbe_tb09_soc
```

Run one Wannier workflow:

```bash
bash run_wannier.sh pbe_tb09_soc
```

After `vc-relax`, the runner calls `sync_relaxed_structure.py` to patch the final relaxed
`CELL_PARAMETERS` and `ATOMIC_POSITIONS` into all follow-up PW inputs.
""",
        encoding="utf-8",
    )


def generate_workflow(cfg: Config, geom: QEGeometry, species_card: CardBlock) -> Path:
    for p in cfg.pipelines + cfg.wannier_pipelines:
        if p not in VALID_PIPELINES:
            raise SystemExit(f"ERROR: unknown pipeline: {p}")
    electronic_pipelines: List[str] = []
    for pipeline in cfg.pipelines + cfg.wannier_pipelines:
        if pipeline not in electronic_pipelines:
            electronic_pipelines.append(pipeline)
    workflow_root = cfg.target_root / cfg.workflow_name
    workflow_root.mkdir(parents=True, exist_ok=True)
    cards = base_cards_for_pw(geom, species_card)
    need_pseudos = {line.split()[2] for line in species_card.lines if len(line.split()) >= 3}
    missing = [p for p in need_pseudos if not (cfg.pseudo_dir / p).exists()]
    if missing:
        print("WARNING: these pseudopotential files were not found in pseudo_dir:", ", ".join(missing))

    for pressure in cfg.pressures_gpa:
        label = pressure_label(pressure)
        case_dir = workflow_root / label
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "tmp").mkdir(exist_ok=True)
        nat = geom.nat()
        write_sync_helper(case_dir, nat)

        relax_dir = case_dir / "01_vc_relax"
        relax_dir.mkdir(exist_ok=True)
        relax_prefix = f"{cfg.prefix_base}_{label.lower()}_relax"
        relax_outdir = (case_dir / "tmp" / "relax").resolve()
        relax_outdir.mkdir(parents=True, exist_ok=True)
        nl = make_pw_namelists(cfg, geom, "pbe", "vc-relax", pressure_kbar(pressure), relax_outdir, relax_prefix)
        write_qe_input(relax_dir / "pw.in", nl, cards + [kpoints_automatic(cfg.relax_mesh)])
        write_run_script(relax_dir / "run.sh", PW_DEFAULT, "pw.in", "pw.out")

        run_cases: Dict[str, Dict[str, Path]] = {}
        for pipeline in electronic_pipelines:
            suffix = pipeline
            prefix = f"{cfg.prefix_base}_{label.lower()}_{suffix}"
            outdir = (case_dir / "tmp" / suffix).resolve()
            outdir.mkdir(parents=True, exist_ok=True)
            scf_dir = case_dir / f"02_scf_{suffix}"
            nscf_dir = case_dir / f"03_nscf_dos_{suffix}"
            dos_dir = case_dir / f"04_dos_{suffix}"
            pdos_dir = case_dir / f"05_projwfc_{suffix}"
            bands_dir = case_dir / f"06_bands_{suffix}"
            bands_post_dir = case_dir / f"07_bands_post_{suffix}"
            for d in (scf_dir, nscf_dir, dos_dir, pdos_dir, bands_dir, bands_post_dir):
                d.mkdir(exist_ok=True)
            write_qe_input(
                scf_dir / "pw.in",
                make_pw_namelists(cfg, geom, pipeline, "scf", None, outdir, prefix),
                cards + [kpoints_automatic(cfg.scf_mesh)],
            )
            write_qe_input(
                nscf_dir / "pw.in",
                make_pw_namelists(cfg, geom, pipeline, "nscf", None, outdir, prefix),
                cards + [kpoints_automatic(cfg.dos_mesh)],
            )
            (dos_dir / "dos.in").write_text(
                f"""&DOS
  outdir = {qe_str(outdir)}
  prefix = {qe_str(prefix)}
  fildos = '{cfg.prefix_base}.{suffix}.dos'
  Emin = {cfg.dos_range[0]:g}
  Emax = {cfg.dos_range[1]:g}
  DeltaE = {cfg.dos_deltae:g}
/
""",
                encoding="utf-8",
            )
            (pdos_dir / "projwfc.in").write_text(
                f"""&PROJWFC
  outdir = {qe_str(outdir)}
  prefix = {qe_str(prefix)}
  filpdos = '{cfg.prefix_base}.{suffix}.pdos'
  Emin = {cfg.dos_range[0]:g}
  Emax = {cfg.dos_range[1]:g}
  DeltaE = {cfg.dos_deltae:g}
/
""",
                encoding="utf-8",
            )
            write_qe_input(
                bands_dir / "pw.in",
                make_pw_namelists(cfg, geom, pipeline, "bands", None, outdir, prefix),
                cards + [kpoints_crystal_b()],
            )
            (bands_post_dir / "bands.in").write_text(
                f"""&BANDS
  outdir = {qe_str(outdir)}
  prefix = {qe_str(prefix)}
  filband = '{cfg.prefix_base}.{suffix}.bands'
/
""",
                encoding="utf-8",
            )
            write_run_script(scf_dir / "run.sh", PW_DEFAULT, "pw.in", "pw.out")
            write_run_script(nscf_dir / "run.sh", PW_DEFAULT, "pw.in", "pw.out")
            write_run_script(dos_dir / "run.sh", DOS_DEFAULT, "dos.in", "dos.out")
            write_run_script(pdos_dir / "run.sh", PROJWFC_DEFAULT, "projwfc.in", "projwfc.out")
            write_run_script(bands_dir / "run.sh", PW_DEFAULT, "pw.in", "pw.out")
            write_run_script(bands_post_dir / "run.sh", BANDS_DEFAULT, "bands.in", "bands.out")
            run_cases[pipeline] = {
                "scf": scf_dir,
                "nscf": nscf_dir,
                "dos": dos_dir,
                "pdos": pdos_dir,
                "bands": bands_dir,
                "bands_post": bands_post_dir,
            }

        wannier_cases: Dict[str, Path] = {}
        if cfg.wannier_mode:
            single_wannier_pipeline = len(cfg.wannier_pipelines) == 1
            for pipeline in cfg.wannier_pipelines:
                suffix = pipeline
                prefix = f"{cfg.prefix_base}_{label.lower()}_{suffix}"
                outdir = (case_dir / "tmp" / suffix).resolve()
                wann_dir = case_dir / "wannier" if single_wannier_pipeline else case_dir / "wannier" / suffix
                wann_dir.mkdir(parents=True, exist_ok=True)
                kcard = kmesh_qe_card(KMESH_DEFAULT, cfg.wannier_mesh)
                write_qe_input(
                    wann_dir / "pw.nscf.in",
                    make_pw_namelists(cfg, geom, pipeline, "nscf", None, outdir, prefix),
                    cards + [kcard],
                )
                write_wannier_win(
                    wann_dir / "wannier90.win",
                    cfg,
                    geom,
                    pipeline,
                    kmesh_wannier_lines(KMESH_DEFAULT, cfg.wannier_mesh),
                    fermi=cfg.reference_fermi,
                )
                if cfg.reference_fermi is None:
                    print(
                        f"  WARNING: no reference E_F supplied; dis_win/dis_froz in "
                        f"{wann_dir/'wannier90.win'} are written as raw offsets. "
                        f"Edit the .win after pw.scf/pw.nscf complete and add E_F to both windows."
                    )
                write_pw2wan(wann_dir / "pw2wan.in", cfg, prefix, outdir, pipeline)
                write_run_script(wann_dir / "run_nscf.sh", PW_DEFAULT, "pw.nscf.in", "pw.nscf.out")
                write_simple_run_script(
                    wann_dir / "run_wannier90.sh",
                    f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
W90="{W90_DEFAULT}"
POSTW90="{POSTW90_DEFAULT}"
PW2WAN="{PW2WAN_DEFAULT}"
for exe in "$W90" "$PW2WAN"; do
  if [[ ! -x "$exe" ]]; then
    echo "ERROR: executable not found: $exe" >&2
    exit 2
  fi
done
"$W90" -pp wannier90 > wannier90.pp.out 2>&1
if [[ -n "${{QE_LAUNCH:-}}" ]]; then
  ${{QE_LAUNCH}} "$PW2WAN" -in pw2wan.in > pw2wan.out 2>&1
else
  "$PW2WAN" -in pw2wan.in > pw2wan.out 2>&1
fi
"$W90" wannier90 > wannier90.out 2>&1
if [[ -n "${{POSTW90_CMD:-}}" ]]; then
  bash -lc "${{POSTW90_CMD}} wannier90 > postw90.out 2>&1"
elif [[ -x "$POSTW90" ]]; then
  "$POSTW90" wannier90 > postw90.out 2>&1
else
  echo "postw90.x not executable; skipped."
fi
""",
                )
                wannier_cases[pipeline] = wann_dir

        followups: List[str] = []
        for paths in run_cases.values():
            followups.extend(str((paths[k] / "pw.in").relative_to(case_dir)) for k in ("scf", "nscf", "bands"))
        for wdir in wannier_cases.values():
            followups.append(str((wdir / "pw.nscf.in").relative_to(case_dir)))
        followup_args = " ".join(f'"{p}"' for p in followups)
        write_simple_run_script(
            case_dir / "sync_relaxed_structure.sh",
            f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 sync_relaxed_structure.py {followup_args}
echo "Updated follow-up inputs with relaxed structure."
""",
        )

        case_lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            'cd "$(dirname "$0")"',
            "if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then",
            "  source /home/shahi/bin/dft_tools/core_affinity.sh",
            "  dft_configure_core_affinity",
            "fi",
            f'export QE_LAUNCH="${{QE_LAUNCH:-{cfg.qe_launch}}}"',
            "",
            'if [[ $# -ne 1 ]]; then echo "Usage: bash run_everything.sh <pipeline>"; exit 2; fi',
            'pipeline="$1"',
            "case \"$pipeline\" in",
        ]
        for pipeline, paths in run_cases.items():
            case_lines.extend(
                [
                    f"  {pipeline})",
                    f'    scf="{paths["scf"].name}"; nscf="{paths["nscf"].name}"; dos="{paths["dos"].name}"; pdos="{paths["pdos"].name}"; bands="{paths["bands"].name}"; bandsp="{paths["bands_post"].name}"',
                    "    ;;",
                ]
            )
        case_lines.extend(
            [
                '  *) echo "Unknown pipeline: $pipeline"; exit 2 ;;',
                "esac",
                'DFT_NOTIFY_SCRIPT="${DFT_NOTIFY_SCRIPT:-/home/shahi/bin/dft_tools/notify.sh}"',
                "notify_dft_exit() {",
                "  local rc=$?",
                '  if [[ "${DFT_NOTIFY:-0}" == "1" ]]; then',
                '    if [[ "$rc" -eq 0 ]]; then',
                '      "$DFT_NOTIFY_SCRIPT" success "QE direct workflow completed: ${pipeline}" "Folder: $(pwd)" || true',
                "    else",
                '      "$DFT_NOTIFY_SCRIPT" failed "QE direct workflow failed: ${pipeline}" "Folder: $(pwd)',
                'Exit code: $rc',
                'Check pw.out, dos.out, projwfc.out, and bands outputs." || true',
                "    fi",
                "  fi",
                '  exit "$rc"',
                "}",
                "trap notify_dft_exit EXIT",
                'if [[ ! -f 01_vc_relax/pw.out ]] || ! grep -q "JOB DONE" 01_vc_relax/pw.out; then',
                '  echo "[1/8] vc-relax"',
                "  ( cd 01_vc_relax && bash run.sh )",
                "fi",
                'echo "[2/8] sync relaxed structure"',
                "bash sync_relaxed_structure.sh",
                'echo "[3/8] scf"',
                '( cd "$scf" && bash run.sh )',
                'echo "[4/8] nscf DOS"',
                '( cd "$nscf" && bash run.sh )',
                'echo "[5/8] dos.x"',
                '( cd "$dos" && bash run.sh )',
                'echo "[6/8] projwfc.x"',
                '( cd "$pdos" && bash run.sh )',
                'echo "[7/8] bands pw.x"',
                '( cd "$bands" && bash run.sh )',
                'echo "[8/8] bands.x"',
                '( cd "$bandsp" && bash run.sh )',
            ]
        )
        write_simple_run_script(case_dir / "run_everything.sh", "\n".join(case_lines) + "\n")

        if cfg.wannier_mode:
            wlines = [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'cd "$(dirname "$0")"',
                "if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then",
                "  source /home/shahi/bin/dft_tools/core_affinity.sh",
                "  dft_configure_core_affinity",
                "fi",
                f'export QE_LAUNCH="${{QE_LAUNCH:-{cfg.qe_launch}}}"',
                "",
                'if [[ $# -ne 1 ]]; then echo "Usage: bash run_wannier.sh <pipeline>"; exit 2; fi',
                'pipeline="$1"',
                "case \"$pipeline\" in",
            ]
            for pipeline, wdir in wannier_cases.items():
                scf_dir = run_cases[pipeline]["scf"].name
                wlines.extend([f"  {pipeline}) wannier_dir=\"{wdir.relative_to(case_dir)}\"; scf=\"{scf_dir}\" ;;"])
            wlines.extend(
                [
                    '  *) echo "Unknown Wannier pipeline: $pipeline"; exit 2 ;;',
                    "esac",
                    'DFT_NOTIFY_SCRIPT="${DFT_NOTIFY_SCRIPT:-/home/shahi/bin/dft_tools/notify.sh}"',
                    "notify_dft_exit() {",
                    "  local rc=$?",
                    '  if [[ "${DFT_NOTIFY:-0}" == "1" ]]; then',
                    '    if [[ "$rc" -eq 0 ]]; then',
                    '      "$DFT_NOTIFY_SCRIPT" success "QE Wannier workflow completed: ${pipeline}" "Folder: $(pwd)" || true',
                    "    else",
                    '      "$DFT_NOTIFY_SCRIPT" failed "QE Wannier workflow failed: ${pipeline}" "Folder: $(pwd)',
                    'Exit code: $rc',
                    'Check NSCF, pw2wannier90, wannier90, and postw90 outputs." || true',
                    "    fi",
                    "  fi",
                    '  exit "$rc"',
                    "}",
                    "trap notify_dft_exit EXIT",
                    'if [[ ! -f 01_vc_relax/pw.out ]] || ! grep -q "JOB DONE" 01_vc_relax/pw.out; then',
                    '  echo "[1/5] vc-relax"',
                    "  ( cd 01_vc_relax && bash run.sh )",
                    "fi",
                    'echo "[2/5] sync relaxed structure"',
                    "bash sync_relaxed_structure.sh",
                    'if [[ ! -f "$scf/pw.out" ]] || ! grep -q "JOB DONE" "$scf/pw.out"; then',
                    '  echo "[3/5] SCF for $pipeline"',
                    '  ( cd "$scf" && bash run.sh )',
                    "else",
                    '  echo "[3/5] SCF for $pipeline already complete"',
                    "fi",
                    'echo "[4/5] Wannier NSCF full mesh"',
                    '( cd "$wannier_dir" && bash run_nscf.sh )',
                    'echo "[5/5] wannier90/pw2wannier90/postw90"',
                    '( cd "$wannier_dir" && bash run_wannier90.sh )',
                ]
            )
            write_simple_run_script(case_dir / "run_wannier.sh", "\n".join(wlines) + "\n")
        write_case_readme(case_dir, cfg, label, pressure)

    write_top_level_files(workflow_root, cfg)
    return workflow_root


def write_top_level_files(root: Path, cfg: Config) -> None:
    direct_runner = root / "run_all_pressures.sh"
    direct_runner.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
export QE_LAUNCH="${{QE_LAUNCH:-{cfg.qe_launch}}}"
if [[ $# -ne 1 ]]; then
  echo "Usage: bash run_all_pressures.sh <pipeline>" >&2
  exit 2
fi
pipeline="$1"
DFT_NOTIFY_SCRIPT="${{DFT_NOTIFY_SCRIPT:-/home/shahi/bin/dft_tools/notify.sh}}"
notify_dft_exit() {{
  local rc=$?
  if [[ "${{DFT_NOTIFY:-0}}" == "1" ]]; then
    if [[ "$rc" -eq 0 ]]; then
      "$DFT_NOTIFY_SCRIPT" success "QE all-pressure direct workflow completed: $pipeline" "Folder: $(pwd)" || true
    else
      "$DFT_NOTIFY_SCRIPT" failed "QE all-pressure direct workflow failed: $pipeline" "Folder: $(pwd)
Exit code: $rc" || true
    fi
  fi
  exit "$rc"
}}
trap notify_dft_exit EXIT
for d in P*; do
  [[ -d "$d" ]] || continue
  echo "==> $d direct DOS/band: $pipeline"
  ( cd "$d" && bash run_everything.sh "$pipeline" )
done
""",
        encoding="utf-8",
    )
    direct_runner.chmod(direct_runner.stat().st_mode | 0o755)
    if cfg.wannier_mode:
        wann_runner = root / "run_all_pressures_wannier.sh"
        wann_runner.write_text(
            f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
export QE_LAUNCH="${{QE_LAUNCH:-{cfg.qe_launch}}}"
if [[ $# -ne 1 ]]; then
  echo "Usage: bash run_all_pressures_wannier.sh <pipeline>" >&2
  exit 2
fi
pipeline="$1"
DFT_NOTIFY_SCRIPT="${{DFT_NOTIFY_SCRIPT:-/home/shahi/bin/dft_tools/notify.sh}}"
notify_dft_exit() {{
  local rc=$?
  if [[ "${{DFT_NOTIFY:-0}}" == "1" ]]; then
    if [[ "$rc" -eq 0 ]]; then
      "$DFT_NOTIFY_SCRIPT" success "QE all-pressure Wannier workflow completed: $pipeline" "Folder: $(pwd)" || true
    else
      "$DFT_NOTIFY_SCRIPT" failed "QE all-pressure Wannier workflow failed: $pipeline" "Folder: $(pwd)
Exit code: $rc" || true
    fi
  fi
  exit "$rc"
}}
trap notify_dft_exit EXIT
for d in P*; do
  [[ -d "$d" ]] || continue
  echo "==> $d Wannier: $pipeline"
  ( cd "$d" && bash run_wannier.sh "$pipeline" )
done
""",
            encoding="utf-8",
        )
        wann_runner.chmod(wann_runner.stat().st_mode | 0o755)

    (root / "README.md").write_text(
        f"""# {cfg.system_name} QE Bulk Pressure Workflow

Generated from: `{cfg.source}`

Pressure cases: {", ".join(cfg.pressures_gpa)} GPa

Pipelines:

- `pbe`
- `pbe_soc`
- `pbe_tb09`
- `pbe_tb09_soc`

Settings:

- `ecutwfc = {cfg.ecutwfc:g} Ry`
- `ecutrho = {cfg.ecutrho:g} Ry`
- `nbnd = {cfg.nbnd if cfg.nbnd else "QE default"}`
- `pseudo_dir = {cfg.pseudo_dir}`
- `relax_mesh = {mesh_token(cfg.relax_mesh)}`
- `scf_mesh = {mesh_token(cfg.scf_mesh)}`
- `dos_mesh = {mesh_token(cfg.dos_mesh)}`
- `wannier_mesh = {mesh_token(cfg.wannier_mesh)}`

Run all direct QE DOS/band calculations:

```bash
bash run_all_pressures.sh pbe_tb09_soc
```

Run all Wannier calculations:

```bash
bash run_all_pressures_wannier.sh pbe_tb09_soc
```

Email notifications:

```bash
DFT notify_test --setup
DFT notify_test --test
DFT_NOTIFY=1 bash run_all_pressures.sh pbe_tb09_soc
```

TB09/mBJ note: this QE build has LIBXC enabled, and the generator uses
`input_dft='tb09'`. Validate TB09 carefully because pseudopotential TB09/mBJ is
less standard than all-electron WIEN2k mBJ or VASP-style workflows.
""",
        encoding="utf-8",
    )
    (root / "HOW_TO_RUN_QE_WANNIER.md").write_text(
        f"""# Step-By-Step QE + Wannier90 Pressure Workflow

## 1. Enter A Pressure Folder

```bash
cd {root}/P0
```

## 2. Run Direct QE DOS/Band

```bash
bash run_everything.sh pbe_tb09_soc
```

This performs:

1. `vc-relax` at the selected pressure.
2. Structure sync from `01_vc_relax/pw.out`.
3. SCF.
4. NSCF for DOS/PDOS.
5. `dos.x`.
6. `projwfc.x`.
7. `pw.x` band path.
8. `bands.x`.

## 3. Run Wannier90

```bash
bash run_wannier.sh pbe_tb09_soc
```

This performs:

1. `vc-relax` if needed.
2. Structure sync.
3. NSCF on the full uniform Wannier mesh from `kmesh.pl`.
4. `wannier90.x -pp wannier90`.
5. `pw2wannier90.x -in pw2wan.in`.
6. `wannier90.x wannier90`.
7. `postw90.x wannier90`.

## 4. Important Checks Before Publication

- Wannier inputs are written under `wannier/` when one Wannier pipeline is selected
  for a pressure case. If multiple Wannier pipelines are selected in one case, they
  are written under `wannier/<pipeline>/`.
- SOC pipelines generate SOC Wannier inputs (`noncolin`, `lspinorb`, `spinors=true`);
  non-SOC pipelines generate non-SOC Wannier inputs.
- The generated `begin kpoint_path` uses the ZrTe5 orthorhombic path used by the
  NanoLabo/QE band calculation; edit it if the structure/path changes.
- Compare direct QE bands from `07_bands_post_*` with the Wannier-interpolated band.
- Check `wannier90.wout` spread convergence.
- For SOC, confirm your pseudopotentials are fully relativistic.
- For TB09/mBJ, compare against PBE/PBE+SOC and treat results as sensitive to pseudo choice.

## 5. Email Notifications

Configure and test SMTP email notification:

```bash
DFT notify_test --setup
DFT notify_test --test
```

Enable notification for one run:

```bash
DFT_NOTIFY=1 bash run_everything.sh pbe_tb09_soc
DFT_NOTIFY=1 bash run_wannier.sh pbe_tb09_soc
```

The runner sends success or failure email at exit. Notifications use `/home/shahi/bin/dft_tools/notify.sh` and `~/.notify_email.conf`.

## 6. Executables Used

- `pw.x`: `{PW_DEFAULT}`
- `dos.x`: `{DOS_DEFAULT}`
- `projwfc.x`: `{PROJWFC_DEFAULT}`
- `bands.x`: `{BANDS_DEFAULT}`
- `pw2wannier90.x`: `{PW2WAN_DEFAULT}`
- `wannier90.x`: `{W90_DEFAULT}`
- `postw90.x`: `{POSTW90_DEFAULT}`
- `kmesh.pl`: `{KMESH_DEFAULT}`
""",
        encoding="utf-8",
    )


def collect_config_interactive() -> Tuple[Config, QEGeometry, CardBlock]:
    cores = detect_cores()
    mem_gb = detect_mem_gb()
    rec_relax, rec_scf, rec_dos, rec_wann = recommend_meshes(cores, mem_gb)
    print("QE pressure/Wannier workflow generator")
    print(f"Detected machine: {cores} core(s), {mem_gb} GB RAM")
    source = Path(ask("QE geometry input or CIF file", "espresso.geom.in")).expanduser().resolve()
    if not source.exists():
        raise SystemExit(f"ERROR: source file not found: {source}")
    geom = parse_structure_file(source)
    target_root = Path(ask("Target root folder", str(source.parent))).expanduser().resolve()
    system_name = ask("System/material name", source.parent.name)
    prefix_base = ask("QE prefix base", re.sub(r"[^A-Za-z0-9_]+", "_", system_name).strip("_") or "qe")
    workflow_name = ask("Workflow folder name", "qe_bulk_pressure_workflow")
    pseudo_dir = Path(ask("Pseudopotential directory", str(Path.home() / "pseudopotentials"))).expanduser().resolve()
    if not pseudo_dir.exists():
        print(f"WARNING: pseudo_dir does not exist yet: {pseudo_dir}")
    pressures = ask("Pressures in GPa", "0 2 4 6").split()
    pipeline_text = ask("Pipelines", "pbe pbe_soc pbe_tb09 pbe_tb09_soc")
    pipelines = pipeline_text.split()
    wannier_mode = ask_yes_no("Generate Wannier folders and runners?", True)
    wannier_pipelines = ask("Wannier pipelines", "pbe_tb09_soc").split() if wannier_mode else []
    need_soc = any(needs_soc(p) for p in pipelines + wannier_pipelines)
    species_card = choose_pseudos_interactive(geom, pseudo_dir, need_soc)

    print("\nPlane-wave settings")
    ecutwfc = float(ask("ecutwfc (Ry)", "80"))
    ecutrho = float(ask("ecutrho (Ry)", str(int(ecutwfc * 8))))
    nbnd_text = ask("nbnd (blank = QE default)", "")
    nbnd = int(nbnd_text) if nbnd_text else None
    occupations = ask("occupations", "smearing")
    smearing = ask("smearing", "mv")
    degauss = float(ask("degauss (Ry)", "0.01"))
    conv_thr = ask("electron conv_thr", "1.0d-8")
    mixing_beta = float(ask("mixing_beta", "0.3"))

    print("\nK-mesh settings")
    relax_mesh = parse_mesh(ask("relax mesh", mesh_token(rec_relax)))
    scf_mesh = parse_mesh(ask("scf mesh", mesh_token(rec_scf)))
    dos_mesh = parse_mesh(ask("DOS mesh", mesh_token(rec_dos)))
    wannier_mesh = parse_mesh(ask("Wannier NSCF mesh", mesh_token(rec_wann)))

    nprocs = int(ask("MPI processes", os.environ.get("DFT_NPROCS", str(cores))))
    if nprocs <= 1:
        default_launch = ""
    else:
        rankfile = os.environ.get("QE_RANKFILE") or os.environ.get("DFT_RANKFILE")
        default_launch = os.environ.get("QE_LAUNCH") or (
            f"mpirun -np {nprocs} --map-by rankfile:file={rankfile}" if rankfile else f"mpirun -np {nprocs}"
        )
    qe_launch = ask("QE_LAUNCH command used by generated runners (blank = serial)", default_launch)

    print("\nWannier settings (energies are E_F-relative: prompts ask for offsets, code adds E_F at write time)")
    wannier_num_wann = int(ask("num_wann", "40"))
    wannier_projections = ask("Wannier projections separated by ';'", "Zr:d;Te:p")
    # 2026-05-20: prompts are now E_F-relative offsets; the wizard adds E_F before writing the .win.
    # Old absolute defaults (-8..+8 outer, -2..+2 inner) put the frozen window entirely below E_F
    # for metals like ZrTe5 (E_F ~ 6.95 eV), causing ~0.3 eV interpolation MAE near E_F.
    dis_win = parse_float_pair(ask("dis_win  offsets from E_F  (eV)", "-8 +10"))
    dis_froz = parse_float_pair(ask("dis_froz offsets from E_F  (eV) — must bracket E_F", "-2 +2"))
    dos_range = parse_float_pair(ask("DOS Emin Emax (eV, absolute E−E_F-shifted at plot time)", "-8 8"))
    dos_deltae = float(ask("DOS DeltaE (eV)", "0.01"))
    wannier_dos_kmesh = parse_mesh(ask("postw90 DOS interpolation kmesh", "60x60x40"))
    ef_text = ask("Reference E_F in eV (used to shift dis_win/dis_froz to absolute eV; blank = patch .win manually after SCF)", "")
    reference_fermi = float(ef_text) if ef_text.strip() else None

    cfg = Config(
        source=source,
        target_root=target_root,
        workflow_name=workflow_name,
        system_name=system_name,
        prefix_base=prefix_base,
        pseudo_dir=pseudo_dir,
        pressures_gpa=pressures,
        pipelines=pipelines,
        wannier_mode=wannier_mode,
        wannier_pipelines=wannier_pipelines,
        ecutwfc=ecutwfc,
        ecutrho=ecutrho,
        nbnd=nbnd,
        occupations=occupations,
        smearing=smearing,
        degauss=degauss,
        conv_thr=conv_thr,
        mixing_beta=mixing_beta,
        relax_mesh=relax_mesh,
        scf_mesh=scf_mesh,
        dos_mesh=dos_mesh,
        wannier_mesh=wannier_mesh,
        nprocs=nprocs,
        qe_launch=qe_launch,
        wannier_num_wann=wannier_num_wann,
        wannier_projections=wannier_projections,
        dis_win=dis_win,
        dis_froz=dis_froz,
        dos_range=dos_range,
        dos_deltae=dos_deltae,
        wannier_dos_kmesh=wannier_dos_kmesh,
        reference_fermi=reference_fermi,
    )
    return cfg, geom, species_card


def main() -> int:
    for exe in (PW_DEFAULT, DOS_DEFAULT, PROJWFC_DEFAULT, BANDS_DEFAULT, PW2WAN_DEFAULT, W90_DEFAULT, KMESH_DEFAULT):
        if not exe.exists():
            print(f"WARNING: executable/helper not found: {exe}")
    cfg, geom, species_card = collect_config_interactive()
    root = generate_workflow(cfg, geom, species_card)
    print(f"\nCreated QE workflow at: {root}")
    print("Read:", root / "HOW_TO_RUN_QE_WANNIER.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
