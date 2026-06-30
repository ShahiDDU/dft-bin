#!/usr/bin/env python3
"""
qe_nanolabo_gui.py

Desktop starter GUI for Quantum ESPRESSO workflows.

This is intentionally a practical first layer over the existing QE helper
scripts in this account. It gives a nanoLabo-like workflow surface:

- import a structure from QE input or any ASE-readable file
- choose common SCF/relax/DOS/band parameters
- preview generated pw.x input
- generate workflow folders using the existing QE workflow generator
- run a selected input file and stream output
- parse basic QE output quantities
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

try:
    from ase.data import atomic_masses, atomic_numbers
    from ase.io import read as ase_read
except Exception:  # pragma: no cover - GUI still opens without ASE.
    atomic_masses = None
    atomic_numbers = None
    ase_read = None


HOME = Path.home()
THIS_DIR = Path(__file__).resolve().parent
BACKEND_CANDIDATES = [
    HOME / "Dropbox/Linux/Python_script/qe_input_workflow_wizard_extended_v4.py",
    THIS_DIR / "QE.py",
]
DEFAULT_BACKEND = next((p for p in BACKEND_CANDIDATES if p.exists()), BACKEND_CANDIDATES[-1])
NANOLABO_ROOT = Path("/opt/AdvanceSoft/NanoLabo")
NANOLABO_PSEUDO = NANOLABO_ROOT / "pseudopot"
NANOLABO_QE = NANOLABO_ROOT / "exec.LINUX/qe_parallel"
NANOLABO_MPI = NANOLABO_ROOT / "exec.LINUX/mpi/bin/mpirun"
NANOLABO_LAUNCHER = NANOLABO_ROOT / "bin/nanolabo.sh"
DEFAULT_PW = next(
    (
        p
        for p in [
            NANOLABO_QE / "pw.x",
            Path(shutil.which("pw.x") or ""),
            Path("/home/shahi/software/gnu/QE7.5/PW/src/pw.x"),
        ]
        if str(p) and p.exists()
    ),
    Path(shutil.which("pw.x") or "/home/shahi/software/gnu/QE7.5/PW/src/pw.x"),
)
DEFAULT_MPIRUN = next(
    (
        p
        for p in [
            NANOLABO_MPI,
            Path(shutil.which("mpirun") or ""),
            Path(shutil.which("mpiexec") or ""),
        ]
        if str(p) and p.exists()
    ),
    Path(shutil.which("mpirun") or shutil.which("mpiexec") or "mpirun"),
)
DEFAULT_PROJECT_ROOT = HOME / "QE_GUI_Projects"
DEFAULT_PSEUDO_DIRS = [
    NANOLABO_PSEUDO,
    HOME / "Dropbox/Linux/QE/pseudopot",
    HOME / ".nanolabo/.pseudopot",
    HOME / "software/gnu/q-e-qe-7.4/pseudo",
    HOME / "qmatsuite/resources/pseudo",
]
QE_OPTIONS_DB_PATH = THIS_DIR / "qe_options_db.json"

COMMON_INPUT_DFT_VALUES = [
    "PBE", "PBEsol", "LDA", "BLYP", "BP", "PW91", "revPBE",
    "PBE0", "HSE", "B3LYP", "B3LYP-V1R", "B3LYP-V3R", "GAUPBE",
    "vdW-DF", "vdW-DF2", "rev-vdW-DF2", "vdW-DF-cx", "rVV10",
    "SCAN", "rSCAN", "r2SCAN", "TPSS", "M06L",
]
MAGNETIC_ELEMENTS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "U", "Np", "Pu", "Am", "Cm",
}
CORRELATED_ELEMENTS = {
    "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
    "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "U",
}
NONMETALS = {"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "Se", "Br", "I"}
LIGHT_ORGANIC_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl"}
LAYERED_HINT_ELEMENTS = {"S", "Se", "Te", "Mo", "W", "V", "Ti", "Zr", "Hf", "Bi", "Sb", "Sn", "Ge"}
PROFILE_VALUES = [
    "auto",
    "metal",
    "semiconductor/insulator",
    "magnetic",
    "correlated oxide",
    "heavy/SOC",
    "2D/slab",
    "molecule/cluster",
    "high-pressure",
]


def load_options_db() -> Dict[str, Any]:
    try:
        return json.loads(QE_OPTIONS_DB_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


QE_OPTIONS_DB = load_options_db()


def db_values(program: str, varname: str, fallback: Iterable[str]) -> List[str]:
    values: List[str] = []
    try:
        entry = QE_OPTIONS_DB.get("programs", {}).get(program, {}).get(varname, {})
        opts = entry.get("options", {}) if isinstance(entry, dict) else {}
        if isinstance(opts, dict):
            values.extend(str(v).strip("'\"") for v in opts.keys())
    except Exception:
        pass
    values.extend(fallback)
    out: List[str] = []
    seen = set()
    for value in values:
        if value is None:
            continue
        clean = str(value).strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            out.append(clean)
    return out


INPUT_DFT_VALUES = db_values("pw.x", "input_dft", COMMON_INPUT_DFT_VALUES)
VDW_VALUES = ["none"] + db_values("pw.x", "vdw_corr", ["grimme-d2", "grimme-d3", "dft-d3", "ts", "mbd", "xdm", "rVV10"])
OCCUPATION_VALUES = db_values("pw.x", "occupations", ["smearing", "tetrahedra", "tetrahedra_lin", "tetrahedra_opt", "fixed", "from_input"])
SMEARING_VALUES = db_values("pw.x", "smearing", ["gaussian", "mp", "mv", "cold", "fd", "methfessel-paxton", "marzari-vanderbilt", "fermi-dirac"])
DIAGONALIZATION_VALUES = db_values("pw.x", "diagonalization", ["david", "cg", "ppcg", "paro", "rmm-davidson", "rmm-paro", "rmm"])
MIXING_MODE_VALUES = db_values("pw.x", "mixing_mode", ["plain", "TF", "local-TF"])
ASSUME_ISOLATED_VALUES = db_values("pw.x", "assume_isolated", ["none", "2D", "2Dxy", "esm", "martyna-tuckerman", "makov-payne"])
ION_DYNAMICS_VALUES = db_values("pw.x", "ion_dynamics", ["bfgs", "damp", "fire", "verlet", "velocity-verlet", "langevin", "beeman"])
CELL_DYNAMICS_VALUES = db_values("pw.x", "cell_dynamics", ["bfgs", "damp-pr", "damp-w", "sd", "pr", "w", "none"])
CELL_DOFREE_VALUES = db_values("pw.x", "cell_dofree", ["all", "2Dxy", "shape", "volume", "x", "y", "z", "xy", "xz", "yz", "epitaxial_ab"])


def load_backend(path: Path) -> Any:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("qe_gui_backend", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import backend: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["qe_gui_backend"] = module
    spec.loader.exec_module(module)
    return module


def first_existing_dir(paths: Iterable[Path]) -> Path:
    for path in paths:
        if path.exists() and path.is_dir():
            return path
    return HOME


def parse_int_tuple(text: str, length: int = 3) -> Tuple[int, ...]:
    parts = [p for p in re.split(r"[\s,]+", text.strip()) if p]
    if len(parts) != length:
        raise ValueError(f"Expected {length} integers")
    return tuple(int(p) for p in parts)


def parse_float_tuple(text: str, length: int = 3) -> Tuple[float, ...]:
    parts = [p for p in re.split(r"[\s,]+", text.strip()) if p]
    if len(parts) != length:
        raise ValueError(f"Expected {length} numbers")
    return tuple(float(p) for p in parts)


def qestr(value: str) -> str:
    value = str(value)
    if value.startswith("'") and value.endswith("'"):
        return value
    return f"'{value}'"


def clean_project_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return cleaned or "qe_project"


def needs_nanolabo_env(*paths: str) -> bool:
    root = str(NANOLABO_ROOT)
    return any(str(Path(p).expanduser()).startswith(root) for p in paths if p)


def nanolabo_runtime_env(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(base or os.environ)
    mpi_root = NANOLABO_ROOT / "exec.LINUX/mpi"
    mpi_lib = mpi_root / "lib"
    mpi_bin = mpi_root / "bin"
    qe_bin = NANOLABO_QE
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    ld_parts = [str(mpi_lib)]
    if existing_ld:
        ld_parts.append(existing_ld)
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    env["OPAL_PREFIX"] = str(mpi_root)
    existing_path = env.get("PATH", "")
    env["PATH"] = ":".join([str(qe_bin), str(mpi_bin), existing_path])
    return env


def infer_qe_program(input_path: Path) -> str:
    name = input_path.name.lower()
    parent = input_path.parent.name.lower()
    if name.startswith("pw."):
        return "pw.x"
    if "projwfc" in name or "projwfc" in parent:
        return "projwfc.x"
    if name.startswith("dos") or parent.endswith("dos") or parent == "03_dos":
        return "dos.x"
    if "bands" in name and not name.startswith("pw."):
        return "bands.x"
    if "dynmat" in name:
        return "dynmat.x"
    if "q2r" in name:
        return "q2r.x"
    if "matdyn" in name:
        return "matdyn.x"
    if name.startswith("ph") or "phonon" in parent:
        return "ph.x"
    if "neb" in name or "neb" in parent:
        return "neb.x"
    if "gipaw" in name or "gipaw" in parent:
        return "gipaw.x"
    if "xspectra" in name or "xspectra" in parent:
        return "xspectra.x"
    if "turbo_lanczos" in name:
        return "turbo_lanczos.x"
    if "turbo_spectrum" in name:
        return "turbo_spectrum.x"
    return "pw.x"


def qe_program_uses_mpi(program: str) -> bool:
    return program in {"pw.x", "ph.x", "neb.x", "cp.x"}


def atomic_mass(symbol: str) -> float:
    if atomic_numbers is not None and atomic_masses is not None:
        try:
            return float(atomic_masses[atomic_numbers[symbol]])
        except Exception:
            pass
    fallback = {
        "H": 1.0079,
        "C": 12.011,
        "N": 14.007,
        "O": 15.999,
        "P": 30.974,
        "S": 32.06,
        "Fe": 55.845,
        "Ni": 58.693,
        "Si": 28.085,
        "Ge": 72.630,
        "Sb": 121.760,
        "Te": 127.60,
        "Bi": 208.980,
        "Se": 78.971,
    }
    return fallback.get(symbol, 0.0)


def symbol_order(symbols: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for symbol in symbols:
        if symbol not in seen:
            seen.add(symbol)
            out.append(symbol)
    return out


def find_pseudo(symbol: str, pseudo_dir: Path) -> str:
    if not pseudo_dir.exists():
        return f"{symbol}.UPF"
    candidates: List[Path] = []
    for ext in ("*.UPF", "*.upf", "*.UPF.gz", "*.upf.gz"):
        candidates.extend(pseudo_dir.glob(ext))
    if not candidates:
        return f"{symbol}.UPF"

    symbol_re = re.compile(rf"(^|[^A-Za-z]){re.escape(symbol)}([^a-z]|$)")

    def score(path: Path) -> Tuple[int, int, str]:
        name = path.name
        lower = name.lower()
        starts = lower.startswith(symbol.lower())
        token_match = bool(symbol_re.search(name))
        pbe = "pbe" in lower
        paw = "paw" in lower
        us = "us" in lower or "rrkjus" in lower
        return (0 if starts else 1, 0 if token_match else 1, "" if pbe else "z", "" if paw else ("m" if us else "z"), name)

    matches = [p for p in candidates if p.name.lower().startswith(symbol.lower()) or symbol_re.search(p.name)]
    if not matches:
        return f"{symbol}.UPF"
    return sorted(matches, key=score)[0].name


def read_text_maybe_gz(path: Path, max_bytes: int = 180000) -> str:
    try:
        if path.suffix.lower() == ".gz":
            import gzip
            with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
                return handle.read(max_bytes)
        return path.read_text(encoding="utf-8", errors="ignore")[:max_bytes]
    except Exception:
        return ""


def geom_elements(geom: Any) -> List[str]:
    species = [s[0] for s in geom.atomic_species()]
    if species:
        return species
    elements: List[str] = []
    seen = set()
    for line in geom.atomic_positions_lines():
        parts = line.split()
        if parts and parts[0] not in seen:
            seen.add(parts[0])
            elements.append(parts[0])
    return elements


def count_atoms_by_symbol(geom: Any) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for line in geom.atomic_positions_lines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("!", "#")):
            continue
        symbol = stripped.split()[0]
        counts[symbol] = counts.get(symbol, 0) + 1
    return counts


def atomic_z(symbol: str) -> int:
    if atomic_numbers is not None:
        try:
            return int(atomic_numbers[symbol])
        except Exception:
            pass
    z_fallback = {
        "H": 1, "C": 6, "N": 7, "O": 8, "S": 16, "Fe": 26, "Co": 27,
        "Ni": 28, "Cu": 29, "Se": 34, "Ge": 32, "Sb": 51, "Te": 52, "Bi": 83,
    }
    return z_fallback.get(symbol, 0)


def parse_qe_float(value: Any) -> Optional[float]:
    try:
        text = str(value).strip().strip("'\"").replace("D", "e").replace("d", "e")
        return float(text)
    except Exception:
        return None


def lattice_lengths_angstrom(geom: Any) -> Optional[Tuple[float, float, float]]:
    card = geom.get_card("CELL_PARAMETERS")
    if card and len(card.lines) >= 3:
        vectors: List[List[float]] = []
        for line in card.lines[:3]:
            parts = line.split()
            if len(parts) < 3:
                return None
            try:
                vectors.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                return None
        factor = 1.0
        header = card.header.lower()
        if "bohr" in header or "a.u." in header or "alat" in header:
            factor = 0.529177210903
        return tuple(factor * math.sqrt(sum(x * x for x in vec)) for vec in vectors)  # type: ignore[return-value]

    sysnl = geom.namelists.get("SYSTEM", {})
    a = parse_qe_float(sysnl.get("a"))
    b = parse_qe_float(sysnl.get("b")) or a
    c = parse_qe_float(sysnl.get("c")) or a
    if a and b and c:
        return (a, b, c)
    return None


def selected_pseudo_metadata(geom: Any, pseudo_dir: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    metadata: List[Dict[str, Any]] = []
    missing: List[str] = []
    for symbol, _mass, pseudo_name in geom.atomic_species():
        pseudo_path = pseudo_dir / pseudo_name
        if not pseudo_path.exists():
            alt = pseudo_dir / find_pseudo(symbol, pseudo_dir)
            pseudo_path = alt if alt.exists() else pseudo_path
        if not pseudo_path.exists():
            missing.append(symbol)
            continue
        text = read_text_maybe_gz(pseudo_path)
        lower = text.lower()
        pp_type = ""
        m = re.search(r'pseudo_type\s*=\s*"([A-Za-z0-9_ -]+)"', text, flags=re.IGNORECASE)
        if m:
            pp_type = m.group(1).strip()
        elif "ultrasoft" in lower or "rrkjus" in pseudo_path.name.lower():
            pp_type = "USPP"
        elif "paw" in lower or "paw" in pseudo_path.name.lower():
            pp_type = "PAW"
        elif "norm-conserving" in lower or "oncv" in pseudo_path.name.lower():
            pp_type = "NC"
        has_soc: Optional[bool] = None
        if re.search(r'has_so\s*=\s*"?T"?', text, flags=re.IGNORECASE) or "spin-orbit" in lower:
            has_soc = True
        m = re.search(r'relativistic\s*=\s*"([A-Za-z -]+)"', text, flags=re.IGNORECASE)
        if m:
            rel = m.group(1).lower()
            if rel in ("full", "dirac"):
                has_soc = True
            elif "scalar" in rel:
                has_soc = False

        def cutoff(patterns: List[str]) -> Optional[float]:
            for pattern in patterns:
                m2 = re.search(pattern, text, flags=re.IGNORECASE)
                if m2:
                    val = parse_qe_float(m2.group(1))
                    if val is not None:
                        unit = m2.group(2).lower() if len(m2.groups()) >= 2 and m2.group(2) else "ry"
                        return val * 2.0 if unit == "ha" else val
            return None

        ecutwfc = cutoff([
            r"Suggested\s+(?:minimum\s+)?cutoff\s+for\s+(?:wavefunctions|wfc)\s*[:=]\s*([0-9.EeDd+-]+)\s*(Ry|Ha)?",
            r"\bwfc_cutoff\s*=\s*\"?([0-9.EeDd+-]+)\"?\s*(Ry|Ha)?",
        ])
        ecutrho = cutoff([
            r"Suggested\s+(?:minimum\s+)?cutoff\s+for\s+(?:charge\s+density|rho)\s*[:=]\s*([0-9.EeDd+-]+)\s*(Ry|Ha)?",
            r"\brho_cutoff\s*=\s*\"?([0-9.EeDd+-]+)\"?\s*(Ry|Ha)?",
        ])
        z_valence = None
        m = re.search(r"\bz_valence\s*=\s*[\"']?([0-9.EeDd+-]+)", text, flags=re.IGNORECASE)
        if m:
            z_valence = parse_qe_float(m.group(1))
        if z_valence is None:
            m = re.search(r"Z\s*valence\s*=\s*([0-9.EeDd+-]+)", text, flags=re.IGNORECASE)
            if m:
                z_valence = parse_qe_float(m.group(1))

        metadata.append(
            {
                "symbol": symbol,
                "path": pseudo_path,
                "filename": pseudo_path.name,
                "pp_type": pp_type,
                "has_soc": has_soc,
                "ecutwfc": ecutwfc,
                "ecutrho": ecutrho,
                "z_valence": z_valence,
            }
        )
    return metadata, missing


def recommended_cutoffs(metadata: List[Dict[str, Any]], current_wfc: float, current_rho: float) -> Tuple[float, float, float]:
    def dual_for(meta: Dict[str, Any]) -> float:
        text = f"{meta.get('pp_type', '')} {meta.get('filename', '')}".lower()
        if "nc" in text or "norm" in text or "oncv" in text:
            return 4.0
        if "us" in text or "ultrasoft" in text or "rrkjus" in text:
            return 10.0
        if "paw" in text:
            return 8.0
        return 8.0

    dual = max([dual_for(m) for m in metadata] or [8.0])
    wfc_vals = [float(m["ecutwfc"]) for m in metadata if m.get("ecutwfc")]
    rho_vals = [float(m["ecutrho"]) for m in metadata if m.get("ecutrho")]
    wfc = max([current_wfc] + wfc_vals)
    rho = max([current_rho, dual * wfc] + rho_vals)
    return wfc, rho, rho / wfc if wfc else dual


def estimate_nbnd(geom: Any, metadata: List[Dict[str, Any]], noncolin: bool, need_empty: bool) -> Optional[int]:
    zmap = {m["symbol"]: m.get("z_valence") for m in metadata if m.get("z_valence") is not None}
    counts = count_atoms_by_symbol(geom)
    if not counts or any(sym not in zmap for sym in counts):
        return None
    nelec = sum(float(zmap[sym]) * n for sym, n in counts.items())
    occupied = math.ceil(nelec if noncolin else nelec / 2.0)
    extra = max(6, math.ceil(0.25 * occupied)) if need_empty else 0
    return int(occupied + extra)


def build_qe_geometry_from_ase(backend: Any, structure_path: Path, pseudo_dir: Path) -> Any:
    if ase_read is None:
        raise RuntimeError("ASE is not importable, so only QE input files can be read.")
    atoms = ase_read(str(structure_path))
    cell = atoms.cell.array
    if abs(float(atoms.cell.volume)) < 1e-10:
        raise ValueError("The structure has no periodic cell. Add CELL_PARAMETERS before using QE.")

    symbols = atoms.get_chemical_symbols()
    species = symbol_order(symbols)
    species_lines = [
        f"{symbol} {atomic_mass(symbol):.6f} {find_pseudo(symbol, pseudo_dir)}"
        for symbol in species
    ]
    pos_lines = []
    for symbol, scaled in zip(symbols, atoms.get_scaled_positions(wrap=False)):
        pos_lines.append(f"{symbol} {scaled[0]:.12f} {scaled[1]:.12f} {scaled[2]:.12f}")

    cell_lines = [
        f"{cell[0][0]:.12f} {cell[0][1]:.12f} {cell[0][2]:.12f}",
        f"{cell[1][0]:.12f} {cell[1][1]:.12f} {cell[1][2]:.12f}",
        f"{cell[2][0]:.12f} {cell[2][1]:.12f} {cell[2][2]:.12f}",
    ]

    geom = backend.QEGeometry()
    geom.namelists = {
        "CONTROL": {},
        "SYSTEM": {"ibrav": "0"},
        "ELECTRONS": {},
    }
    geom.cards = [
        backend.CardBlock("ATOMIC_SPECIES", species_lines),
        backend.CardBlock("ATOMIC_POSITIONS {crystal}", pos_lines),
        backend.CardBlock("CELL_PARAMETERS {angstrom}", cell_lines),
    ]
    return geom


def write_geometry_file(backend: Any, geom: Any, path: Path) -> None:
    namelists = [
        ("CONTROL", geom.namelists.get("CONTROL", {})),
        ("SYSTEM", geom.namelists.get("SYSTEM", {})),
        ("ELECTRONS", geom.namelists.get("ELECTRONS", {})),
    ]
    backend.write_qe_input(path, namelists, geom.cards)


def summarize_geometry(geom: Any) -> str:
    species = [s[0] for s in geom.atomic_species()]
    lines = [
        f"Atoms: {geom.nat()}",
        f"Types: {geom.ntyp()}",
        f"Species: {', '.join(species) if species else 'not detected'}",
        "",
        "ATOMIC_SPECIES",
    ]
    for line in geom.get_card("ATOMIC_SPECIES").lines if geom.get_card("ATOMIC_SPECIES") else []:
        lines.append(f"  {line}")
    lines.append("")
    lines.append("ATOMIC_POSITIONS")
    pos = geom.atomic_positions_lines()
    for line in pos[:30]:
        lines.append(f"  {line}")
    if len(pos) > 30:
        lines.append(f"  ... {len(pos) - 30} more atoms")
    cell = geom.get_card("CELL_PARAMETERS")
    if cell:
        lines.append("")
        lines.append(cell.header)
        for line in cell.lines:
            lines.append(f"  {line}")
    return "\n".join(lines)


def extract_qe_summary(text: str) -> str:
    lines: List[str] = []

    energies = re.findall(r"!\s+total energy\s+=\s*([-+0-9.]+)\s+Ry", text)
    if energies:
        lines.append(f"Final total energy: {energies[-1]} Ry")
        lines.append(f"SCF energy points: {len(energies)}")

    fermi = re.findall(r"the\s+Fermi\s+energy\s+is\s+([-+0-9.]+)\s*ev", text, re.IGNORECASE)
    if fermi:
        lines.append(f"Fermi energy: {fermi[-1]} eV")

    accuracy = re.findall(r"estimated\s+scf\s+accuracy\s+<\s*([-+0-9.Ee]+)\s+Ry", text, re.IGNORECASE)
    if accuracy:
        lines.append(f"Last SCF accuracy: {accuracy[-1]} Ry")

    conv = re.findall(r"convergence\s+has\s+been\s+achieved\s+in\s+(\d+)\s+iterations", text, re.IGNORECASE)
    if conv:
        lines.append(f"Last convergence: {conv[-1]} iterations")

    force = re.findall(r"Total\s+force\s+=\s*([-+0-9.Ee]+)", text, re.IGNORECASE)
    if force:
        lines.append(f"Last total force: {force[-1]} Ry/Bohr")

    pressure = re.findall(r"\bP=\s*([-+0-9.Ee]+)", text)
    if pressure:
        lines.append(f"Last pressure: {pressure[-1]} kbar")

    if "JOB DONE." in text:
        lines.append("Status: JOB DONE")
    elif re.search(r"\bconvergence\s+NOT\s+achieved\b", text, re.IGNORECASE):
        lines.append("Status: convergence not achieved")

    return "\n".join(lines) if lines else "No standard QE summary values were detected."


class ScrollFrame(ttk.Frame):
    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

    def _on_inner_configure(self, _event: tk.Event) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self.window, width=event.width)


class QENanoLaboGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Quantum ESPRESSO GUI")
        self.geometry("1240x780")
        self.minsize(1050, 680)

        self.backend: Any = None
        self.geom: Any = None
        self.current_process: Optional[subprocess.Popen[str]] = None
        self.process_thread: Optional[threading.Thread] = None
        self.output_queue: "queue.Queue[str]" = queue.Queue()

        self.backend_path = tk.StringVar(value=str(DEFAULT_BACKEND))
        self.project_name = tk.StringVar(value="qe_project")
        self.project_dir = tk.StringVar(value=str(DEFAULT_PROJECT_ROOT / "qe_project"))
        self.structure_path = tk.StringVar(value="")
        self.pseudo_dir = tk.StringVar(value=str(first_existing_dir(DEFAULT_PSEUDO_DIRS)))
        self.pw_path = tk.StringVar(value=str(DEFAULT_PW))
        self.mpirun_path = tk.StringVar(value=str(DEFAULT_MPIRUN))
        self.mpiprocs = tk.IntVar(value=4)

        self.prefix = tk.StringVar(value="espresso")
        self.outdir = tk.StringVar(value="./tmp/")
        self.system_kind = tk.StringVar(value="bulk")
        self.relax_kind = tk.StringVar(value="vc-relax")
        self.input_dft = tk.StringVar(value="PBE")
        self.vdw_corr = tk.StringVar(value="none")
        self.magnetism = tk.StringVar(value="nonmag")
        self.soc = tk.BooleanVar(value=False)
        self.metal = tk.BooleanVar(value=True)
        self.material_profile = tk.StringVar(value="auto")
        self.occupations = tk.StringVar(value="smearing")
        self.smearing = tk.StringVar(value="mv")
        self.diagonalization = tk.StringVar(value="rmm-davidson")
        self.mixing_mode = tk.StringVar(value="plain")
        self.ion_dynamics = tk.StringVar(value="bfgs")
        self.cell_dynamics = tk.StringVar(value="bfgs")
        self.cell_dofree = tk.StringVar(value="all")
        self.assume_isolated = tk.StringVar(value="none")
        self.nbnd = tk.StringVar(value="")
        self.electron_maxstep = tk.IntVar(value=100)
        self.nstep = tk.IntVar(value=100)
        self.forc_conv_thr = tk.StringVar(value="1e-3")
        self.press_conv_thr = tk.DoubleVar(value=0.5)
        self.nosym = tk.BooleanVar(value=False)
        self.noinv = tk.BooleanVar(value=False)
        self.use_dftu = tk.BooleanVar(value=False)
        self.lda_plus_u_kind = tk.IntVar(value=1)
        self.hubbard_u_text = tk.StringVar(value="")
        self.starting_mag_text = tk.StringVar(value="")
        self.ecutwfc = tk.DoubleVar(value=60.0)
        self.ecutrho = tk.DoubleVar(value=480.0)
        self.conv_thr = tk.StringVar(value="1e-8")
        self.mixing_beta = tk.DoubleVar(value=0.4)
        self.degauss = tk.DoubleVar(value=0.01)
        self.press_kbar = tk.DoubleVar(value=0.0)
        self.k_relax = tk.StringVar(value="6 6 6")
        self.k_scf = tk.StringVar(value="8 8 8")
        self.k_dos = tk.StringVar(value="12 12 12")
        self.k_shift = tk.StringVar(value="0 0 0")
        self.dos_window = tk.StringVar(value="-10 10 0.01")
        self.band_points = tk.IntVar(value=20)
        self.use_seekpath = tk.BooleanVar(value=True)
        self.manual_kpath = tk.StringVar(
            value="G 0.0 0.0 0.0\nX 0.5 0.0 0.0\nM 0.5 0.5 0.0\nG 0.0 0.0 0.0"
        )

        self.do_relax = tk.BooleanVar(value=True)
        self.do_scf = tk.BooleanVar(value=True)
        self.do_dos = tk.BooleanVar(value=True)
        self.do_bands = tk.BooleanVar(value=True)
        self.do_phonon_gamma = tk.BooleanVar(value=False)
        self.do_phonon_disp = tk.BooleanVar(value=False)
        self.do_md = tk.BooleanVar(value=False)

        self.preview_target = tk.StringVar(value="SCF")
        self.run_input_path = tk.StringVar(value="")
        self.status = tk.StringVar(value="Ready.")

        self._configure_style()
        self._build_ui()
        self._load_backend(show_errors=False)
        self._project_name_changed()
        self.after(100, self._drain_output_queue)

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TButton", padding=(8, 5))
        style.configure("Toolbutton", padding=(8, 4))
        style.configure("TLabel", padding=(0, 2))
        style.configure("TLabelframe", padding=8)
        style.configure("TLabelframe.Label", font=("TkDefaultFont", 10, "bold"))

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=8)
        root.grid(row=0, column=0, sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        paned = ttk.Panedwindow(root, orient=tk.HORIZONTAL)
        paned.grid(row=0, column=0, sticky="nsew")

        left = ttk.Frame(paned, width=460)
        right = ttk.Frame(paned)
        paned.add(left, weight=0)
        paned.add(right, weight=1)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        self.notebook = ttk.Notebook(left)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        self.project_tab = ScrollFrame(self.notebook)
        self.input_tab = ScrollFrame(self.notebook)
        self.material_tab = ScrollFrame(self.notebook)
        self.workflow_tab = ScrollFrame(self.notebook)
        self.run_tab = ScrollFrame(self.notebook)
        self.notebook.add(self.project_tab, text="Project")
        self.notebook.add(self.input_tab, text="Input")
        self.notebook.add(self.material_tab, text="Material")
        self.notebook.add(self.workflow_tab, text="Workflow")
        self.notebook.add(self.run_tab, text="Run")

        self._build_project_tab(self.project_tab.inner)
        self._build_input_tab(self.input_tab.inner)
        self._build_material_tab(self.material_tab.inner)
        self._build_workflow_tab(self.workflow_tab.inner)
        self._build_run_tab(self.run_tab.inner)

        right_tabs = ttk.Notebook(right)
        right_tabs.grid(row=0, column=0, sticky="nsew")
        preview_frame = ttk.Frame(right_tabs, padding=8)
        log_frame = ttk.Frame(right_tabs, padding=8)
        analysis_frame = ttk.Frame(right_tabs, padding=8)
        right_tabs.add(preview_frame, text="Preview")
        right_tabs.add(log_frame, text="Log")
        right_tabs.add(analysis_frame, text="Analysis")
        self._build_preview_panel(preview_frame)
        self._build_log_panel(log_frame)
        self._build_analysis_panel(analysis_frame)

        status_bar = ttk.Frame(root)
        status_bar.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        status_bar.columnconfigure(0, weight=1)
        ttk.Label(status_bar, textvariable=self.status, anchor="w").grid(row=0, column=0, sticky="ew")

    def _build_project_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(1, weight=1)
        row = 0

        general = ttk.LabelFrame(parent, text="Project")
        general.grid(row=row, column=0, columnspan=3, sticky="ew", padx=4, pady=4)
        general.columnconfigure(1, weight=1)
        r = 0
        self._entry(general, r, "Name", self.project_name)
        self.project_name.trace_add("write", lambda *_: self._project_name_changed())
        r += 1
        self._entry(general, r, "Directory", self.project_dir, browse=self._pick_project_dir)
        r += 1
        self._entry(general, r, "Backend", self.backend_path, browse=self._pick_backend)
        r += 1
        ttk.Button(general, text="Reload backend", command=lambda: self._load_backend(show_errors=True)).grid(
            row=r, column=1, sticky="w", pady=(4, 0)
        )

        row += 1
        paths = ttk.LabelFrame(parent, text="Structure and executables")
        paths.grid(row=row, column=0, columnspan=3, sticky="ew", padx=4, pady=4)
        paths.columnconfigure(1, weight=1)
        r = 0
        self._entry(paths, r, "Structure", self.structure_path, browse=self._pick_structure)
        r += 1
        self._entry(paths, r, "pseudo_dir", self.pseudo_dir, browse=self._pick_pseudo_dir)
        r += 1
        self._entry(paths, r, "pw.x", self.pw_path, browse=self._pick_pw)
        r += 1
        self._entry(paths, r, "mpirun", self.mpirun_path, browse=self._pick_mpirun)
        r += 1
        ttk.Label(paths, text="MPI ranks").grid(row=r, column=0, sticky="w", padx=4, pady=3)
        ttk.Spinbox(paths, from_=1, to=256, textvariable=self.mpiprocs, width=8).grid(
            row=r, column=1, sticky="w", padx=4, pady=3
        )
        r += 1
        ttk.Button(paths, text="Load structure", command=self.load_structure).grid(row=r, column=1, sticky="w", padx=4, pady=(4, 0))
        r += 1
        launcher_row = ttk.Frame(paths)
        launcher_row.grid(row=r, column=1, columnspan=2, sticky="w", padx=4, pady=(4, 0))
        ttk.Button(launcher_row, text="Use NanoLabo paths", command=self.use_nanolabo_paths).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(launcher_row, text="Open NanoLabo", command=self.open_nanolabo).grid(row=0, column=1)

        row += 1
        buttons = ttk.Frame(parent)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", padx=4, pady=10)
        ttk.Button(buttons, text="Save config", command=self.save_config).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(buttons, text="Load config", command=self.load_config).grid(row=0, column=1, padx=(0, 6))
        ttk.Button(buttons, text="Refresh preview", command=self.refresh_preview).grid(row=0, column=2)

    def _build_input_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)

        basic = ttk.LabelFrame(parent, text="QE identifiers")
        basic.grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        basic.columnconfigure(1, weight=1)
        self._entry(basic, 0, "prefix", self.prefix)
        self._entry(basic, 1, "outdir", self.outdir)
        self._combo(basic, 2, "system", self.system_kind, ["bulk", "slab"])
        self._combo(basic, 3, "relax", self.relax_kind, ["vc-relax", "relax"])
        self._combo(basic, 4, "assume_isolated", self.assume_isolated, ASSUME_ISOLATED_VALUES, editable=True)

        physics = ttk.LabelFrame(parent, text="Physics")
        physics.grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        physics.columnconfigure(1, weight=1)
        self._combo(physics, 0, "input_dft", self.input_dft, INPUT_DFT_VALUES, editable=True)
        self._combo(physics, 1, "vdw_corr", self.vdw_corr, VDW_VALUES, editable=True)
        self._combo(physics, 2, "magnetism", self.magnetism, ["nonmag", "collinear", "noncolin"])
        ttk.Checkbutton(physics, text="SOC", variable=self.soc).grid(row=3, column=1, sticky="w", padx=4, pady=3)
        ttk.Checkbutton(physics, text="metal / smearing", variable=self.metal).grid(row=4, column=1, sticky="w", padx=4, pady=3)
        self._combo(physics, 5, "occupations", self.occupations, OCCUPATION_VALUES, editable=True)
        self._combo(physics, 6, "smearing", self.smearing, SMEARING_VALUES, editable=True)

        numerical = ttk.LabelFrame(parent, text="Numerical settings")
        numerical.grid(row=2, column=0, sticky="ew", padx=4, pady=4)
        numerical.columnconfigure(1, weight=1)
        self._entry(numerical, 0, "ecutwfc Ry", self.ecutwfc)
        self._entry(numerical, 1, "ecutrho Ry", self.ecutrho)
        self._entry(numerical, 2, "conv_thr", self.conv_thr)
        self._entry(numerical, 3, "mixing_beta", self.mixing_beta)
        self._entry(numerical, 4, "degauss Ry", self.degauss)
        self._entry(numerical, 5, "pressure kbar", self.press_kbar)
        self._entry(numerical, 6, "nbnd", self.nbnd)
        ttk.Label(numerical, text="electron_maxstep").grid(row=7, column=0, sticky="w", padx=4, pady=3)
        ttk.Spinbox(numerical, from_=1, to=1000, textvariable=self.electron_maxstep, width=8).grid(
            row=7, column=1, sticky="w", padx=4, pady=3
        )
        self._combo(numerical, 8, "diagonalization", self.diagonalization, DIAGONALIZATION_VALUES, editable=True)
        self._combo(numerical, 9, "mixing_mode", self.mixing_mode, MIXING_MODE_VALUES, editable=True)
        ttk.Checkbutton(numerical, text="nosym", variable=self.nosym).grid(row=10, column=1, sticky="w", padx=4, pady=3)
        ttk.Checkbutton(numerical, text="noinv", variable=self.noinv).grid(row=11, column=1, sticky="w", padx=4, pady=3)

        kpoints = ttk.LabelFrame(parent, text="K points")
        kpoints.grid(row=3, column=0, sticky="ew", padx=4, pady=4)
        kpoints.columnconfigure(1, weight=1)
        self._entry(kpoints, 0, "relax mesh", self.k_relax)
        self._entry(kpoints, 1, "SCF mesh", self.k_scf)
        self._entry(kpoints, 2, "DOS mesh", self.k_dos)
        self._entry(kpoints, 3, "shift", self.k_shift)
        self._entry(kpoints, 4, "DOS Emin Emax dE", self.dos_window)

        relax = ttk.LabelFrame(parent, text="Relaxation and cell")
        relax.grid(row=4, column=0, sticky="ew", padx=4, pady=4)
        relax.columnconfigure(1, weight=1)
        self._combo(relax, 0, "ion_dynamics", self.ion_dynamics, ION_DYNAMICS_VALUES, editable=True)
        self._combo(relax, 1, "cell_dynamics", self.cell_dynamics, CELL_DYNAMICS_VALUES, editable=True)
        self._combo(relax, 2, "cell_dofree", self.cell_dofree, CELL_DOFREE_VALUES, editable=True)
        self._entry(relax, 3, "forc_conv_thr", self.forc_conv_thr)
        self._entry(relax, 4, "press_conv_thr", self.press_conv_thr)
        ttk.Label(relax, text="nstep").grid(row=5, column=0, sticky="w", padx=4, pady=3)
        ttk.Spinbox(relax, from_=1, to=5000, textvariable=self.nstep, width=8).grid(row=5, column=1, sticky="w", padx=4, pady=3)

        hubbard = ttk.LabelFrame(parent, text="DFT+U and starting magnetization")
        hubbard.grid(row=5, column=0, sticky="ew", padx=4, pady=4)
        hubbard.columnconfigure(1, weight=1)
        ttk.Checkbutton(hubbard, text="lda_plus_u", variable=self.use_dftu).grid(row=0, column=1, sticky="w", padx=4, pady=3)
        ttk.Label(hubbard, text="lda_plus_u_kind").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        ttk.Spinbox(hubbard, from_=0, to=2, textvariable=self.lda_plus_u_kind, width=8).grid(row=1, column=1, sticky="w", padx=4, pady=3)
        self._entry(hubbard, 2, "Hubbard U", self.hubbard_u_text)
        self._entry(hubbard, 3, "start mag", self.starting_mag_text)

    def _build_material_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        selector = ttk.LabelFrame(parent, text="Material properties")
        selector.grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        selector.columnconfigure(1, weight=1)
        self._combo(selector, 0, "profile", self.material_profile, PROFILE_VALUES)
        buttons = ttk.Frame(selector)
        buttons.grid(row=1, column=1, sticky="w", padx=4, pady=(6, 2))
        ttk.Button(buttons, text="Analyze", command=self.analyze_material).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(buttons, text="Apply suggestions", command=self.apply_material_suggestions).grid(row=0, column=1)

        self.material_text = ScrolledText(parent, height=28, wrap="word", font=("TkFixedFont", 10))
        self.material_text.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
        parent.rowconfigure(1, weight=1)

    def _build_workflow_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        steps = ttk.LabelFrame(parent, text="Generate")
        steps.grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        for idx, (label, var) in enumerate(
            [
                ("Relax / vc-relax", self.do_relax),
                ("SCF", self.do_scf),
                ("DOS / PDOS", self.do_dos),
                ("Bands", self.do_bands),
                ("Phonon Gamma", self.do_phonon_gamma),
                ("Phonon dispersion", self.do_phonon_disp),
                ("MD template", self.do_md),
            ]
        ):
            ttk.Checkbutton(steps, text=label, variable=var).grid(row=idx, column=0, sticky="w", padx=4, pady=3)

        bands = ttk.LabelFrame(parent, text="Band path")
        bands.grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        bands.columnconfigure(0, weight=1)
        ttk.Checkbutton(bands, text="Use seekpath when available", variable=self.use_seekpath).grid(
            row=0, column=0, sticky="w", padx=4, pady=3
        )
        ttk.Label(bands, text="Points per segment").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        ttk.Spinbox(bands, from_=5, to=200, textvariable=self.band_points, width=8).grid(
            row=1, column=0, sticky="e", padx=4, pady=3
        )
        ttk.Label(bands, text="Manual path labels and coordinates").grid(row=2, column=0, sticky="w", padx=4, pady=3)
        self.kpath_text = tk.Text(bands, height=8, width=44, wrap="none")
        self.kpath_text.insert("1.0", self.manual_kpath.get())
        self.kpath_text.grid(row=3, column=0, sticky="ew", padx=4, pady=3)

        actions = ttk.Frame(parent)
        actions.grid(row=2, column=0, sticky="ew", padx=4, pady=10)
        ttk.Button(actions, text="Preview input", command=self.refresh_preview).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(actions, text="Generate workflow", command=self.generate_workflow).grid(row=0, column=1)

    def _build_run_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(1, weight=1)
        self._entry(parent, 0, "Input file", self.run_input_path, browse=self._pick_run_input)
        ttk.Button(parent, text="Use generated SCF", command=self._use_generated_scf).grid(row=1, column=1, sticky="w", padx=4, pady=4)
        ttk.Button(parent, text="Run selected input", command=self.run_selected_input).grid(row=2, column=1, sticky="w", padx=4, pady=(8, 4))
        ttk.Button(parent, text="Stop running job", command=self.stop_running_job).grid(row=3, column=1, sticky="w", padx=4, pady=4)
        ttk.Button(parent, text="Analyze output file", command=self.analyze_output_file).grid(row=4, column=1, sticky="w", padx=4, pady=(12, 4))

    def _build_preview_panel(self, parent: ttk.Frame) -> None:
        parent.rowconfigure(1, weight=1)
        parent.columnconfigure(0, weight=1)
        top = ttk.Frame(parent)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(top, text="Preview").grid(row=0, column=0, padx=(0, 6))
        ttk.Combobox(
            top,
            textvariable=self.preview_target,
            values=["Structure", "Relax", "SCF", "DOS NSCF", "Bands", "Generated file"],
            state="readonly",
            width=18,
        ).grid(row=0, column=1, padx=(0, 6))
        ttk.Button(top, text="Refresh", command=self.refresh_preview).grid(row=0, column=2, padx=(0, 6))
        ttk.Button(top, text="Open generated file", command=self.open_generated_preview_file).grid(row=0, column=3)
        self.preview_text = ScrolledText(parent, wrap="none", font=("TkFixedFont", 10), undo=True)
        self.preview_text.grid(row=1, column=0, sticky="nsew")

    def _build_log_panel(self, parent: ttk.Frame) -> None:
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)
        self.log_text = ScrolledText(parent, wrap="word", font=("TkFixedFont", 10))
        self.log_text.grid(row=0, column=0, sticky="nsew")

    def _build_analysis_panel(self, parent: ttk.Frame) -> None:
        parent.rowconfigure(1, weight=1)
        parent.columnconfigure(0, weight=1)
        controls = ttk.Frame(parent)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(controls, text="Analyze selected output", command=self.analyze_output_file).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(controls, text="Analyze log pane", command=self.analyze_log_pane).grid(row=0, column=1)
        self.analysis_text = ScrolledText(parent, wrap="word", font=("TkFixedFont", 10))
        self.analysis_text.grid(row=1, column=0, sticky="nsew")

    def _entry(self, parent: ttk.Frame, row: int, label: str, var: tk.Variable, browse: Optional[Any] = None) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(parent, textvariable=var, width=34).grid(row=row, column=1, sticky="ew", padx=4, pady=3)
        if browse:
            ttk.Button(parent, text="Browse", command=browse).grid(row=row, column=2, sticky="ew", padx=4, pady=3)

    def _combo(self, parent: ttk.Frame, row: int, label: str, var: tk.StringVar, values: List[str], *, editable: bool = False) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(parent, textvariable=var, values=values, state=("normal" if editable else "readonly"), width=22).grid(
            row=row, column=1, sticky="w", padx=4, pady=3
        )

    def _pick_backend(self) -> None:
        path = filedialog.askopenfilename(
            title="Select QE workflow backend",
            initialdir=str(Path(self.backend_path.get()).expanduser().parent),
            filetypes=[("Python files", "*.py"), ("All files", "*")],
        )
        if path:
            self.backend_path.set(path)

    def _pick_project_dir(self) -> None:
        path = filedialog.askdirectory(title="Select project directory", initialdir=str(Path(self.project_dir.get()).expanduser().parent))
        if path:
            self.project_dir.set(path)

    def _pick_structure(self) -> None:
        path = filedialog.askopenfilename(
            title="Select structure file",
            initialdir=str(HOME),
            filetypes=[
                ("Structure files", "*.in *.cif *.vasp *.poscar *.POSCAR *.xsf *.xyz"),
                ("All files", "*"),
            ],
        )
        if path:
            self.structure_path.set(path)

    def _pick_pseudo_dir(self) -> None:
        path = filedialog.askdirectory(title="Select pseudopotential directory", initialdir=str(self.pseudo_dir.get() or HOME))
        if path:
            self.pseudo_dir.set(path)

    def _pick_pw(self) -> None:
        path = filedialog.askopenfilename(title="Select pw.x", initialdir="/opt")
        if path:
            self.pw_path.set(path)

    def _pick_mpirun(self) -> None:
        path = filedialog.askopenfilename(title="Select mpirun/mpiexec", initialdir="/opt")
        if path:
            self.mpirun_path.set(path)

    def _pick_run_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select QE input",
            initialdir=str(Path(self.project_dir.get()).expanduser()),
            filetypes=[("QE inputs", "*.in"), ("All files", "*")],
        )
        if path:
            self.run_input_path.set(path)

    def _project_name_changed(self) -> None:
        current = Path(self.project_dir.get()).expanduser()
        project_root = DEFAULT_PROJECT_ROOT
        cleaned = clean_project_name(self.project_name.get())
        if not str(current) or current.parent == project_root or current == project_root / current.name:
            self.project_dir.set(str(project_root / cleaned))

    def _load_backend(self, show_errors: bool) -> bool:
        try:
            self.backend = load_backend(Path(self.backend_path.get()))
            self.status.set(f"Backend loaded: {self.backend_path.get()}")
            return True
        except Exception as exc:
            self.status.set(f"Backend load failed: {exc}")
            if show_errors:
                messagebox.showerror("Backend error", str(exc))
            return False

    def use_nanolabo_paths(self) -> None:
        if not NANOLABO_ROOT.exists():
            messagebox.showerror("NanoLabo not found", f"Missing: {NANOLABO_ROOT}")
            return
        if NANOLABO_PSEUDO.exists():
            self.pseudo_dir.set(str(NANOLABO_PSEUDO))
        if (NANOLABO_QE / "pw.x").exists():
            self.pw_path.set(str(NANOLABO_QE / "pw.x"))
        if NANOLABO_MPI.exists():
            self.mpirun_path.set(str(NANOLABO_MPI))
        self.status.set("NanoLabo QE paths selected.")

    def open_nanolabo(self) -> None:
        if not NANOLABO_LAUNCHER.exists():
            messagebox.showerror("NanoLabo launcher missing", f"Missing: {NANOLABO_LAUNCHER}")
            return
        try:
            subprocess.Popen([str(NANOLABO_LAUNCHER)], cwd=str(NANOLABO_ROOT))
            self.status.set("NanoLabo launcher started.")
        except Exception as exc:
            messagebox.showerror("NanoLabo launch error", str(exc))

    def load_structure(self) -> None:
        if not self.backend and not self._load_backend(show_errors=True):
            return
        path = Path(self.structure_path.get()).expanduser()
        if not path.exists():
            messagebox.showerror("Structure missing", "Choose a structure file first.")
            return
        try:
            if path.suffix.lower() == ".in":
                geom = self.backend.parse_qe_input(path)
                self._fill_from_geom_defaults(geom)
            else:
                geom = build_qe_geometry_from_ase(self.backend, path, Path(self.pseudo_dir.get()).expanduser())
            self.geom = geom
            self.status.set(f"Loaded structure: nat={geom.nat()} ntyp={geom.ntyp()}")
            self.preview_target.set("Structure")
            self.refresh_preview()
        except Exception as exc:
            messagebox.showerror("Structure error", str(exc))

    def _fill_from_geom_defaults(self, geom: Any) -> None:
        try:
            cfg = self.backend.build_default_config_from_geom(geom)
            self.pseudo_dir.set(cfg.pseudo_dir)
            self.system_kind.set(cfg.system_kind)
        except Exception:
            pass

    def _parse_symbol_float_map(self, text: str) -> Dict[str, float]:
        values: Dict[str, float] = {}
        for raw in re.split(r"[,;\n]+", text.strip()):
            item = raw.strip()
            if not item:
                continue
            if "=" in item:
                symbol, value = item.split("=", 1)
            else:
                parts = item.split()
                if len(parts) < 2:
                    continue
                symbol, value = parts[0], parts[1]
            try:
                values[symbol.strip()] = float(value)
            except ValueError:
                continue
        return values

    def _format_symbol_float_map(self, values: Dict[str, float]) -> str:
        return ", ".join(f"{symbol}={value:g}" for symbol, value in values.items())

    def _build_config(self) -> Any:
        if not self.backend:
            raise RuntimeError("Backend is not loaded.")
        cfg = self.backend.WorkflowConfig()
        cfg.prefix = self.prefix.get().strip() or "espresso"
        cfg.outdir = self.outdir.get().strip() or "./tmp/"
        cfg.pseudo_dir = self.pseudo_dir.get().strip() or "./"
        cfg.system_kind = self.system_kind.get()

        cfg.do_relax = bool(self.do_relax.get())
        cfg.do_scf = bool(self.do_scf.get())
        cfg.do_dos = bool(self.do_dos.get())
        cfg.do_bands = bool(self.do_bands.get())
        cfg.do_phonon_gamma = bool(self.do_phonon_gamma.get())
        cfg.do_phonon_disp = bool(self.do_phonon_disp.get())
        cfg.do_md = bool(self.do_md.get())

        cfg.relax_kind = self.relax_kind.get()
        cfg.ion_dynamics = self.ion_dynamics.get()
        cfg.cell_dynamics = self.cell_dynamics.get()
        cfg.cell_dofree = self.cell_dofree.get()
        cfg.input_dft = self.input_dft.get()
        cfg.vdw_corr = self.vdw_corr.get()
        cfg.magnetism = self.magnetism.get()
        cfg.soc = bool(self.soc.get()) and cfg.magnetism == "noncolin"
        cfg.ecutwfc = float(self.ecutwfc.get())
        cfg.ecutrho = float(self.ecutrho.get())
        cfg.conv_thr = float(self.conv_thr.get())
        cfg.electron_maxstep = int(self.electron_maxstep.get())
        cfg.diagonalization = self.diagonalization.get()
        cfg.mixing_mode = self.mixing_mode.get()
        cfg.mixing_beta = float(self.mixing_beta.get())
        cfg.degauss_ry = float(self.degauss.get())
        cfg.press_kbar = float(self.press_kbar.get())
        cfg.press_conv_thr = float(self.press_conv_thr.get())
        cfg.forc_conv_thr = float(self.forc_conv_thr.get())
        cfg.nstep = int(self.nstep.get())
        cfg.assume_isolated = self.assume_isolated.get()
        cfg.nosym = bool(self.nosym.get())
        cfg.noinv = bool(self.noinv.get())

        cfg.occupations = self.occupations.get().strip() or ("smearing" if self.metal.get() else "fixed")
        cfg.smearing = self.smearing.get().strip() or "mv"
        if cfg.occupations != "smearing":
            cfg.degauss_ry = 0.0
        nbnd_text = self.nbnd.get().strip()
        cfg.nbnd = int(nbnd_text) if nbnd_text else None

        cfg.use_dftu = bool(self.use_dftu.get())
        cfg.lda_plus_u_kind = int(self.lda_plus_u_kind.get())
        cfg.hubbard_u = self._parse_symbol_float_map(self.hubbard_u_text.get())
        cfg.starting_magnetization = self._parse_symbol_float_map(self.starting_mag_text.get())

        cfg.k_relax = parse_int_tuple(self.k_relax.get())  # type: ignore[assignment]
        cfg.k_scf = parse_int_tuple(self.k_scf.get())  # type: ignore[assignment]
        cfg.k_dos = parse_int_tuple(self.k_dos.get())  # type: ignore[assignment]
        cfg.k_shift = parse_int_tuple(self.k_shift.get())  # type: ignore[assignment]

        dos_emin, dos_emax, dos_delta = parse_float_tuple(self.dos_window.get())
        cfg.dos_emin = dos_emin
        cfg.dos_emax = dos_emax
        cfg.dos_deltae = dos_delta
        cfg.pdos_emin = dos_emin
        cfg.pdos_emax = dos_emax
        cfg.pdos_deltae = dos_delta

        if cfg.system_kind == "slab":
            if not cfg.cell_dofree or cfg.cell_dofree == "all":
                cfg.cell_dofree = "2Dxy"
            if not cfg.assume_isolated or cfg.assume_isolated == "none":
                cfg.assume_isolated = "2D"

        cfg.band_points_per_segment = int(self.band_points.get())
        cfg.use_seekpath = bool(self.use_seekpath.get())
        cfg.band_kpath = self._make_band_kpath(cfg.band_points_per_segment, cfg.use_seekpath)
        return cfg

    def _make_band_kpath(self, points_per_segment: int, use_seekpath: bool) -> List[Tuple[float, float, float, int, str]]:
        if self.geom is None:
            return []
        if use_seekpath:
            try:
                kpath = self.backend.try_seekpath_kpath(self.geom, points_per_segment)
                if kpath:
                    return kpath
            except Exception:
                pass
        text = self.kpath_text.get("1.0", "end").strip()
        rows: List[Tuple[str, float, float, float]] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            label, kx, ky, kz = parts[:4]
            rows.append((label, float(kx), float(ky), float(kz)))
        if not rows:
            return self.backend.default_hexagonal_kpath(points_per_segment)
        return [(kx, ky, kz, points_per_segment, label) for label, kx, ky, kz in rows]

    def analyze_material(self) -> None:
        if not self._ensure_geometry():
            messagebox.showerror("No structure", "Load a structure before analyzing material properties.")
            return
        text, _suggestions = self._material_suggestions()
        self.material_text.delete("1.0", "end")
        self.material_text.insert("1.0", text)
        self.analysis_text.delete("1.0", "end")
        self.analysis_text.insert("1.0", text)
        self.status.set("Material analysis updated.")

    def apply_material_suggestions(self) -> None:
        if not self._ensure_geometry():
            messagebox.showerror("No structure", "Load a structure before applying suggestions.")
            return
        text, suggestions = self._material_suggestions()
        self._apply_material_suggestion_values(suggestions)
        self.material_text.delete("1.0", "end")
        self.material_text.insert("1.0", text + "\n\nApplied to the GUI controls.")
        self.preview_target.set("SCF")
        self.refresh_preview()
        self.status.set("Material suggestions applied.")

    def _material_suggestions(self) -> Tuple[str, Dict[str, Any]]:
        assert self.geom is not None
        elements = geom_elements(self.geom)
        counts = count_atoms_by_symbol(self.geom)
        nat = self.geom.nat()
        lengths = lattice_lengths_angstrom(self.geom)
        pseudo_meta, missing_pseudos = selected_pseudo_metadata(self.geom, Path(self.pseudo_dir.get()).expanduser())

        heavy = [el for el in elements if atomic_z(el) >= 49]
        magnetic = [el for el in elements if el in MAGNETIC_ELEMENTS]
        correlated = [el for el in elements if el in CORRELATED_ELEMENTS]
        nonmetals = [el for el in elements if el in NONMETALS]
        organic_like = bool(set(elements) & {"C", "H"}) and bool(set(elements) & LIGHT_ORGANIC_ELEMENTS)
        layered_hint = len(set(elements) & LAYERED_HINT_ELEMENTS) >= 2
        all_metal = bool(elements) and not nonmetals

        vacuum_like = False
        molecule_like = False
        if lengths:
            a, b, c = lengths
            shortest = min(lengths)
            longest = max(lengths)
            vacuum_like = longest > 18.0 and shortest > 0 and longest / shortest > 2.5
            molecule_like = longest > 15.0 and min(lengths) > 15.0 and nat <= 80

        profile = self.material_profile.get()
        if profile == "auto":
            if molecule_like:
                effective_profile = "molecule/cluster"
            elif vacuum_like:
                effective_profile = "2D/slab"
            elif magnetic:
                effective_profile = "magnetic"
            elif heavy:
                effective_profile = "heavy/SOC"
            elif all_metal:
                effective_profile = "metal"
            else:
                effective_profile = "semiconductor/insulator"
        else:
            effective_profile = profile

        is_slab = effective_profile == "2D/slab" or vacuum_like
        is_molecule = effective_profile == "molecule/cluster"
        is_metal = effective_profile == "metal" or (profile == "auto" and all_metal and not is_molecule)
        is_magnetic = effective_profile in ("magnetic", "correlated oxide") or bool(magnetic and profile == "auto")
        wants_soc = effective_profile == "heavy/SOC" or bool(heavy and not is_molecule)
        correlated_mode = effective_profile == "correlated oxide"

        suggestions: Dict[str, Any] = {}
        suggestions["system_kind"] = "slab" if is_slab else "bulk"
        suggestions["relax_kind"] = "relax" if is_slab or is_molecule else "vc-relax"
        suggestions["cell_dofree"] = "2Dxy" if is_slab else "all"
        suggestions["assume_isolated"] = "martyna-tuckerman" if is_molecule else ("2D" if is_slab else "none")
        suggestions["input_dft"] = "PBE"
        suggestions["vdw_corr"] = "grimme-d3" if (is_slab or organic_like or layered_hint) else "none"

        if wants_soc:
            suggestions["magnetism"] = "noncolin"
            suggestions["soc"] = True
        elif is_magnetic:
            suggestions["magnetism"] = "collinear"
            suggestions["soc"] = False
        else:
            suggestions["magnetism"] = "nonmag"
            suggestions["soc"] = False

        if is_metal:
            suggestions["occupations"] = "smearing"
            suggestions["smearing"] = "mv"
            suggestions["degauss"] = 0.02
            suggestions["mixing_beta"] = 0.30
            suggestions["mixing_mode"] = "local-TF" if is_magnetic else "plain"
            suggestions["diagonalization"] = "rmm-davidson"
        elif is_magnetic:
            suggestions["occupations"] = "smearing"
            suggestions["smearing"] = "mv"
            suggestions["degauss"] = 0.01
            suggestions["mixing_beta"] = 0.25
            suggestions["mixing_mode"] = "local-TF"
            suggestions["diagonalization"] = "david"
        else:
            suggestions["occupations"] = "fixed"
            suggestions["smearing"] = self.smearing.get() or "mv"
            suggestions["degauss"] = 0.01
            suggestions["mixing_beta"] = 0.40
            suggestions["mixing_mode"] = "plain"
            suggestions["diagonalization"] = "david"

        suggestions["conv_thr"] = "1e-8"
        suggestions["electron_maxstep"] = 160 if is_magnetic or is_metal else 100
        suggestions["ion_dynamics"] = "bfgs"
        suggestions["cell_dynamics"] = "bfgs"
        suggestions["forc_conv_thr"] = "1e-3"
        suggestions["press_conv_thr"] = 0.5
        suggestions["nstep"] = 150 if is_slab or is_magnetic else 100
        suggestions["nosym"] = False
        suggestions["noinv"] = False

        k_relax, k_scf, k_dos = self._suggest_kmeshes(nat, is_slab, is_molecule, is_metal)
        suggestions["k_relax"] = k_relax
        suggestions["k_scf"] = k_scf
        suggestions["k_dos"] = k_dos
        suggestions["k_shift"] = (0, 0, 0)
        suggestions["dos_window"] = (-12.0, 12.0, 0.01)

        rec_wfc, rec_rho, dual = recommended_cutoffs(pseudo_meta, float(self.ecutwfc.get()), float(self.ecutrho.get()))
        suggestions["ecutwfc"] = round(rec_wfc, 3)
        suggestions["ecutrho"] = round(rec_rho, 3)

        start_mag = self._suggest_starting_magnetization(magnetic)
        suggestions["starting_magnetization"] = start_mag

        hubbard = self._suggest_hubbard_u(correlated)
        suggestions["use_dftu"] = bool(correlated_mode and hubbard)
        suggestions["hubbard_u"] = hubbard if correlated_mode else {}
        suggestions["lda_plus_u_kind"] = 1

        nbnd = estimate_nbnd(self.geom, pseudo_meta, suggestions["magnetism"] == "noncolin", self.do_dos.get() or self.do_bands.get() or is_metal)
        suggestions["nbnd"] = nbnd

        lines = [
            "Material analysis",
            "-----------------",
            f"Effective profile: {effective_profile}",
            f"Atoms: {nat}",
            f"Composition: {', '.join(f'{k}{v}' for k, v in counts.items()) if counts else ', '.join(elements)}",
        ]
        if lengths:
            lines.append(f"Cell lengths: a={lengths[0]:.3f} A, b={lengths[1]:.3f} A, c={lengths[2]:.3f} A")
        lines.extend(
            [
                f"Heavy elements: {', '.join(heavy) if heavy else 'none'}",
                f"Magnetic/correlated candidates: {', '.join(sorted(set(magnetic + correlated))) if magnetic or correlated else 'none'}",
                f"Vacuum/slab-like cell: {'yes' if vacuum_like else 'no'}",
                f"Organic/layered vdW hint: {'yes' if organic_like or layered_hint else 'no'}",
                "",
                "Pseudopotential metadata",
                "------------------------",
            ]
        )
        if pseudo_meta:
            for meta in pseudo_meta:
                ecut_text = []
                if meta.get("ecutwfc"):
                    ecut_text.append(f"wfc {meta['ecutwfc']:g} Ry")
                if meta.get("ecutrho"):
                    ecut_text.append(f"rho {meta['ecutrho']:g} Ry")
                if meta.get("z_valence"):
                    ecut_text.append(f"z {meta['z_valence']:g}")
                lines.append(
                    f"{meta['symbol']}: {meta['filename']} [{meta.get('pp_type') or '?'}]"
                    + (f" ({', '.join(ecut_text)})" if ecut_text else "")
                )
        if missing_pseudos:
            lines.append(f"Missing UPF metadata for: {', '.join(missing_pseudos)}")
        lines.extend(
            [
                "",
                "Recommended settings",
                "--------------------",
                f"calculation: relax={suggestions['relax_kind']}, system={suggestions['system_kind']}, cell_dofree={suggestions['cell_dofree']}",
                f"XC/vdW: input_dft={suggestions['input_dft']}, vdw_corr={suggestions['vdw_corr']}",
                f"spin: magnetism={suggestions['magnetism']}, SOC={'on' if suggestions['soc'] else 'off'}",
                f"occupations: {suggestions['occupations']}, smearing={suggestions['smearing']}, degauss={suggestions['degauss']} Ry",
                f"cutoffs: ecutwfc={suggestions['ecutwfc']} Ry, ecutrho={suggestions['ecutrho']} Ry, dual={dual:.1f}",
                f"k meshes: relax={self._fmt_tuple(k_relax)}, scf={self._fmt_tuple(k_scf)}, dos={self._fmt_tuple(k_dos)}",
                f"SCF: diagonalization={suggestions['diagonalization']}, mixing_mode={suggestions['mixing_mode']}, mixing_beta={suggestions['mixing_beta']}",
            ]
        )
        if nbnd:
            lines.append(f"nbnd: {nbnd} (estimated from UPF valence electrons with empty states)")
        if start_mag:
            lines.append(f"starting_magnetization: {self._format_symbol_float_map(start_mag)}")
        if correlated:
            lines.append("DFT+U note: U is material-dependent. The GUI only auto-enables it for the 'correlated oxide' profile.")
            if hubbard:
                lines.append(f"candidate Hubbard_U values: {self._format_symbol_float_map(hubbard)}")
        if wants_soc and pseudo_meta and any(meta.get("has_soc") is not True for meta in pseudo_meta):
            lines.append("SOC note: confirm that selected UPFs are fully relativistic before production SOC runs.")

        return "\n".join(lines), suggestions

    def _suggest_kmeshes(self, nat: int, is_slab: bool, is_molecule: bool, is_metal: bool) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
        if is_molecule:
            return (1, 1, 1), (1, 1, 1), (1, 1, 1)
        if nat <= 4:
            relax, scf, dos = 6, 10, 16
        elif nat <= 20:
            relax, scf, dos = 5, 8, 12
        elif nat <= 60:
            relax, scf, dos = 3, 5, 8
        else:
            relax, scf, dos = 2, 3, 4
        if is_metal:
            scf += 2
            dos += 4
        if is_slab:
            return (relax, relax, 1), (scf, scf, 1), (dos, dos, 1)
        return (relax, relax, relax), (scf, scf, scf), (dos, dos, dos)

    def _suggest_starting_magnetization(self, elements: List[str]) -> Dict[str, float]:
        defaults = {
            "V": 0.5, "Cr": 0.6, "Mn": 0.7, "Fe": 0.6, "Co": 0.5, "Ni": 0.4, "Cu": 0.2,
            "Ce": 0.6, "Pr": 0.6, "Nd": 0.6, "Sm": 0.6, "Eu": 0.8, "Gd": 0.8,
            "Tb": 0.8, "Dy": 0.8, "Ho": 0.8, "Er": 0.8, "U": 0.6,
        }
        return {el: defaults.get(el, 0.5) for el in elements if el in defaults}

    def _suggest_hubbard_u(self, elements: List[str]) -> Dict[str, float]:
        defaults = {
            "Ti": 3.0, "V": 3.0, "Cr": 3.5, "Mn": 4.0, "Fe": 4.0, "Co": 4.0,
            "Ni": 5.0, "Cu": 6.0, "Ce": 4.5, "Pr": 5.0, "Nd": 5.0, "U": 4.0,
        }
        return {el: defaults[el] for el in elements if el in defaults}

    def _apply_material_suggestion_values(self, suggestions: Dict[str, Any]) -> None:
        self.system_kind.set(suggestions["system_kind"])
        self.relax_kind.set(suggestions["relax_kind"])
        self.cell_dofree.set(suggestions["cell_dofree"])
        self.assume_isolated.set(suggestions["assume_isolated"])
        self.input_dft.set(suggestions["input_dft"])
        self.vdw_corr.set(suggestions["vdw_corr"])
        self.magnetism.set(suggestions["magnetism"])
        self.soc.set(bool(suggestions["soc"]))
        self.occupations.set(suggestions["occupations"])
        self.metal.set(suggestions["occupations"] == "smearing")
        self.smearing.set(suggestions["smearing"])
        self.degauss.set(float(suggestions["degauss"]))
        self.mixing_beta.set(float(suggestions["mixing_beta"]))
        self.mixing_mode.set(suggestions["mixing_mode"])
        self.diagonalization.set(suggestions["diagonalization"])
        self.conv_thr.set(suggestions["conv_thr"])
        self.electron_maxstep.set(int(suggestions["electron_maxstep"]))
        self.ion_dynamics.set(suggestions["ion_dynamics"])
        self.cell_dynamics.set(suggestions["cell_dynamics"])
        self.forc_conv_thr.set(suggestions["forc_conv_thr"])
        self.press_conv_thr.set(float(suggestions["press_conv_thr"]))
        self.nstep.set(int(suggestions["nstep"]))
        self.nosym.set(bool(suggestions["nosym"]))
        self.noinv.set(bool(suggestions["noinv"]))
        self.k_relax.set(self._fmt_tuple(suggestions["k_relax"]))
        self.k_scf.set(self._fmt_tuple(suggestions["k_scf"]))
        self.k_dos.set(self._fmt_tuple(suggestions["k_dos"]))
        self.k_shift.set(self._fmt_tuple(suggestions["k_shift"]))
        self.dos_window.set(self._fmt_tuple(suggestions["dos_window"]))
        self.ecutwfc.set(float(suggestions["ecutwfc"]))
        self.ecutrho.set(float(suggestions["ecutrho"]))
        self.nbnd.set(str(suggestions["nbnd"]) if suggestions.get("nbnd") else "")
        self.starting_mag_text.set(self._format_symbol_float_map(suggestions.get("starting_magnetization", {})))
        self.use_dftu.set(bool(suggestions.get("use_dftu")))
        self.lda_plus_u_kind.set(int(suggestions.get("lda_plus_u_kind", 1)))
        self.hubbard_u_text.set(self._format_symbol_float_map(suggestions.get("hubbard_u", {})))

    def _fmt_tuple(self, values: Iterable[Any]) -> str:
        out: List[str] = []
        for value in values:
            if isinstance(value, float) and abs(value - int(value)) > 1e-12:
                out.append(f"{value:g}")
            else:
                out.append(str(int(value)) if isinstance(value, (int, float)) else str(value))
        return " ".join(out)

    def _ensure_geometry(self) -> bool:
        if self.geom is not None:
            return True
        if self.structure_path.get().strip():
            self.load_structure()
        return self.geom is not None

    def refresh_preview(self) -> None:
        self.preview_text.delete("1.0", "end")
        if not self.backend and not self._load_backend(show_errors=False):
            self.preview_text.insert("1.0", "Backend is not loaded.")
            return

        target = self.preview_target.get()
        if target == "Generated file":
            text = self._read_generated_file_for_preview()
            self.preview_text.insert("1.0", text)
            return

        if not self._ensure_geometry():
            self.preview_text.insert("1.0", "Load a structure to preview QE input.")
            return

        try:
            if target == "Structure":
                text = summarize_geometry(self.geom)
            else:
                cfg = self._build_config()
                if target == "Relax":
                    calc = cfg.relax_kind
                    kmesh = cfg.k_relax
                    extra_ctrl = {
                        "etot_conv_thr": self.backend.qe_num(1.5e-4),
                        "nstep": self.backend.qe_num(cfg.nstep),
                        "forc_conv_thr": self.backend.qe_num(cfg.forc_conv_thr),
                    }
                    nls, cards, comments = self.backend.make_pw_input(
                        self.geom, cfg, calc, kmesh, cfg.k_shift, extra_control=extra_ctrl
                    )
                elif target == "DOS NSCF":
                    nls, cards, comments = self.backend.make_pw_input(
                        self.geom,
                        cfg,
                        "nscf",
                        cfg.k_dos,
                        cfg.k_shift,
                        extra_electrons={"startingpot": qestr("file"), "startingwfc": qestr("file")},
                    )
                elif target == "Bands":
                    nls, cards, comments = self.backend.make_pw_input(
                        self.geom,
                        cfg,
                        "bands",
                        cfg.k_scf,
                        cfg.k_shift,
                        extra_electrons={"startingpot": qestr("file"), "startingwfc": qestr("file")},
                        kpoints_block=self.backend.make_kpoints_crystal_b(cfg.band_kpath),
                    )
                else:
                    nls, cards, comments = self.backend.make_pw_input(self.geom, cfg, "scf", cfg.k_scf, cfg.k_shift)
                text = self.backend.qe_input_to_string(nls, cards, comments)
            self.preview_text.insert("1.0", text)
            self.status.set("Preview refreshed.")
        except Exception as exc:
            self.preview_text.insert("1.0", f"Preview failed:\n{exc}")

    def generate_workflow(self) -> None:
        if not self.backend and not self._load_backend(show_errors=True):
            return
        if not self._ensure_geometry():
            messagebox.showerror("No structure", "Load a structure before generating workflow files.")
            return
        try:
            cfg = self._build_config()
            project_dir = Path(self.project_dir.get()).expanduser().resolve()
            project_dir.mkdir(parents=True, exist_ok=True)

            geom_dir = project_dir / "geometry"
            geom_dir.mkdir(exist_ok=True)
            write_geometry_file(self.backend, self.geom, geom_dir / "geometry.in")

            self.backend.generate_workflow_files(self.geom, cfg, project_dir / "workflow")
            self._write_launcher(project_dir, cfg)
            self.run_input_path.set(str(project_dir / "workflow/01_scf/pw.scf.in"))
            self.preview_target.set("Generated file")
            self.refresh_preview()
            self.status.set(f"Workflow generated under {project_dir}")
            messagebox.showinfo("Generated", f"Workflow generated under:\n{project_dir}")
        except Exception as exc:
            messagebox.showerror("Generation error", str(exc))

    def _write_launcher(self, project_dir: Path, cfg: Any) -> None:
        run_gui = project_dir / "run_selected.sh"
        pw = self.pw_path.get().strip() or "pw.x"
        mpirun = self.mpirun_path.get().strip() or "mpirun"
        qe_bin = str(Path(pw).expanduser().parent) if Path(pw).name == "pw.x" else ""
        np = max(1, int(self.mpiprocs.get()))
        lines = [
            "#!/bin/bash",
            "set -e",
        ]
        if needs_nanolabo_env(pw, mpirun):
            lines.extend(
                [
                    f"export OPAL_PREFIX={shlex.quote(str(NANOLABO_ROOT / 'exec.LINUX/mpi'))}",
                    f"export LD_LIBRARY_PATH={shlex.quote(str(NANOLABO_ROOT / 'exec.LINUX/mpi/lib'))}:$LD_LIBRARY_PATH",
                    f"export PATH={shlex.quote(str(NANOLABO_QE))}:{shlex.quote(str(NANOLABO_ROOT / 'exec.LINUX/mpi/bin'))}:$PATH",
                ]
            )
        lines.extend(
            [
            "if [ $# -lt 1 ]; then",
            "  echo 'Usage: ./run_selected.sh path/to/input.in'",
            "  exit 2",
            "fi",
            "input=$1",
            "out=${input%.in}.out",
            "base=$(basename \"$input\")",
            "parent=$(basename \"$(dirname \"$input\")\")",
            "exe=pw.x",
            "case \"$base:$parent\" in",
            "  *projwfc*:*|*:04_projwfc) exe=projwfc.x ;;",
            "  pw.*:*) exe=pw.x ;;",
            "  dos*:*|*:03_dos) exe=dos.x ;;",
            "  *bands*:*) exe=bands.x ;;",
            "  *dynmat*:*) exe=dynmat.x ;;",
            "  *q2r*:*) exe=q2r.x ;;",
            "  *matdyn*:*) exe=matdyn.x ;;",
            "  ph*:*|*:07_phonon_gamma|*:08_phonon_disp) exe=ph.x ;;",
            "  *neb*:*) exe=neb.x ;;",
            "  *gipaw*:*) exe=gipaw.x ;;",
            "  *xspectra*:*) exe=xspectra.x ;;",
            "  *turbo_lanczos*:*) exe=turbo_lanczos.x ;;",
            "  *turbo_spectrum*:*) exe=turbo_spectrum.x ;;",
            "esac",
            f"if [ -n {shlex.quote(qe_bin)} ] && [ -x {shlex.quote(qe_bin)}/$exe ]; then",
            f"  exe={shlex.quote(qe_bin)}/$exe",
            "fi",
            ]
        )
        lines.extend(
            [
                f"case \"$(basename \"$exe\")\" in pw.x|ph.x|neb.x|cp.x) use_mpi={np} ;; *) use_mpi=1 ;; esac",
                "if [ -f /home/shahi/bin/dft_tools/core_affinity.sh ]; then",
                "  source /home/shahi/bin/dft_tools/core_affinity.sh",
                "  dft_configure_core_affinity",
                "fi",
                'rankfile="${QE_RANKFILE:-${DFT_RANKFILE:-}}"',
                "if [ \"$use_mpi\" -gt 1 ]; then",
                "  if [ -n \"$rankfile\" ] && [ -f \"$rankfile\" ]; then",
                f"    {shlex.quote(mpirun)} -np \"$use_mpi\" --map-by \"rankfile:file=$rankfile\" \"$exe\" -in \"$input\" > \"$out\"",
                "  else",
                f"    {shlex.quote(mpirun)} -np \"$use_mpi\" \"$exe\" -in \"$input\" > \"$out\"",
                "  fi",
                "else",
                "  \"$exe\" -in \"$input\" > \"$out\"",
                "fi",
            ]
        )
        run_gui.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            run_gui.chmod(0o755)
        except Exception:
            pass

        config_path = project_dir / "qe_gui_config.json"
        config_path.write_text(json.dumps(self._config_payload(), indent=2), encoding="utf-8")

    def _read_generated_file_for_preview(self) -> str:
        path = Path(self.run_input_path.get()).expanduser()
        if not path.exists():
            path = Path(self.project_dir.get()).expanduser() / "workflow/01_scf/pw.scf.in"
        if not path.exists():
            return "No generated file found yet."
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return f"Could not read {path}: {exc}"

    def open_generated_preview_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select generated file to preview",
            initialdir=str(Path(self.project_dir.get()).expanduser()),
            filetypes=[("QE files", "*.in *.out *.txt *.sh"), ("All files", "*")],
        )
        if path:
            self.run_input_path.set(path)
            self.preview_target.set("Generated file")
            self.refresh_preview()

    def _use_generated_scf(self) -> None:
        path = Path(self.project_dir.get()).expanduser() / "workflow/01_scf/pw.scf.in"
        self.run_input_path.set(str(path))

    def run_selected_input(self) -> None:
        if self.current_process and self.current_process.poll() is None:
            messagebox.showwarning("Job running", "A QE process is already running.")
            return
        input_path = Path(self.run_input_path.get()).expanduser().resolve()
        if not input_path.exists():
            messagebox.showerror("Input missing", "Choose an existing QE input file.")
            return
        pw = Path(self.pw_path.get()).expanduser()
        if not pw.exists() and shutil.which(str(pw)) is None:
            messagebox.showerror("pw.x missing", "Set the pw.x executable path.")
            return

        program = infer_qe_program(input_path)
        exe = self._resolve_qe_exe(program)
        np = max(1, int(self.mpiprocs.get()))
        if np > 1 and qe_program_uses_mpi(program):
            mpirun = Path(self.mpirun_path.get()).expanduser()
            if not mpirun.exists() and shutil.which(str(mpirun)) is None:
                messagebox.showerror("MPI missing", "Set the mpirun/mpiexec path or set MPI ranks to 1.")
                return
            rankfile = os.environ.get("QE_RANKFILE") or os.environ.get("DFT_RANKFILE")
            if rankfile and Path(rankfile).is_file():
                cmd = [str(mpirun), "-np", str(np), "--map-by", f"rankfile:file={rankfile}", str(exe), "-in", input_path.name]
            else:
                cmd = [str(mpirun), "-np", str(np), str(exe), "-in", input_path.name]
        else:
            cmd = [str(exe), "-in", input_path.name]

        self.log_text.delete("1.0", "end")
        self._append_log(f"$ {' '.join(cmd)}\n\n")
        self.status.set(f"Running {input_path.name}")
        env = nanolabo_runtime_env() if needs_nanolabo_env(str(exe), self.mpirun_path.get()) else dict(os.environ)
        self.process_thread = threading.Thread(target=self._run_process_worker, args=(cmd, input_path.parent, env), daemon=True)
        self.process_thread.start()

    def _resolve_qe_exe(self, program: str) -> Path:
        pw = Path(self.pw_path.get()).expanduser()
        if pw.name == "pw.x":
            candidate = pw.parent / program
            if candidate.exists():
                return candidate
        found = shutil.which(program)
        if found:
            return Path(found)
        if program == "pw.x":
            return pw
        return Path(program)

    def _run_process_worker(self, cmd: List[str], cwd: Path, env: Dict[str, str]) -> None:
        try:
            self.current_process = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert self.current_process.stdout is not None
            for line in self.current_process.stdout:
                self.output_queue.put(line)
            rc = self.current_process.wait()
            self.output_queue.put(f"\n[process exited with code {rc}]\n")
        except Exception as exc:
            self.output_queue.put(f"\n[run failed] {exc}\n")
        finally:
            self.current_process = None

    def _drain_output_queue(self) -> None:
        try:
            while True:
                self._append_log(self.output_queue.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self._drain_output_queue)

    def _append_log(self, text: str) -> None:
        self.log_text.insert("end", text)
        self.log_text.see("end")
        if text.startswith("[process exited") or text.startswith("\n[process exited"):
            self.status.set("QE process finished.")

    def stop_running_job(self) -> None:
        if self.current_process and self.current_process.poll() is None:
            self.current_process.terminate()
            self.status.set("Termination requested.")

    def analyze_log_pane(self) -> None:
        text = self.log_text.get("1.0", "end")
        self.analysis_text.delete("1.0", "end")
        self.analysis_text.insert("1.0", extract_qe_summary(text))

    def analyze_output_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select QE output",
            initialdir=str(Path(self.run_input_path.get()).expanduser().parent if self.run_input_path.get() else Path(self.project_dir.get()).expanduser()),
            filetypes=[("QE output", "*.out *.log *"), ("All files", "*")],
        )
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
            self.analysis_text.delete("1.0", "end")
            self.analysis_text.insert("1.0", f"{path}\n\n{extract_qe_summary(text)}")
        except Exception as exc:
            messagebox.showerror("Analysis error", str(exc))

    def _config_payload(self) -> Dict[str, Any]:
        return {
            "backend_path": self.backend_path.get(),
            "project_name": self.project_name.get(),
            "project_dir": self.project_dir.get(),
            "structure_path": self.structure_path.get(),
            "pseudo_dir": self.pseudo_dir.get(),
            "pw_path": self.pw_path.get(),
            "mpirun_path": self.mpirun_path.get(),
            "mpiprocs": self.mpiprocs.get(),
            "prefix": self.prefix.get(),
            "outdir": self.outdir.get(),
            "system_kind": self.system_kind.get(),
            "relax_kind": self.relax_kind.get(),
            "material_profile": self.material_profile.get(),
            "input_dft": self.input_dft.get(),
            "vdw_corr": self.vdw_corr.get(),
            "magnetism": self.magnetism.get(),
            "soc": self.soc.get(),
            "metal": self.metal.get(),
            "occupations": self.occupations.get(),
            "smearing": self.smearing.get(),
            "diagonalization": self.diagonalization.get(),
            "mixing_mode": self.mixing_mode.get(),
            "ion_dynamics": self.ion_dynamics.get(),
            "cell_dynamics": self.cell_dynamics.get(),
            "cell_dofree": self.cell_dofree.get(),
            "assume_isolated": self.assume_isolated.get(),
            "nbnd": self.nbnd.get(),
            "electron_maxstep": self.electron_maxstep.get(),
            "nstep": self.nstep.get(),
            "forc_conv_thr": self.forc_conv_thr.get(),
            "press_conv_thr": self.press_conv_thr.get(),
            "nosym": self.nosym.get(),
            "noinv": self.noinv.get(),
            "use_dftu": self.use_dftu.get(),
            "lda_plus_u_kind": self.lda_plus_u_kind.get(),
            "hubbard_u_text": self.hubbard_u_text.get(),
            "starting_mag_text": self.starting_mag_text.get(),
            "ecutwfc": self.ecutwfc.get(),
            "ecutrho": self.ecutrho.get(),
            "conv_thr": self.conv_thr.get(),
            "mixing_beta": self.mixing_beta.get(),
            "degauss": self.degauss.get(),
            "press_kbar": self.press_kbar.get(),
            "k_relax": self.k_relax.get(),
            "k_scf": self.k_scf.get(),
            "k_dos": self.k_dos.get(),
            "k_shift": self.k_shift.get(),
            "dos_window": self.dos_window.get(),
            "band_points": self.band_points.get(),
            "use_seekpath": self.use_seekpath.get(),
            "manual_kpath": self.kpath_text.get("1.0", "end").strip() if hasattr(self, "kpath_text") else self.manual_kpath.get(),
            "do_relax": self.do_relax.get(),
            "do_scf": self.do_scf.get(),
            "do_dos": self.do_dos.get(),
            "do_bands": self.do_bands.get(),
            "do_phonon_gamma": self.do_phonon_gamma.get(),
            "do_phonon_disp": self.do_phonon_disp.get(),
            "do_md": self.do_md.get(),
        }

    def save_config(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save GUI config",
            initialdir=str(Path(self.project_dir.get()).expanduser()),
            initialfile="qe_gui_config.json",
            defaultextension=".json",
            filetypes=[("JSON", "*.json"), ("All files", "*")],
        )
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(self._config_payload(), indent=2), encoding="utf-8")
            self.status.set(f"Config saved: {path}")
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))

    def load_config(self) -> None:
        path = filedialog.askopenfilename(
            title="Load GUI config",
            initialdir=str(HOME),
            filetypes=[("JSON", "*.json"), ("All files", "*")],
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self._apply_config_payload(data)
            self.status.set(f"Config loaded: {path}")
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))

    def _apply_config_payload(self, data: Dict[str, Any]) -> None:
        mapping = {
            "backend_path": self.backend_path,
            "project_name": self.project_name,
            "project_dir": self.project_dir,
            "structure_path": self.structure_path,
            "pseudo_dir": self.pseudo_dir,
            "pw_path": self.pw_path,
            "mpirun_path": self.mpirun_path,
            "mpiprocs": self.mpiprocs,
            "prefix": self.prefix,
            "outdir": self.outdir,
            "system_kind": self.system_kind,
            "relax_kind": self.relax_kind,
            "material_profile": self.material_profile,
            "input_dft": self.input_dft,
            "vdw_corr": self.vdw_corr,
            "magnetism": self.magnetism,
            "soc": self.soc,
            "metal": self.metal,
            "occupations": self.occupations,
            "smearing": self.smearing,
            "diagonalization": self.diagonalization,
            "mixing_mode": self.mixing_mode,
            "ion_dynamics": self.ion_dynamics,
            "cell_dynamics": self.cell_dynamics,
            "cell_dofree": self.cell_dofree,
            "assume_isolated": self.assume_isolated,
            "nbnd": self.nbnd,
            "electron_maxstep": self.electron_maxstep,
            "nstep": self.nstep,
            "forc_conv_thr": self.forc_conv_thr,
            "press_conv_thr": self.press_conv_thr,
            "nosym": self.nosym,
            "noinv": self.noinv,
            "use_dftu": self.use_dftu,
            "lda_plus_u_kind": self.lda_plus_u_kind,
            "hubbard_u_text": self.hubbard_u_text,
            "starting_mag_text": self.starting_mag_text,
            "ecutwfc": self.ecutwfc,
            "ecutrho": self.ecutrho,
            "conv_thr": self.conv_thr,
            "mixing_beta": self.mixing_beta,
            "degauss": self.degauss,
            "press_kbar": self.press_kbar,
            "k_relax": self.k_relax,
            "k_scf": self.k_scf,
            "k_dos": self.k_dos,
            "k_shift": self.k_shift,
            "dos_window": self.dos_window,
            "band_points": self.band_points,
            "use_seekpath": self.use_seekpath,
            "do_relax": self.do_relax,
            "do_scf": self.do_scf,
            "do_dos": self.do_dos,
            "do_bands": self.do_bands,
            "do_phonon_gamma": self.do_phonon_gamma,
            "do_phonon_disp": self.do_phonon_disp,
            "do_md": self.do_md,
        }
        for key, var in mapping.items():
            if key in data:
                var.set(data[key])
        if "manual_kpath" in data:
            self.kpath_text.delete("1.0", "end")
            self.kpath_text.insert("1.0", data["manual_kpath"])
        self._load_backend(show_errors=False)


def main() -> None:
    app = QENanoLaboGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
