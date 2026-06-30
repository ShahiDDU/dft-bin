#!/usr/bin/env python3
"""
Interactive Quantum ESPRESSO VCA helper.

What this script does
---------------------
1. Recursively scans a pseudopotential folder for UPF files.
2. Lets you interactively choose pure-species pseudopotentials.
3. Lets you interactively build one or more VCA pseudopotentials with virtual_v2.x.
4. Computes atomic masses for the chosen species and the full compound.
5. Writes a ready-to-paste ATOMIC_SPECIES block and summary files.

Typical use
-----------
    python3 qe_vca_interactive.py

Notes
-----
- The script assumes Quantum ESPRESSO is already installed.
- It tries to locate virtual_v2.x in PATH, but you can also enter a full path.
- Selected pure UPFs are copied into the output directory so the final
  ATOMIC_SPECIES block is easy to use.
- Mixed VCA UPFs are written into the output directory and can also be copied
  by hand if you prefer.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# Conventional atomic weights / mass numbers in amu.
# Values are suitable for ATOMIC_SPECIES usage and general mass bookkeeping.
ATOMIC_WEIGHTS: Dict[str, float] = {
    "H": 1.008,
    "He": 4.002602,
    "Li": 6.94,
    "Be": 9.0121831,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998403163,
    "Ne": 20.1797,
    "Na": 22.98976928,
    "Mg": 24.305,
    "Al": 26.9815385,
    "Si": 28.085,
    "P": 30.973761998,
    "S": 32.06,
    "Cl": 35.45,
    "Ar": 39.948,
    "K": 39.0983,
    "Ca": 40.078,
    "Sc": 44.955908,
    "Ti": 47.867,
    "V": 50.9415,
    "Cr": 51.9961,
    "Mn": 54.938044,
    "Fe": 55.845,
    "Co": 58.933194,
    "Ni": 58.6934,
    "Cu": 63.546,
    "Zn": 65.38,
    "Ga": 69.723,
    "Ge": 72.63,
    "As": 74.921595,
    "Se": 78.971,
    "Br": 79.904,
    "Kr": 83.798,
    "Rb": 85.4678,
    "Sr": 87.62,
    "Y": 88.90584,
    "Zr": 91.224,
    "Nb": 92.90637,
    "Mo": 95.95,
    "Tc": 98.0,
    "Ru": 101.07,
    "Rh": 102.9055,
    "Pd": 106.42,
    "Ag": 107.8682,
    "Cd": 112.414,
    "In": 114.818,
    "Sn": 118.71,
    "Sb": 121.76,
    "Te": 127.6,
    "I": 126.90447,
    "Xe": 131.293,
    "Cs": 132.90545196,
    "Ba": 137.327,
    "La": 138.90547,
    "Ce": 140.116,
    "Pr": 140.90766,
    "Nd": 144.242,
    "Pm": 145.0,
    "Sm": 150.36,
    "Eu": 151.964,
    "Gd": 157.25,
    "Tb": 158.92535,
    "Dy": 162.5,
    "Ho": 164.93033,
    "Er": 167.259,
    "Tm": 168.93422,
    "Yb": 173.045,
    "Lu": 174.9668,
    "Hf": 178.49,
    "Ta": 180.94788,
    "W": 183.84,
    "Re": 186.207,
    "Os": 190.23,
    "Ir": 192.217,
    "Pt": 195.084,
    "Au": 196.966569,
    "Hg": 200.592,
    "Tl": 204.38,
    "Pb": 207.2,
    "Bi": 208.9804,
    "Po": 209.0,
    "At": 210.0,
    "Rn": 222.0,
    "Fr": 223.0,
    "Ra": 226.0,
    "Ac": 227.0,
    "Th": 232.0377,
    "Pa": 231.03588,
    "U": 238.02891,
    "Np": 237.0,
    "Pu": 244.0,
    "Am": 243.0,
    "Cm": 247.0,
    "Bk": 247.0,
    "Cf": 251.0,
    "Es": 252.0,
    "Fm": 257.0,
    "Md": 258.0,
    "No": 259.0,
    "Lr": 266.0,
    "Rf": 267.0,
    "Db": 268.0,
    "Sg": 269.0,
    "Bh": 270.0,
    "Hs": 269.0,
    "Mt": 278.0,
    "Ds": 281.0,
    "Rg": 282.0,
    "Cn": 285.0,
    "Nh": 286.0,
    "Fl": 289.0,
    "Mc": 290.0,
    "Lv": 293.0,
    "Ts": 294.0,
    "Og": 294.0,
}

EXECUTABLE_CANDIDATES = ("virtual_v2.x", "Virtual_V2.x", "virtual_v2", "Virtual_V2")


@dataclass
class PseudoInfo:
    path: str
    filename: str
    element: Optional[str] = None
    pseudo_type: str = "unknown"
    relativistic: str = "unknown"  # full / scalar / nonrel / unknown
    dft: Optional[str] = None
    z_valence: Optional[float] = None
    score: float = 0.0
    notes: List[str] = field(default_factory=list)


@dataclass
class SpeciesEntry:
    label: str
    kind: str  # pure / vca
    mass: float
    pseudo_filename: str
    pseudo_path: str
    expansion: Dict[str, float]  # per one species label -> elemental makeup
    source_summary: str
    extra: Dict[str, object] = field(default_factory=dict)


def prompt_str(message: str, default: Optional[str] = None, allow_empty: bool = False) -> str:
    while True:
        if default is None:
            raw = input(f"{message}: ").strip()
        else:
            raw = input(f"{message} [{default}]: ").strip()
        if raw:
            return raw
        if default is not None:
            return default
        if allow_empty:
            return ""
        print("Please enter a value.")


def prompt_yes_no(message: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        raw = input(f"{message} {suffix}: ").strip().lower()
        if not raw:
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("Please answer y or n.")


def prompt_int(message: str, default: Optional[int] = None, minimum: Optional[int] = None) -> int:
    while True:
        raw = prompt_str(message, str(default) if default is not None else None)
        try:
            value = int(raw)
            if minimum is not None and value < minimum:
                print(f"Please enter an integer >= {minimum}.")
                continue
            return value
        except ValueError:
            print("Please enter an integer.")


_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def prompt_float(
    message: str,
    default: Optional[float] = None,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    while True:
        raw = prompt_str(message, str(default) if default is not None else None)
        try:
            value = float(raw)
            if minimum is not None and value < minimum:
                print(f"Please enter a number >= {minimum}.")
                continue
            if maximum is not None and value > maximum:
                print(f"Please enter a number <= {maximum}.")
                continue
            return value
        except ValueError:
            print("Please enter a number.")


def normalize_symbol(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    if len(text) == 1:
        return text.upper()
    return text[0].upper() + text[1:].lower()


def safe_label(text: str) -> str:
    text = text.strip()
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "_", text)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "Species"


_ELEMENT_PATTERNS = [
    re.compile(r'element\s*=\s*["\']([A-Za-z]{1,2})["\']', re.IGNORECASE),
    re.compile(r'^\s*([A-Za-z]{1,2})\s+Element\b', re.IGNORECASE | re.MULTILINE),
    re.compile(r'\bElement\s*[:=]?\s*([A-Za-z]{1,2})\b', re.IGNORECASE),
]


def read_text_safely(path: Path, max_bytes: int = 300_000) -> str:
    with path.open("rb") as f:
        data = f.read(max_bytes)
    return data.decode("utf-8", errors="ignore")


def parse_element_from_text(text: str, filename: str) -> Optional[str]:
    for pat in _ELEMENT_PATTERNS:
        m = pat.search(text)
        if m:
            return normalize_symbol(m.group(1))

    tokens = re.split(r"[^A-Za-z]+", Path(filename).stem)
    for token in tokens:
        if 1 <= len(token) <= 2:
            sym = normalize_symbol(token)
            if sym in ATOMIC_WEIGHTS:
                return sym
    return None


def parse_relativity(text: str, filename: str) -> str:
    low = text.lower()
    name = filename.lower()
    if (
        'has_so="t"' in low
        or 'relativistic="full"' in low
        or 'full relativistic' in low
        or 'full-relativistic' in low
        or 'spin-orbit' in low
        or re.search(r'(^|[._-])fr([._-]|$)', name)
        or '.rel-' in name
        or name.startswith('rel-')
    ):
        return "full"
    if 'scalar relativistic' in low or 'scalar-relativistic' in low or re.search(r'(^|[._-])sr([._-]|$)', name):
        return "scalar"
    if 'non relativistic' in low or 'non-relativistic' in low:
        return "nonrel"
    return "unknown"


def parse_pseudo_type(text: str, filename: str) -> str:
    low = text.lower()
    name = filename.lower()
    if 'pseudo_type="paw"' in low or re.search(r'\bpaw\b', low) or 'kjpaw' in name:
        return "PAW"
    if 'ultrasoft' in low or 'is_ultrasoft="t"' in low or 'uspp' in low or 'rrkjus' in name:
        return "USPP"
    if 'norm-conserving' in low or 'pseudo_type="nc"' in low or 'norm conserving' in low:
        return "NC"
    return "unknown"


def parse_dft(text: str, filename: str) -> Optional[str]:
    low = text.lower()
    for token in ("PBEsol", "PBE", "LDA", "PZ", "PW91", "BLYP", "BP"):
        if token.lower() in low or token.lower() in filename.lower():
            return token
    return None


def parse_z_valence(text: str) -> Optional[float]:
    patterns = [
        re.compile(r'z_valence\s*=\s*["\']?([0-9]+(?:\.[0-9]+)?)', re.IGNORECASE),
        re.compile(r'Z\s*valence\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)', re.IGNORECASE),
        re.compile(r'\bzp\s*=\s*([0-9]+(?:\.[0-9]+)?)', re.IGNORECASE),
    ]
    for pat in patterns:
        m = pat.search(text)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
    return None


def inspect_upf(path: Path) -> PseudoInfo:
    text = read_text_safely(path)
    info = PseudoInfo(
        path=str(path.resolve()),
        filename=path.name,
        element=parse_element_from_text(text, path.name),
        pseudo_type=parse_pseudo_type(text, path.name),
        relativistic=parse_relativity(text, path.name),
        dft=parse_dft(text, path.name),
        z_valence=parse_z_valence(text),
    )
    if info.pseudo_type == "PAW":
        info.notes.append("PAW detected")
    if info.relativistic == "full":
        info.notes.append("SOC-capable/full-relativistic")
    return info


def collect_upf_files(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".upf"])


def matches_element(info: PseudoInfo, target: str) -> bool:
    target = normalize_symbol(target)
    if info.element == target:
        return True
    stem = Path(info.filename).stem
    tokens = [normalize_symbol(tok) for tok in re.split(r"[^A-Za-z]+", stem) if tok]
    return target in tokens or target.lower() in info.filename.lower()


def score_candidate(info: PseudoInfo, target: str, prefer_full_rel: bool = True) -> float:
    score = 0.0
    target = normalize_symbol(target)
    if info.element == target:
        score += 1000.0
    elif matches_element(info, target):
        score += 300.0
    else:
        score -= 500.0

    if prefer_full_rel:
        if info.relativistic == "full":
            score += 200.0
        elif info.relativistic == "scalar":
            score += 25.0
        elif info.relativistic == "nonrel":
            score -= 40.0
    else:
        if info.relativistic == "full":
            score += 50.0

    if info.pseudo_type == "PAW":
        score -= 300.0
    elif info.pseudo_type == "NC":
        score += 50.0
    elif info.pseudo_type == "USPP":
        score += 30.0

    if info.dft == "PBE":
        score += 10.0
    score -= len(info.path) * 1e-4
    return score


def format_candidate_line(index: int, info: PseudoInfo) -> str:
    ztxt = "-" if info.z_valence is None else f"{info.z_valence:g}"
    dft = info.dft or "-"
    elem = info.element or "?"
    return (
        f"[{index:>2}] {info.filename}\n"
        f"     element={elem:<2}  type={info.pseudo_type:<5}  rel={info.relativistic:<7}  dft={dft:<6}  zval={ztxt}\n"
        f"     path={info.path}"
    )


def choose_candidate_from_list(candidates: Sequence[PseudoInfo], target: str) -> PseudoInfo:
    if not candidates:
        raise RuntimeError("No candidates to choose from.")

    page_size = 20
    shown = min(page_size, len(candidates))
    while True:
        print("\nMatching UPF candidates:")
        for idx, cand in enumerate(candidates[:shown], start=1):
            print(format_candidate_line(idx, cand))
        if shown < len(candidates):
            print(f"[a] Show all {len(candidates)} candidates")
        print("[m] Enter a manual UPF path")
        choice = input(f"Select the UPF for {target}: ").strip()
        if not choice:
            print("Please choose a number, 'a', or 'm'.")
            continue
        if choice.lower() == "a" and shown < len(candidates):
            shown = len(candidates)
            continue
        if choice.lower() == "m":
            raw = prompt_str("Enter full path to the UPF file")
            path = Path(raw).expanduser().resolve()
            if not path.is_file():
                print(f"File not found: {path}")
                continue
            return inspect_upf(path)
        try:
            idx = int(choice)
            if 1 <= idx <= shown:
                return candidates[idx - 1]
        except ValueError:
            pass
        print("Invalid selection.")


def select_upf_interactively(
    all_infos: Sequence[PseudoInfo],
    element: str,
    prefer_full_rel: bool,
    cache: Dict[str, PseudoInfo],
) -> PseudoInfo:
    element = normalize_symbol(element)
    if element in cache:
        cached = cache[element]
        print(f"\nPreviously selected for {element}: {cached.filename}")
        if prompt_yes_no("Reuse this file", default=True):
            return cached

    candidates = []
    for info in all_infos:
        if matches_element(info, element):
            data = asdict(info)
            data["score"] = score_candidate(info, element, prefer_full_rel)
            candidates.append(PseudoInfo(**data))
    candidates.sort(key=lambda x: x.score, reverse=True)

    if not candidates:
        print(f"\nNo automatic match found for {element}.")
        while True:
            raw = prompt_str("Enter full path to the UPF file for this element")
            path = Path(raw).expanduser().resolve()
            if not path.is_file():
                print(f"File not found: {path}")
                continue
            selected = inspect_upf(path)
            cache[element] = selected
            return selected

    selected = choose_candidate_from_list(candidates, element)
    cache[element] = selected
    return selected


def locate_virtual_v2_interactively() -> Optional[str]:
    for candidate in EXECUTABLE_CANDIDATES:
        found = shutil.which(candidate)
        if found:
            print(f"Found virtual_v2 executable: {found}")
            if prompt_yes_no("Use this executable", default=True):
                return found
            break

    while True:
        raw = prompt_str(
            "Enter full path to virtual_v2.x (or leave empty to skip running it)",
            default="",
            allow_empty=True,
        )
        if not raw:
            return None
        path = shutil.which(raw) or raw
        if Path(path).exists():
            return str(Path(path).resolve())
        print(f"Executable not found: {raw}")


def unique_destination(dest_dir: Path, filename: str) -> Path:
    base = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = dest_dir / filename
    counter = 1
    while candidate.exists():
        candidate = dest_dir / f"{base}_{counter}{suffix}"
        counter += 1
    return candidate


def copy_upf_to_output(source: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = unique_destination(dest_dir, source.name)
    shutil.copy2(source, target)
    return target


def pretty_fraction(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".") if "." in f"{x:.3f}" else f"{x:.3f}"


def compatibility_warnings(pp1: PseudoInfo, pp2: PseudoInfo, prefer_full_rel: bool) -> List[str]:
    warnings: List[str] = []
    if pp1.pseudo_type == "PAW" or pp2.pseudo_type == "PAW":
        warnings.append("At least one selected pseudopotential looks like PAW.")
    if pp1.pseudo_type != "unknown" and pp2.pseudo_type != "unknown" and pp1.pseudo_type != pp2.pseudo_type:
        warnings.append(f"Pseudo type mismatch: {pp1.pseudo_type} vs {pp2.pseudo_type}.")
    if pp1.dft and pp2.dft and pp1.dft != pp2.dft:
        warnings.append(f"DFT mismatch: {pp1.dft} vs {pp2.dft}.")
    if pp1.z_valence is not None and pp2.z_valence is not None and pp1.z_valence != pp2.z_valence:
        warnings.append(f"Valence mismatch: {pp1.z_valence:g} vs {pp2.z_valence:g}.")
    if prefer_full_rel and (pp1.relativistic != "full" or pp2.relativistic != "full"):
        warnings.append("One or both selected pseudopotentials are not clearly fully relativistic.")
    return warnings


def run_virtual_v2(
    executable: str,
    pp1: Path,
    pp2: Path,
    x: float,
    outdir: Path,
    output_upf_name: str,
    label: str,
) -> Tuple[Path, str, str]:
    outdir.mkdir(parents=True, exist_ok=True)
    stdin_text = f"{pp1}\n{pp2}\n{x}\n"

    in_file = outdir / f"{safe_label(label)}_virtual_v2.in"
    stdout_file = outdir / f"{safe_label(label)}_virtual_v2.stdout"
    stderr_file = outdir / f"{safe_label(label)}_virtual_v2.stderr"
    in_file.write_text(stdin_text, encoding="utf-8")

    result = subprocess.run(
        [executable],
        input=stdin_text,
        text=True,
        cwd=str(outdir),
        capture_output=True,
        check=False,
    )

    stdout_file.write_text(result.stdout or "", encoding="utf-8")
    stderr_file.write_text(result.stderr or "", encoding="utf-8")

    if result.returncode != 0:
        raise RuntimeError(
            f"virtual_v2.x failed with return code {result.returncode}.\n"
            f"See:\n  {stdout_file}\n  {stderr_file}"
        )

    newpseudo = outdir / "NewPseudo.UPF"
    if not newpseudo.exists():
        raise RuntimeError(
            "virtual_v2.x finished but did not create NewPseudo.UPF.\n"
            f"See:\n  {stdout_file}\n  {stderr_file}"
        )

    final_path = unique_destination(outdir, output_upf_name)
    newpseudo.rename(final_path)
    return final_path, result.stdout or "", result.stderr or ""


def build_atomic_species_block(species_entries: Sequence[SpeciesEntry]) -> str:
    lines = ["ATOMIC_SPECIES"]
    for sp in species_entries:
        lines.append(f"{sp.label:<3} {sp.mass:>12.6f}  {sp.pseudo_filename}")
    return "\n".join(lines) + "\n"


def format_simple_composition(comp: Dict[str, float]) -> str:
    pieces = []
    for key in sorted(comp.keys()):
        val = comp[key]
        if abs(val - round(val)) < 1e-12:
            pieces.append(f"{key}{int(round(val))}")
        else:
            pieces.append(f"{key}{val:.6g}")
    return " ".join(pieces)


def parse_formula_against_known_labels(formula: str, known_labels: Sequence[str]) -> Dict[str, float]:
    formula = formula.strip()
    if not formula:
        return {}

    # Pair syntax: Label:amount or Label=amount, separated by spaces or commas.
    if ":" in formula or "=" in formula:
        comp: Dict[str, float] = {}
        for token in re.split(r"[\s,]+", formula):
            if not token:
                continue
            if ":" in token:
                label, amount_text = token.split(":", 1)
            elif "=" in token:
                label, amount_text = token.split("=", 1)
            else:
                raise ValueError(f"Could not parse token '{token}'. Use Label:amount syntax.")
            label = label.strip()
            if label not in known_labels:
                raise ValueError(f"Unknown label in formula: {label}")
            try:
                amount = float(amount_text)
            except ValueError as exc:
                raise ValueError(f"Invalid amount in token '{token}'") from exc
            comp[label] = comp.get(label, 0.0) + amount
        return comp

    tokens = sorted(set(known_labels), key=len, reverse=True)
    i = 0
    comp: Dict[str, float] = {}
    while i < len(formula):
        if formula[i].isspace() or formula[i] == ",":
            i += 1
            continue
        label = None
        for tok in tokens:
            if formula.startswith(tok, i):
                label = tok
                break
        if label is None:
            raise ValueError(f"Could not parse formula near: '{formula[i:]}'")
        i += len(label)
        while i < len(formula) and formula[i].isspace():
            i += 1
        m = _FLOAT_RE.match(formula, i)
        if m:
            amount = float(m.group(0))
            i = m.end()
        else:
            amount = 1.0
        comp[label] = comp.get(label, 0.0) + amount
    return comp


def expand_to_elemental_composition(
    species_comp: Dict[str, float], species_map: Dict[str, SpeciesEntry]
) -> Dict[str, float]:
    expanded: Dict[str, float] = {}
    for label, amount in species_comp.items():
        if label in species_map:
            expansion = species_map[label].expansion
        elif label in ATOMIC_WEIGHTS:
            expansion = {label: 1.0}
        else:
            raise KeyError(f"Unknown label '{label}' in compound formula.")
        for element, frac in expansion.items():
            expanded[element] = expanded.get(element, 0.0) + amount * frac
    return expanded


def mass_from_elemental_composition(comp: Dict[str, float]) -> float:
    missing = [el for el in comp if el not in ATOMIC_WEIGHTS]
    if missing:
        raise KeyError("Missing atomic weights for: " + ", ".join(sorted(missing)))
    return sum(ATOMIC_WEIGHTS[el] * amount for el, amount in comp.items())


def write_found_upf_report(all_infos: Sequence[PseudoInfo], path: Path) -> None:
    lines = []
    for info in all_infos:
        lines.append(
            "\t".join(
                [
                    info.filename,
                    info.element or "?",
                    info.pseudo_type,
                    info.relativistic,
                    info.dft or "-",
                    "-" if info.z_valence is None else f"{info.z_valence:g}",
                    info.path,
                ]
            )
        )
    path.write_text(
        "filename\telement\ttype\trelativistic\tdft\tz_valence\tpath\n" + "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def write_summary_report(
    path: Path,
    species_entries: Sequence[SpeciesEntry],
    species_formula: Dict[str, float],
    elemental_formula: Dict[str, float],
    formula_mass: Optional[float],
) -> None:
    lines: List[str] = []
    lines.append("QE interactive VCA summary")
    lines.append("=" * 60)
    lines.append("")
    lines.append("Selected species")
    lines.append("-" * 60)
    for sp in species_entries:
        lines.append(f"Label          : {sp.label}")
        lines.append(f"Kind           : {sp.kind}")
        lines.append(f"Mass (amu)     : {sp.mass:.6f}")
        lines.append(f"Pseudo file    : {sp.pseudo_filename}")
        lines.append(f"Pseudo path    : {sp.pseudo_path}")
        lines.append(f"Elemental mix  : {format_simple_composition(sp.expansion)}")
        lines.append(f"Source         : {sp.source_summary}")
        if sp.extra:
            lines.append("Extra          : " + json.dumps(sp.extra, indent=None, sort_keys=True))
        lines.append("")

    if species_formula:
        lines.append("Compound composition (species labels)")
        lines.append("-" * 60)
        lines.append(format_simple_composition(species_formula))
        lines.append("")

    if elemental_formula:
        lines.append("Expanded elemental composition")
        lines.append("-" * 60)
        lines.append(format_simple_composition(elemental_formula))
        lines.append("")

    if formula_mass is not None:
        lines.append("Formula mass")
        lines.append("-" * 60)
        lines.append(f"{formula_mass:.6f} amu")
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_pure_species(
    all_infos: Sequence[PseudoInfo],
    output_pseudo_dir: Path,
    prefer_full_rel: bool,
    cache: Dict[str, PseudoInfo],
) -> SpeciesEntry:
    print("\nAdd pure species")
    print("-" * 60)
    label = prompt_str("Species label for ATOMIC_SPECIES (example: Bi, Si, O)")
    default_element = None
    m = re.match(r"([A-Za-z]{1,2})", label)
    if m:
        guess = normalize_symbol(m.group(1))
        if guess in ATOMIC_WEIGHTS:
            default_element = guess
    element = normalize_symbol(prompt_str("Chemical element symbol", default=default_element or ""))
    if element not in ATOMIC_WEIGHTS:
        raise ValueError(f"Unknown element symbol: {element}")

    info = select_upf_interactively(all_infos, element, prefer_full_rel, cache)
    copied = copy_upf_to_output(Path(info.path), output_pseudo_dir)
    mass = ATOMIC_WEIGHTS[element]
    return SpeciesEntry(
        label=label,
        kind="pure",
        mass=mass,
        pseudo_filename=copied.name,
        pseudo_path=str(copied.resolve()),
        expansion={element: 1.0},
        source_summary=f"Selected {info.filename} for element {element}",
        extra={
            "source_upf": info.path,
            "element": element,
            "type": info.pseudo_type,
            "relativistic": info.relativistic,
            "dft": info.dft,
            "z_valence": info.z_valence,
        },
    )


def add_vca_species(
    all_infos: Sequence[PseudoInfo],
    output_pseudo_dir: Path,
    prefer_full_rel: bool,
    cache: Dict[str, PseudoInfo],
) -> SpeciesEntry:
    print("\nAdd VCA species")
    print("-" * 60)
    label = prompt_str("Label for mixed species (example: X, A, Mix1)")
    el1 = normalize_symbol(prompt_str("First element (PP1)"))
    el2 = normalize_symbol(prompt_str("Second element (PP2)"))
    if el1 not in ATOMIC_WEIGHTS or el2 not in ATOMIC_WEIGHTS:
        raise ValueError("Unknown element symbol for VCA species.")
    x = prompt_float(
        f"Fraction x for {el1} in x*PP1 + (1-x)*PP2",
        default=0.5,
        minimum=0.0,
        maximum=1.0,
    )

    print(f"\nSelect pseudopotential for {el1} (PP1)")
    pp1 = select_upf_interactively(all_infos, el1, prefer_full_rel, cache)
    print(f"\nSelect pseudopotential for {el2} (PP2)")
    pp2 = select_upf_interactively(all_infos, el2, prefer_full_rel, cache)

    warnings = compatibility_warnings(pp1, pp2, prefer_full_rel)
    if warnings:
        print("\nWarnings before running virtual_v2.x:")
        for w in warnings:
            print(f"  - {w}")
        if not prompt_yes_no("Continue anyway", default=True):
            raise RuntimeError("VCA creation cancelled by user.")

    run_now = prompt_yes_no("Run virtual_v2.x now", default=True)
    frac1 = pretty_fraction(x)
    frac2 = pretty_fraction(1.0 - x)
    default_output = f"{safe_label(label)}_{el1}{frac1}_{el2}{frac2}.UPF"

    if run_now:
        exe = locate_virtual_v2_interactively()
        if exe is None:
            raise RuntimeError("No virtual_v2.x executable given, so VCA run was skipped.")
        output_name = prompt_str("Output filename for the mixed UPF", default=default_output)
        mixed_path, _stdout, _stderr = run_virtual_v2(
            executable=exe,
            pp1=Path(pp1.path),
            pp2=Path(pp2.path),
            x=x,
            outdir=output_pseudo_dir,
            output_upf_name=output_name,
            label=label,
        )
    else:
        output_name = prompt_str(
            "Planned filename for the mixed UPF (virtual_v2.x not run)",
            default=default_output,
        )
        mixed_path = output_pseudo_dir / output_name

    mass = x * ATOMIC_WEIGHTS[el1] + (1.0 - x) * ATOMIC_WEIGHTS[el2]
    expansion: Dict[str, float] = {}
    expansion[el1] = expansion.get(el1, 0.0) + x
    expansion[el2] = expansion.get(el2, 0.0) + (1.0 - x)

    source_summary = (
        f"VCA from {pp1.filename} ({el1}) and {pp2.filename} ({el2}) with x={x:.6f}"
        + ("; virtual_v2.x run completed" if run_now else "; virtual_v2.x not run")
    )

    return SpeciesEntry(
        label=label,
        kind="vca",
        mass=mass,
        pseudo_filename=mixed_path.name,
        pseudo_path=str(mixed_path.resolve()),
        expansion=expansion,
        source_summary=source_summary,
        extra={
            "element1": el1,
            "element2": el2,
            "fraction_element1": x,
            "fraction_element2": 1.0 - x,
            "source_upf_1": pp1.path,
            "source_upf_2": pp2.path,
            "pseudo_type_1": pp1.pseudo_type,
            "pseudo_type_2": pp2.pseudo_type,
            "relativistic_1": pp1.relativistic,
            "relativistic_2": pp2.relativistic,
            "dft_1": pp1.dft,
            "dft_2": pp2.dft,
            "warnings": warnings,
            "virtual_v2_ran": run_now,
        },
    )


def main() -> int:
    print("Quantum ESPRESSO interactive VCA helper")
    print("=" * 60)
    print("This script searches UPF files, lets you choose pure/VCA species,")
    print("computes masses, and writes ATOMIC_SPECIES + summary files.\n")

    default_pseudo_dir = os.environ.get("ESPRESSO_PSEUDO", os.getcwd())
    pseudo_dir = Path(prompt_str("Pseudopotential directory to scan", default=default_pseudo_dir)).expanduser().resolve()
    if not pseudo_dir.is_dir():
        print(f"Directory not found: {pseudo_dir}")
        return 1

    outdir = Path(prompt_str("Output directory", default="qe_vca_interactive_output")).expanduser().resolve()
    output_pseudo_dir = outdir / "pseudos"
    output_pseudo_dir.mkdir(parents=True, exist_ok=True)

    print("\nScanning for UPF files...")
    upf_paths = collect_upf_files(pseudo_dir)
    if not upf_paths:
        print(f"No UPF files found under: {pseudo_dir}")
        return 1
    all_infos = [inspect_upf(p) for p in upf_paths]
    print(f"Found {len(all_infos)} UPF file(s).")

    found_report = outdir / "found_upf_files.txt"
    write_found_upf_report(all_infos, found_report)
    print(f"Wrote file list: {found_report}")

    prefer_full_rel = prompt_yes_no(
        "Prefer fully relativistic pseudopotentials when ranking candidates",
        default=True,
    )

    species_entries: List[SpeciesEntry] = []
    cache: Dict[str, PseudoInfo] = {}

    while True:
        print("\nMenu")
        print("-" * 60)
        print("1. Add pure species")
        print("2. Add VCA species")
        print("3. Finish and write reports")
        choice = input("Choose 1/2/3: ").strip()

        try:
            if choice == "1":
                species_entries.append(add_pure_species(all_infos, output_pseudo_dir, prefer_full_rel, cache))
                print(f"Added pure species: {species_entries[-1].label}")
            elif choice == "2":
                species_entries.append(add_vca_species(all_infos, output_pseudo_dir, prefer_full_rel, cache))
                print(f"Added VCA species: {species_entries[-1].label}")
            elif choice == "3":
                break
            else:
                print("Please choose 1, 2, or 3.")
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            return 130
        except Exception as exc:
            print(f"\nOperation failed: {exc}")
            if not prompt_yes_no("Return to menu", default=True):
                return 1

    if not species_entries:
        print("No species were added. Only found_upf_files.txt was written.")
        return 0

    atomic_species_text = build_atomic_species_block(species_entries)
    atomic_species_file = outdir / "atomic_species_block.txt"
    atomic_species_file.write_text(atomic_species_text, encoding="utf-8")
    print(f"\nWrote ATOMIC_SPECIES block: {atomic_species_file}")

    species_json = outdir / "selected_species.json"
    species_json.write_text(json.dumps([asdict(sp) for sp in species_entries], indent=2), encoding="utf-8")
    print(f"Wrote species metadata: {species_json}")

    species_map = {sp.label: sp for sp in species_entries}
    known_labels = list(species_map.keys()) + list(ATOMIC_WEIGHTS.keys())

    print("\nCompound formula input")
    print("-" * 60)
    print("Examples:")
    print("  BiSbTe1.5Se1.5")
    print("  Bi1 Sb1 X3")
    print("  Bi:1 Sb:1 X:3")
    formula = prompt_str("Compound formula for mass report (leave empty to skip)", default="", allow_empty=True)

    species_formula: Dict[str, float] = {}
    elemental_formula: Dict[str, float] = {}
    formula_mass: Optional[float] = None

    if formula.strip():
        try:
            species_formula = parse_formula_against_known_labels(formula, known_labels)
            elemental_formula = expand_to_elemental_composition(species_formula, species_map)
            formula_mass = mass_from_elemental_composition(elemental_formula)
            print("\nParsed compound formula successfully.")
            print(f"Species composition   : {format_simple_composition(species_formula)}")
            print(f"Elemental composition : {format_simple_composition(elemental_formula)}")
            print(f"Formula mass          : {formula_mass:.6f} amu")
        except Exception as exc:
            print(f"\nCould not parse formula: {exc}")
            print("The species and ATOMIC_SPECIES files were still written.")

    summary_file = outdir / "compound_mass_report.txt"
    write_summary_report(summary_file, species_entries, species_formula, elemental_formula, formula_mass)
    print(f"Wrote mass report: {summary_file}")

    print("\nDone.")
    print(f"Main outputs are in: {outdir}")
    print(f"  - {atomic_species_file.name}")
    print(f"  - {summary_file.name}")
    print(f"  - {species_json.name}")
    print(f"  - {found_report.name}")
    print(f"  - pseudos/")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        raise SystemExit(130)

