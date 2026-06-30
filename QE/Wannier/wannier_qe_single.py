#!/usr/bin/env python3
"""
qe_wannier_interactive_v3.py
===========================

A generalized, interactive workflow helper for Quantum ESPRESSO + Wannier90,
with an improved .win "doctor" that can:

- compare a generated seedname.win against a reference/template (e.g. Cu.win),
  and copy *missing* blocks/keywords (e.g. projections, disentanglement parameters,
  Kpoint_Path, num_iter, etc.)
- optionally override critical values like num_wann to match the template (interactive)
- validate that the k-point list in seedname.win matches mp_grid (and warn/fix)

This was added because many "standard" Wannier90 examples (like Cu) are metals and
*require* disentanglement and good projections (num_bands > num_wann), while a minimal
auto-generated .win may omit those.

Typical tutorial practice (supported here):
- NSCF: use an explicit full uniform k-point list (with weights) produced by kmesh.pl
- .win: use the same k-point list without weights (kmesh.pl ... wan / wannier)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

QE_SCRIPT_DIR = Path(__file__).resolve().parents[1]
QE_SCRIPT_DIR_CANDIDATES = [QE_SCRIPT_DIR, Path("/home/shahi/bin/QE")]
for _qe_dir in QE_SCRIPT_DIR_CANDIDATES:
    if str(_qe_dir) not in sys.path:
        sys.path.insert(0, str(_qe_dir))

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
except Exception:
    CardBlock = None  # type: ignore[assignment]
    QEGeometry = None  # type: ignore[assignment]
    geom_to_lattice_vectors = None  # type: ignore[assignment]
    geom_to_seekpath_positions_numbers = None  # type: ignore[assignment]
    parse_structure_file = None  # type: ignore[assignment]
    strip_quotes = None  # type: ignore[assignment]
    write_qe_input = None  # type: ignore[assignment]


def default_executable(env_name: str, command: str, fallback: str) -> Path:
    return Path(os.environ.get(env_name) or shutil.which(command) or fallback)


PW_DEFAULT = default_executable("PW_EXE", "pw.x", "/home/shahi/software/gnu/QE7.5/PW/src/pw.x")
PW2WAN_DEFAULT = default_executable(
    "PW2WANNIER90_EXE",
    "pw2wannier90.x",
    "/home/shahi/software/gnu/QE7.5/PP/src/pw2wannier90.x",
)
W90_DEFAULT = default_executable("W90", "wannier90.x", "/home/shahi/software/gnu/wannier90-3.1.0/wannier90.x")
POSTW90_DEFAULT = default_executable("PW90", "postw90.x", "/home/shahi/software/gnu/wannier90-3.1.0/postw90.x")
KMESH_DEFAULT = Path(
    os.environ.get("KMESH_PL")
    or "/home/shahi/software/gnu/QE7.5/external/wannier90/utility/kmesh.pl"
)


# ------------------------- CLI helpers -------------------------

def _now_tag() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def ask(prompt: str, default: Optional[str] = None) -> str:
    if default is not None and default != "":
        msg = f"{prompt} [{default}]: "
    else:
        msg = f"{prompt}: "
    try:
        ans = input(msg).strip()
    except EOFError:
        return (default or "")
    return ans if ans else (default or "")


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    d = "Y/n" if default else "y/N"
    while True:
        try:
            ans = input(f"{prompt} ({d}): ").strip().lower()
        except EOFError:
            return default
        if not ans:
            return default
        if ans in {"y", "yes"}:
            return True
        if ans in {"n", "no"}:
            return False
        print("Please answer y or n.")


def ask_choice(prompt: str, choices: Sequence[str], default: str) -> str:
    choices_l = [c.lower() for c in choices]
    default_l = default.lower()
    assert default_l in choices_l
    while True:
        try:
            ans = input(f"{prompt} ({'/'.join(choices)}) [{default}]: ").strip().lower()
        except EOFError:
            return default_l
        if not ans:
            return default_l
        if ans in choices_l:
            return ans
        print(f"Please choose one of: {', '.join(choices)}")


def split_cmd(cmd: str) -> List[str]:
    return shlex.split(cmd)


def which_hint(exe: str) -> str:
    return shutil.which(exe) or exe


def backup(path: Path) -> None:
    if not path.exists():
        return
    dst = path.with_name(path.name + f".{_now_tag()}.bak")
    path.rename(dst)
    print(f"  backed up: {path} -> {dst}")


# ------------------------- kmesh.pl integration -------------------------

def find_kmesh_pl(hint: str = "") -> Optional[Path]:
    """
    Try to locate kmesh.pl.

    hint can be:
      - absolute path to kmesh.pl
      - path to Wannier90 root (expects utility/kmesh.pl)
      - path to Wannier90 utility directory (expects kmesh.pl)
    """
    if hint:
        p = Path(hint).expanduser()
        if p.is_file():
            return p
        if p.is_dir():
            cand1 = p / "kmesh.pl"
            cand2 = p / "utility" / "kmesh.pl"
            if cand1.is_file():
                return cand1
            if cand2.is_file():
                return cand2

    w = shutil.which("kmesh.pl")
    return Path(w) if w else None


def _run_capture(cmd: Sequence[str]) -> Tuple[int, str, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return int(p.returncode), p.stdout, p.stderr


def run_kmesh(kmesh_pl: Path, nk: Tuple[int, int, int], mode: str) -> str:
    """
    mode:
      - "qe"      : QE format (with weights + header)
      - "wannier" : Wannier90 format (no weights + no header)
                   We'll try both 4th arguments: 'wannier' then 'wan'.
    """
    nk1, nk2, nk3 = nk
    if mode == "qe":
        rc, out, err = _run_capture([str(kmesh_pl), str(nk1), str(nk2), str(nk3)])
        if rc != 0:
            raise RuntimeError(err.strip() or f"kmesh.pl failed with code {rc}")
        return out

    if mode == "wannier":
        for arg4 in ("wannier", "wan"):
            rc, out, err = _run_capture([str(kmesh_pl), str(nk1), str(nk2), str(nk3), arg4])
            if rc == 0 and out.strip():
                return out
        raise RuntimeError("kmesh.pl (wannier/wan) failed to produce output")

    raise ValueError("mode must be 'qe' or 'wannier'")


def patch_qe_nscf_kpoints(nscf_in: Path, kmesh_qe_text: str, out_path: Path) -> None:
    """
    Create a patched NSCF input with an explicit k-point list.

    - If K_POINTS automatic is found, replace that card (and the next line) with kmesh.pl output.
    - If no K_POINTS is found, append kmesh.pl output to the end.
    - Otherwise (K_POINTS present but not 'automatic'), do not modify and just copy input.
    """
    lines = nscf_in.read_text(errors="ignore").splitlines()

    idx = next((i for i, l in enumerate(lines) if l.strip().lower().startswith("k_points")), None)

    if idx is None:
        new_lines = lines + [""] + kmesh_qe_text.strip().splitlines()
        out_path.write_text("\n".join(new_lines) + "\n")
        return

    kp_line = lines[idx].strip().lower()
    if "automatic" in kp_line:
        head = lines[:idx]
        tail_start = min(idx + 2, len(lines))
        tail = lines[tail_start:]
        new_lines = head + kmesh_qe_text.strip().splitlines() + tail
        out_path.write_text("\n".join(new_lines) + "\n")
        return

    out_path.write_text("\n".join(lines) + "\n")


# ------------------------- .win parsing / merging / validation -------------------------

BEGIN_RE = re.compile(r"(?i)^\s*begin\s+(.+?)\s*$")
END_RE = re.compile(r"(?i)^\s*end\s+(.+?)\s*$")
KEY_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*([:=])\s*(.*)$")


def _norm_block_name(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip().lower())


def split_blocks(lines: List[str]) -> dict[str, tuple[int, int]]:
    stack: List[tuple[str, int]] = []
    blocks: dict[str, tuple[int, int]] = {}
    for i, l in enumerate(lines):
        m = BEGIN_RE.match(l)
        if m:
            stack.append((_norm_block_name(m.group(1)), i))
            continue
        m = END_RE.match(l)
        if m and stack:
            bname, bi = stack.pop()
            blocks[bname] = (bi, i)
    return blocks


def extract_block(lines: List[str], block_name: str) -> Optional[List[str]]:
    bn = _norm_block_name(block_name)
    blocks = split_blocks(lines)
    if bn not in blocks:
        return None
    bi, ei = blocks[bn]
    return lines[bi:ei + 1]


def iter_outside_blocks(lines: List[str]):
    in_block = False
    for i, l in enumerate(lines):
        if BEGIN_RE.match(l):
            in_block = True
        if not in_block:
            yield i, l
        if END_RE.match(l):
            in_block = False


def get_key_value(lines: List[str], key: str) -> Optional[str]:
    k = key.lower()
    for _, l in iter_outside_blocks(lines):
        m = KEY_RE.match(l.strip())
        if m and m.group(1).lower() == k:
            return m.group(3).strip()
    return None


def replace_key(lines: List[str], key: str, new_line: str) -> bool:
    k = key.lower()
    for i, l in iter_outside_blocks(lines):
        m = KEY_RE.match(l.strip())
        if m and m.group(1).lower() == k:
            lines[i] = new_line
            return True
    return False


def ensure_key(lines: List[str], key: str, new_line: str, after_keys: Optional[List[str]] = None) -> None:
    if replace_key(lines, key, new_line):
        return
    insert_at = 0
    if after_keys:
        last = -1
        for ak in after_keys:
            for i, l in iter_outside_blocks(lines):
                m = KEY_RE.match(l.strip())
                if m and m.group(1).lower() == ak.lower():
                    last = max(last, i)
        if last != -1:
            insert_at = last + 1

    # skip initial comments/blank
    while insert_at < len(lines) and (not lines[insert_at].strip() or lines[insert_at].lstrip().startswith(("!", "#", ";"))):
        insert_at += 1
    lines.insert(insert_at, new_line)


def remove_key(lines: List[str], key: str) -> int:
    k = key.lower()
    idxs: List[int] = []
    for i, l in iter_outside_blocks(lines):
        m = KEY_RE.match(l.strip())
        if m and m.group(1).lower() == k:
            idxs.append(i)
    for i in reversed(idxs):
        lines.pop(i)
    return len(idxs)


def insert_block_after(lines: List[str], block_lines: List[str], after_block: Optional[str] = None, after_keys: Optional[List[str]] = None) -> None:
    insert_at = len(lines)
    if after_block:
        blocks = split_blocks(lines)
        ab = _norm_block_name(after_block)
        if ab in blocks:
            _, ei = blocks[ab]
            insert_at = ei + 1
    elif after_keys:
        last = -1
        for ak in after_keys:
            for i, l in iter_outside_blocks(lines):
                m = KEY_RE.match(l.strip())
                if m and m.group(1).lower() == ak.lower():
                    last = max(last, i)
        if last != -1:
            insert_at = last + 1

    if insert_at > 0 and lines[insert_at - 1].strip():
        lines.insert(insert_at, "")
        insert_at += 1

    for j, bl in enumerate(block_lines):
        lines.insert(insert_at + j, bl)

    end_at = insert_at + len(block_lines)
    if end_at < len(lines) and lines[end_at].strip():
        lines.insert(end_at, "")


def parse_mp_grid(lines: List[str]) -> Optional[Tuple[int, int, int]]:
    v = get_key_value(lines, "mp_grid")
    if v is None:
        return None
    # accept "4 4 4" or "4,4,4" etc
    parts = re.split(r"[,\s]+", v.strip())
    nums = []
    for p in parts:
        if not p:
            continue
        if p.isdigit() or re.match(r"^[+-]?\d+$", p):
            nums.append(int(p))
        if len(nums) >= 3:
            break
    if len(nums) != 3:
        return None
    return nums[0], nums[1], nums[2]


def extract_kpoints(lines: List[str]) -> Optional[List[Tuple[float, float, float]]]:
    blk = extract_block(lines, "kpoints")
    if blk is None:
        return None
    pts: List[Tuple[float, float, float]] = []
    for l in blk[1:-1]:
        s = l.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) < 3:
            continue
        try:
            pts.append((float(parts[0]), float(parts[1]), float(parts[2])))
        except ValueError:
            pass
    return pts


def validate_win_kpoints(win_text: str) -> List[str]:
    """Return list of warnings/errors about mp_grid / kpoints consistency."""
    lines = win_text.splitlines()
    msgs: List[str] = []
    mp = parse_mp_grid(lines)
    kp = extract_kpoints(lines)
    if mp is None:
        msgs.append("Missing mp_grid in .win")
        return msgs
    nk = mp[0] * mp[1] * mp[2]
    if kp is None:
        msgs.append("Missing begin/end kpoints block in .win")
        return msgs
    if len(kp) != nk:
        msgs.append(f"kpoints count mismatch: mp_grid implies {nk} points, but kpoints block has {len(kp)}")
    # duplicates (rounded)
    rounded = [tuple(round(x, 8) for x in p) for p in kp]
    if len(set(rounded)) != len(rounded):
        msgs.append("Duplicate k-points found in kpoints block (possible formatting/rounding issue)")
    return msgs


def report_template_differences(generated_text: str, template_text: str) -> str:
    gen_lines = generated_text.splitlines()
    tmpl_lines = template_text.splitlines()
    gen_blocks = split_blocks(gen_lines)
    tmpl_blocks = split_blocks(tmpl_lines)

    important_blocks = ["projections", "kpoint_path", "unit_cell_cart", "atoms_frac", "kpoints"]
    important_keys = ["num_bands", "num_wann", "num_iter",
                      "dis_win_min", "dis_win_max", "dis_froz_min", "dis_froz_max",
                      "dis_num_iter", "dis_mix_ratio",
                      "auto_projections"]

    lines_out: List[str] = []
    lines_out.append("Template comparison summary:")
    lines_out.append("")

    for b in important_blocks:
        bn = _norm_block_name(b)
        if bn in tmpl_blocks and bn not in gen_blocks:
            lines_out.append(f"  - Missing block in generated: {b} (present in template)")
    for k in important_keys:
        tv = get_key_value(tmpl_lines, k)
        gv = get_key_value(gen_lines, k)
        if tv is not None and gv is None:
            lines_out.append(f"  - Missing keyword in generated: {k} (template has '{tv}')")
        if tv is not None and gv is not None and tv.strip() != gv.strip() and k in {"num_wann", "num_bands"}:
            lines_out.append(f"  - Different value: {k} generated='{gv}' template='{tv}'")

    if len(lines_out) <= 2:
        lines_out.append("  (No differences found for the checked items.)")
    return "\n".join(lines_out)


def merge_missing_from_template_interactive(
    generated_text: str,
    template_text: str,
) -> str:
    """
    Merge *missing* useful parts from template into generated .win, interactively.

    - If template has 'begin projections' and generated does not, offer to copy it.
      If we copy projections, offer to remove auto_projections from generated to avoid conflicts.
    - If template has Kpoint_Path and generated does not, offer to copy it.
    - Copy missing disentanglement parameters and num_iter.
    - If num_wann differs from template, offer to override.
    """
    gen_lines = generated_text.splitlines()
    tmpl_lines = template_text.splitlines()

    gen_blocks = split_blocks(gen_lines)
    tmpl_blocks = split_blocks(tmpl_lines)

    def has_block(lines: List[str], name: str) -> bool:
        return _norm_block_name(name) in split_blocks(lines)

    # Override num_wann if template differs
    t_num_wann = get_key_value(tmpl_lines, "num_wann")
    g_num_wann = get_key_value(gen_lines, "num_wann")
    if t_num_wann and g_num_wann and t_num_wann.strip() != g_num_wann.strip():
        if ask_yes_no(f"Template has num_wann={t_num_wann}, generated has num_wann={g_num_wann}. Override to template?", default=True):
            replace_key(gen_lines, "num_wann", f"num_wann = {t_num_wann}")

    # Ensure num_iter / disentanglement parameters (if missing)
    for k in ["num_iter", "dis_win_min", "dis_win_max", "dis_froz_min", "dis_froz_max", "dis_num_iter", "dis_mix_ratio"]:
        if get_key_value(gen_lines, k) is None:
            tv = get_key_value(tmpl_lines, k)
            if tv is not None:
                if ask_yes_no(f"Template has '{k} = {tv}'. Add it to generated?", default=True):
                    ensure_key(gen_lines, k, f"{k} = {tv}", after_keys=["num_wann", "num_bands"])

    # Copy Kpoint_Path block if missing
    if has_block(tmpl_lines, "kpoint_path") and not has_block(gen_lines, "kpoint_path"):
        if ask_yes_no("Template contains Begin/End Kpoint_Path (used for bandstructure plotting). Copy it?", default=True):
            blk = extract_block(tmpl_lines, "kpoint_path")
            if blk:
                insert_block_after(gen_lines, blk, after_block="atoms_frac")

    # Copy projections block if missing
    copied_projections = False
    if has_block(tmpl_lines, "projections") and not has_block(gen_lines, "projections"):
        if ask_yes_no("Template contains an explicit projections block. Copy it (recommended for metals)?", default=True):
            blk = extract_block(tmpl_lines, "projections")
            if blk:
                insert_block_after(gen_lines, blk, after_block="atoms_frac")
                copied_projections = True

    # If projections exist, prefer them over auto_projections to avoid ambiguity
    if has_block(gen_lines, "projections"):
        if get_key_value(gen_lines, "auto_projections") is not None:
            if ask_yes_no("Generated file has auto_projections but we also have explicit projections. Remove auto_projections?", default=True):
                remove_key(gen_lines, "auto_projections")

    # Done
    return "\n".join(gen_lines) + "\n"


# ------------------------- workflow runner (optional) -------------------------

def run_and_log(cmd: Sequence[str], stdin_file: Optional[Path], log_file: Path) -> int:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as fout:
        if stdin_file is None:
            p = subprocess.run(cmd, stdout=fout, stderr=subprocess.STDOUT)
        else:
            with stdin_file.open("r") as fin:
                p = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=subprocess.STDOUT)
    return int(p.returncode)


def file_contains_any(path: Path, needles: Iterable[str]) -> bool:
    if not path.exists():
        return False
    txt = path.read_text(errors="ignore")
    return any(n in txt for n in needles)


@dataclass
class Step:
    name: str
    cmd: List[str]
    stdin_file: Optional[Path]
    log_file: Path
    outputs_to_backup: List[Path]
    success: Callable[[], bool]


def build_cmd(mpi_prefix: List[str], exe_cmd: List[str], use_mpi: bool) -> List[str]:
    return (mpi_prefix + exe_cmd) if (use_mpi and mpi_prefix) else exe_cmd


# ------------------------- NanoLabo/QE folder preparation -------------------------

def _qe_helpers_available() -> bool:
    return all(
        x is not None
        for x in (CardBlock, QEGeometry, parse_structure_file, strip_quotes, write_qe_input)
    )


def qe_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


def parse_mesh_token(text: str) -> Tuple[int, int, int]:
    parts = text.lower().replace("x", " ").replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError(f"expected mesh like 6x2x2, got: {text}")
    vals = tuple(int(x) for x in parts)
    if any(v <= 0 for v in vals):
        raise ValueError(f"invalid mesh: {text}")
    return vals  # type: ignore[return-value]


def mesh_text(mesh: Tuple[int, int, int]) -> str:
    return f"{mesh[0]} {mesh[1]} {mesh[2]}"


def projection_orbital_count(spec: str) -> int:
    lower = spec.strip().lower()
    count = 0
    aliases = {"s": 1, "p": 3, "d": 5, "f": 7}
    for orb, n in aliases.items():
        if re.search(rf"(^|[,:;=\s]){orb}($|[,:;\s])", lower):
            count += n
    for match in re.finditer(r"l\s*=\s*([0-9]+)", lower):
        lval = int(match.group(1))
        count += 2 * lval + 1
    return count


def projection_num_wann(geom, projections: str, soc: bool) -> Optional[int]:
    counts: dict[str, int] = {}
    pos = geom.get_card("ATOMIC_POSITIONS")
    if not pos:
        return None
    for line in pos.lines:
        parts = line.split()
        if len(parts) >= 4:
            sym = re.sub(r"\d+$", "", parts[0]).capitalize()
            counts[sym] = counts.get(sym, 0) + 1
    total = 0
    for item in projections.split(";"):
        item = item.strip()
        if not item or ":" not in item:
            continue
        sym_raw, spec = item.split(":", 1)
        sym = re.sub(r"\d+$", "", sym_raw.strip()).capitalize()
        n_orb = projection_orbital_count(spec)
        if n_orb <= 0:
            return None
        total += counts.get(sym, 0) * n_orb
    if total <= 0:
        return None
    return total * (2 if soc else 1)


def bool_from_qe(value: Optional[str]) -> bool:
    if value is None:
        return False
    return str(value).strip().strip("'\"").lower() in {".true.", "true", "t", "1", "yes", "y"}


def normalize_qe_path(path_value: str, base: Path) -> str:
    raw = str(path_value).strip()
    if strip_quotes is not None:
        raw = strip_quotes(raw)
    raw = raw.replace("\\", "/")
    # NanoLabo Windows pseudo paths are not useful on Linux. Keep absolute Unix paths,
    # otherwise resolve relative to the source folder.
    if re.match(r"^[A-Za-z]:/", raw):
        return raw
    p = Path(raw).expanduser()
    if p.is_absolute():
        return str(p)
    return str((base / p).resolve())


def choose_qe_input(source: Path) -> Path:
    preferred = [
        "espresso.scf.in",
        "espresso.in",
        "pw.scf.in",
        "scf.in",
        "pw.in",
    ]
    for name in preferred:
        p = source / name
        if p.is_file():
            return p
    matches = sorted(source.glob("*.in"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No QE input file found in {source}")


def choose_scf_kpoints_input(source: Path, fallback: Path) -> Path:
    for name in ("espresso.scf.in", "pw.scf.in", "scf.in"):
        p = source / name
        if p.is_file():
            return p
    return fallback


def get_namelist_value(geom, namelist: str, key: str, default: str = "") -> str:
    vals = {k.lower(): v for k, v in geom.namelists.get(namelist.upper(), {}).items()}
    return vals.get(key.lower(), default)


def set_namelist_value(namelist: dict[str, str], key: str, value: str) -> None:
    # Use lower-case keys for generated files; write_qe_input prints them safely.
    namelist[key.lower()] = value


def clean_system_for_mode(system: dict[str, str], soc: bool, calculation: str, nbnd: Optional[int]) -> dict[str, str]:
    out = {k.lower(): v for k, v in system.items()}
    if nbnd is not None:
        out["nbnd"] = str(nbnd)
    if soc:
        out["noncolin"] = ".true."
        out["lspinorb"] = ".true."
    else:
        out.pop("noncolin", None)
        out.pop("lspinorb", None)
        out.pop("starting_spin_angle", None)
    if calculation == "nscf":
        out["nosym"] = ".true."
        out["noinv"] = ".true."
    return out


def extract_card(geom, name: str):
    card = geom.get_card(name)
    if card is None:
        return None
    return CardBlock(card.header, list(card.lines))  # type: ignore[operator]


def extract_kpoints_card(path: Path):
    if parse_structure_file is None:
        return None
    try:
        geom = parse_structure_file(path)  # type: ignore[operator]
    except Exception:
        return None
    return extract_card(geom, "K_POINTS")


def pseudo_dir_for_generated(source: Path, geom) -> Path:
    control = {k.lower(): v for k, v in geom.namelists.get("CONTROL", {}).items()}
    raw = control.get("pseudo_dir", "")
    pdir = Path(normalize_qe_path(raw, source)) if raw else Path("")
    pseudos = [pseudo for _sym, _mass, pseudo in geom.atomic_species()]
    if pdir and pdir.is_dir() and all((pdir / p).exists() for p in pseudos):
        return pdir
    save_dirs = sorted(source.glob("tmpdir/*.save")) + sorted(source.glob("tmp/*.save")) + sorted(source.glob("*.save"))
    for save in save_dirs:
        if all((save / p).exists() for p in pseudos):
            return save.resolve()
    return pdir if pdir else source.resolve()


def copy_pseudos_if_possible(source_pseudo_dir: Path, dest_pseudo_dir: Path, geom) -> Path:
    dest_pseudo_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for _sym, _mass, pseudo in geom.atomic_species():
        src = source_pseudo_dir / pseudo
        dst = dest_pseudo_dir / pseudo
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
            copied += 1
    return dest_pseudo_dir if copied or any(dest_pseudo_dir.iterdir()) else source_pseudo_dir


def detect_soc_from_geom(geom) -> bool:
    system = {k.lower(): v for k, v in geom.namelists.get("SYSTEM", {}).items()}
    return bool_from_qe(system.get("noncolin")) and bool_from_qe(system.get("lspinorb"))


def completed_scf_log_exists(source: Path) -> bool:
    for pat in ("*.log.scf", "*scf*.out", "*scf*.log"):
        for p in source.glob(pat):
            if p.is_file() and "JOB DONE" in p.read_text(errors="ignore"):
                return True
    return False


def find_existing_save_dir(source: Path, geom) -> Optional[Tuple[str, Path]]:
    control = {k.lower(): v for k, v in geom.namelists.get("CONTROL", {}).items()}
    raw_prefix = control.get("prefix", "espresso")
    prefix = strip_quotes(raw_prefix) if strip_quotes is not None else str(raw_prefix).strip("'\"")
    raw_outdir = control.get("outdir", "./tmpdir")
    outdir = normalize_qe_path(raw_outdir, source)
    candidates = [
        Path(outdir) / f"{prefix}.save",
        source / "tmpdir" / f"{prefix}.save",
        source / "tmp" / f"{prefix}.save",
        source / f"{prefix}.save",
    ]
    for save in candidates:
        if (save / "data-file-schema.xml").is_file() and (save / "charge-density.dat").is_file():
            return prefix, save.resolve()
    matches = sorted(source.glob("tmpdir/*.save")) + sorted(source.glob("tmp/*.save")) + sorted(source.glob("*.save"))
    for save in matches:
        if (save / "data-file-schema.xml").is_file() and (save / "charge-density.dat").is_file():
            return save.name[:-5], save.resolve()
    return None


def ensure_save_symlink(save_source: Path, out_root: Path, prefix: str) -> Path:
    tmp = out_root / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    link = tmp / f"{prefix}.save"
    if link.exists() or link.is_symlink():
        if link.is_symlink() and link.resolve() == save_source.resolve():
            return link
        if (link / "data-file-schema.xml").is_file() and (link / "charge-density.dat").is_file():
            return link
        raise RuntimeError(f"Refusing to replace existing incomplete save path: {link}")
    link.symlink_to(save_source, target_is_directory=True)
    return link


def detect_fermi_from_outputs(source: Path) -> Optional[float]:
    pats = ["*.log.scf", "*scf*.out", "*scf*.log", "*.out"]
    seen: set[Path] = set()
    for pat in pats:
        for p in sorted(source.glob(pat)):
            if p in seen or not p.is_file():
                continue
            seen.add(p)
            ef = detect_fermi_energy_simple(p)
            if ef is not None:
                return ef
    return None


def detect_fermi_energy_simple(path: Path) -> Optional[float]:
    for line in path.read_text(errors="ignore").splitlines():
        m = re.search(r"the\s+Fermi\s+energy\s+is\s+([-+0-9.EeDd]+)\s*ev", line, re.I)
        if m:
            return float(m.group(1).replace("D", "E").replace("d", "e"))
    return None


def kmesh_card_for_qe(kmesh_pl: Path, mesh: Tuple[int, int, int]):
    txt = run_kmesh(kmesh_pl, mesh, "qe")
    lines = [line.rstrip() for line in txt.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("kmesh.pl did not return a QE K_POINTS card")
    return CardBlock(lines[0], lines[1:])  # type: ignore[operator]


def kmesh_lines_for_win(kmesh_pl: Path, mesh: Tuple[int, int, int]) -> List[str]:
    return [line.rstrip() for line in run_kmesh(kmesh_pl, mesh, "wannier").splitlines() if line.strip()]


def write_generated_wannier_win(
    path: Path,
    geom,
    *,
    seed: str,
    soc: bool,
    mesh: Tuple[int, int, int],
    kmesh_lines: List[str],
    num_wann: int,
    num_bands: Optional[int],
    projections: str,
    dis_win: Tuple[float, float],
    dis_froz: Tuple[float, float],
    dos_range: Tuple[float, float],
    dos_kmesh: Tuple[int, int, int],
    fermi: Optional[float],
    kpath_source: Optional[Path],
) -> None:
    lattice = geom_to_lattice_vectors(geom) if geom_to_lattice_vectors is not None else []
    positions: List[Tuple[str, float, float, float]] = []
    if geom_to_seekpath_positions_numbers is not None and lattice:
        frac, _numbers = geom_to_seekpath_positions_numbers(geom, lattice=lattice)
        pos_card = geom.get_card("ATOMIC_POSITIONS")
        symbols = []
        if pos_card:
            for line in pos_card.lines:
                parts = line.split()
                if len(parts) >= 4:
                    symbols.append(re.sub(r"\d+$", "", parts[0]).capitalize())
        positions = [(sym, xyz[0], xyz[1], xyz[2]) for sym, xyz in zip(symbols, frac)]

    lines = [
        f"num_wann = {num_wann}",
    ]
    if num_bands is not None:
        lines.append(f"num_bands = {num_bands}")
    lines.extend(
        [
            "num_iter = 400",
            "dis_num_iter = 500",
            "dis_mix_ratio = 0.5",
            f"dis_win_min = {dis_win[0]:g}",
            f"dis_win_max = {dis_win[1]:g}",
            f"dis_froz_min = {dis_froz[0]:g}",
            f"dis_froz_max = {dis_froz[1]:g}",
            "guiding_centres = true",
            f"mp_grid = {mesh_text(mesh)}",
            "bands_plot = true",
            "bands_num_points = 120",
            "bands_plot_format = gnuplot",
            "dos = true",
            f"dos_energy_min = {dos_range[0]:g}",
            f"dos_energy_max = {dos_range[1]:g}",
            "dos_energy_step = 0.01",
            f"dos_kmesh = {mesh_text(dos_kmesh)}",
            "dos_adpt_smr = true",
            "kpath = true",
            "kpath_task = bands",
            "kpath_num_points = 120",
        ]
    )
    if fermi is not None:
        lines.append(f"fermi_energy = {fermi:.8f}")
    if soc:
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

    lines.extend(["", "begin kpoint_path"])
    # ZrTe5/NanoLabo orthorhombic path, used when no explicit template is supplied.
    lines.extend(
        [
            "G 0.000000 0.000000 0.000000 X 0.500000 0.000000 0.000000",
            "X 0.500000 0.000000 0.000000 S 0.500000 0.000000 0.500000",
            "S 0.500000 0.000000 0.500000 Y 0.000000 0.000000 0.500000",
            "Y 0.000000 0.000000 0.500000 G 0.000000 0.000000 0.000000",
            "G 0.000000 0.000000 0.000000 Z 0.000000 0.500000 0.000000",
            "Z 0.000000 0.500000 0.000000 U 0.500000 0.500000 0.000000",
            "U 0.500000 0.500000 0.000000 R 0.500000 0.500000 0.500000",
            "R 0.500000 0.500000 0.500000 T 0.000000 0.500000 0.500000",
            "T 0.000000 0.500000 0.500000 Z 0.000000 0.500000 0.000000",
            "Y 0.000000 0.000000 0.500000 T 0.000000 0.500000 0.500000",
            "U 0.500000 0.500000 0.000000 X 0.500000 0.000000 0.000000",
            "S 0.500000 0.000000 0.500000 R 0.500000 0.500000 0.500000",
        ]
    )
    lines.append("end kpoint_path")

    lines.extend(["", "begin projections"])
    for item in projections.split(";"):
        item = item.strip()
        if item:
            lines.append(item)
    lines.extend(["end projections", "", "begin kpoints"])
    lines.extend(kmesh_lines)
    lines.append("end kpoints")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_generated_pw2wan(path: Path, *, prefix: str, outdir: str, seed: str, soc: bool, write_spn: bool) -> None:
    extra = "  write_spn = .true.\n" if (soc and write_spn) else ""
    path.write_text(
        f"""&INPUTPP
  outdir = {qe_quote(outdir)}
  prefix = {qe_quote(prefix)}
  seedname = {qe_quote(seed)}
  spin_component = 'none'
  wan_mode = 'standalone'
  write_mmn = .true.
  write_amn = .true.
  write_unk = .false.
{extra}/
""",
        encoding="utf-8",
    )


def write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | 0o755)


def prepare_from_qe_folder(args: argparse.Namespace) -> int:
    if not _qe_helpers_available():
        print("ERROR: cannot import QE.py helper functions; cannot prepare QE/Wannier folder.", file=sys.stderr)
        return 2

    source = Path(args.prepare_from_qe).expanduser().resolve()
    if not source.is_dir():
        print(f"ERROR: source QE folder not found: {source}", file=sys.stderr)
        return 2
    base_in = Path(args.qe_input).expanduser().resolve() if args.qe_input else choose_qe_input(source)
    scf_k_in = Path(args.scf_kpoints_input).expanduser().resolve() if args.scf_kpoints_input else choose_scf_kpoints_input(source, base_in)
    geom = parse_structure_file(base_in)  # type: ignore[operator]
    source_soc = detect_soc_from_geom(geom)
    if args.soc == "auto":
        soc = source_soc
    elif args.soc == "on":
        soc = True
    else:
        soc = False

    mode = "soc" if soc else "nosoc"
    seed = args.seed or f"wannier90_{mode}"
    out_root = Path(args.outdir).expanduser().resolve() if args.outdir else source / "wannier"
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "tmp").mkdir(exist_ok=True)

    control0 = {k.lower(): v for k, v in geom.namelists.get("CONTROL", {}).items()}
    system0 = {k.lower(): v for k, v in geom.namelists.get("SYSTEM", {}).items()}
    electrons0 = {k.lower(): v for k, v in geom.namelists.get("ELECTRONS", {}).items()}
    existing_save = find_existing_save_dir(source, geom) if args.reuse_scf != "off" else None
    reuse_existing_scf = bool(existing_save and completed_scf_log_exists(source) and (args.reuse_scf in {"auto", "symlink", "direct"}))
    direct_reuse_scf = False
    reused_save_dir: Optional[Path] = None
    if reuse_existing_scf and existing_save is not None:
        source_prefix, source_save = existing_save
        prefix = args.prefix or source_prefix
        reused_save_dir = source_save
        if args.reuse_scf == "direct":
            direct_reuse_scf = True
        else:
            ensure_save_symlink(source_save, out_root, prefix)
    else:
        prefix = args.prefix or f"{seed}"
    if direct_reuse_scf and reused_save_dir is not None:
        # Some NanoLabo/QE saves contain relative metadata that is only
        # readable when pw.x is launched from the original parent folder.
        # NSCF therefore runs from source with this outdir; pw2wannier90 still
        # runs from the generated wannier/ folder and uses pw2wan_outdir.
        outdir_rel = ".\\tmpdir"
        pw2wan_outdir = os.path.relpath(reused_save_dir.parent, out_root)
    else:
        outdir_rel = "./tmp"
        pw2wan_outdir = outdir_rel
    pseudo_source = pseudo_dir_for_generated(source, geom)
    pseudo_dir = copy_pseudos_if_possible(pseudo_source, out_root / "pseudo", geom)

    num_bands = args.num_bands
    if num_bands is None:
        raw_nbnd = system0.get("nbnd")
        if raw_nbnd:
            try:
                num_bands = int(float(strip_quotes(raw_nbnd)))  # type: ignore[operator]
            except Exception:
                num_bands = None

    scf_mesh = parse_mesh_token(args.scf_mesh) if args.scf_mesh else None
    wannier_mesh = parse_mesh_token(args.wannier_mesh)
    dos_kmesh = parse_mesh_token(args.dos_kmesh)
    dis_win = tuple(float(x) for x in args.dis_win.replace(",", " ").split())  # type: ignore[assignment]
    dis_froz = tuple(float(x) for x in args.dis_froz.replace(",", " ").split())  # type: ignore[assignment]
    dos_range = tuple(float(x) for x in args.dos_range.replace(",", " ").split())  # type: ignore[assignment]
    if len(dis_win) != 2 or len(dis_froz) != 2 or len(dos_range) != 2:
        raise ValueError("dis-win, dis-froz, and dos-range must each contain two numbers")
    kmesh_pl = find_kmesh_pl(args.kmesh_pl or str(KMESH_DEFAULT))
    if kmesh_pl is None:
        print("ERROR: kmesh.pl not found. Pass --kmesh-pl /path/to/kmesh.pl", file=sys.stderr)
        return 2

    scf_kcard = None
    if scf_mesh is not None:
        scf_kcard = CardBlock("K_POINTS {automatic}", [f" {mesh_text(scf_mesh)} 0 0 0"])  # type: ignore[operator]
    else:
        scf_kcard = extract_kpoints_card(scf_k_in)
    if scf_kcard is None or "tpiba_b" in scf_kcard.header.lower() or "crystal_b" in scf_kcard.header.lower():
        scf_kcard = CardBlock("K_POINTS {automatic}", [" 6 2 2 0 0 0"])  # type: ignore[operator]

    cards = []
    for name in ("ATOMIC_SPECIES", "ATOMIC_POSITIONS", "CELL_PARAMETERS"):
        c = extract_card(geom, name)
        if c is not None:
            cards.append(c)

    scf_control = {
        "calculation": qe_quote("scf"),
        "prefix": qe_quote(prefix),
        "outdir": qe_quote(outdir_rel),
        "pseudo_dir": qe_quote("./pseudo" if pseudo_dir == out_root / "pseudo" else str(pseudo_dir)),
        "verbosity": qe_quote("high"),
    }
    if "max_seconds" in control0:
        scf_control["max_seconds"] = control0["max_seconds"]
    scf_system = clean_system_for_mode(system0, soc, "scf", num_bands)
    scf_electrons = dict(electrons0)
    scf_electrons.setdefault("conv_thr", "1.0d-8")
    scf_electrons.setdefault("electron_maxstep", "200")
    if args.scf_conv_thr:
        scf_electrons["conv_thr"] = args.scf_conv_thr
    if not reuse_existing_scf:
        scf_electrons["startingpot"] = qe_quote("atomic")
        scf_electrons.setdefault("startingwfc", qe_quote("atomic+random"))

    nscf_control = dict(scf_control)
    nscf_control["calculation"] = qe_quote("nscf")
    if direct_reuse_scf:
        nscf_control["pseudo_dir"] = qe_quote(pseudo_dir)
    nscf_system = clean_system_for_mode(system0, soc, "nscf", num_bands)
    nscf_electrons = dict(scf_electrons)
    nscf_electrons["startingpot"] = qe_quote("file")

    write_qe_input(out_root / "pw.scf.in", [("CONTROL", scf_control), ("SYSTEM", scf_system), ("ELECTRONS", scf_electrons)], cards + [scf_kcard])  # type: ignore[operator]
    write_qe_input(out_root / "pw.nscf.in", [("CONTROL", nscf_control), ("SYSTEM", nscf_system), ("ELECTRONS", nscf_electrons)], cards + [kmesh_card_for_qe(kmesh_pl, wannier_mesh)])  # type: ignore[operator]

    fermi = args.fermi if args.fermi is not None else detect_fermi_from_outputs(source)

    # 2026-05-20: by default interpret dis_win / dis_froz as E_F-relative.
    # Old absolute-eV default ("-2 +2" / "-10 +10") put the frozen window
    # entirely below E_F for ZrTe5 (E_F ~ 6.95 eV) → 0.3 eV MAE in interpolated bands.
    if not args.abs_windows:
        if fermi is None:
            print(
                "ERROR: --dis-win / --dis-froz are interpreted as relative to E_F by default,\n"
                "       but no Fermi energy could be detected from the source folder.\n"
                "       Pass --fermi <eV> or --abs-windows to retain legacy absolute semantics.",
                file=sys.stderr,
            )
            return 2
        dis_win  = (fermi + dis_win[0],  fermi + dis_win[1])
        dis_froz = (fermi + dis_froz[0], fermi + dis_froz[1])
        print(f"INFO: E_F-relative windows applied (E_F = {fermi:.4f} eV)")
        print(f"      dis_win  = [{dis_win[0]:.4f}, {dis_win[1]:.4f}] eV")
        print(f"      dis_froz = [{dis_froz[0]:.4f}, {dis_froz[1]:.4f}] eV")

    generated_num_wann = args.num_wann
    projection_wann = projection_num_wann(geom, args.projections, soc)
    if projection_wann is not None and projection_wann > generated_num_wann:
        print(
            f"WARNING: requested num_wann={generated_num_wann} is smaller than "
            f"the {projection_wann} functions implied by projections '{args.projections}' "
            f"with spinors={soc}; using num_wann={projection_wann}."
        )
        generated_num_wann = projection_wann
    if num_bands is not None and generated_num_wann > num_bands:
        print(
            f"ERROR: num_wann={generated_num_wann} exceeds num_bands={num_bands}. "
            "Increase --num-bands or reduce projections.",
            file=sys.stderr,
        )
        return 2

    write_generated_wannier_win(
        out_root / f"{seed}.win",
        geom,
        seed=seed,
        soc=soc,
        mesh=wannier_mesh,
        kmesh_lines=kmesh_lines_for_win(kmesh_pl, wannier_mesh),
        num_wann=generated_num_wann,
        num_bands=num_bands,
        projections=args.projections,
        dis_win=dis_win,  # type: ignore[arg-type]
        dis_froz=dis_froz,  # type: ignore[arg-type]
        dos_range=dos_range,  # type: ignore[arg-type]
        dos_kmesh=dos_kmesh,
        fermi=fermi,
        kpath_source=source / ".qe.kpath",
    )
    write_generated_pw2wan(
        out_root / "pw2wan.in",
        prefix=prefix,
        outdir=pw2wan_outdir,
        seed=seed,
        soc=soc,
        write_spn=args.write_spn,
    )

    write_executable(
        out_root / "run_scf.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
PW="${{PW_EXE:-{PW_DEFAULT}}}"
if [[ -n "${{QE_LAUNCH:-}}" ]]; then
  ${{QE_LAUNCH}} "$PW" -in pw.scf.in > pw.scf.out 2>&1
else
  "$PW" -in pw.scf.in > pw.scf.out 2>&1
fi
""",
    )
    if direct_reuse_scf:
        nscf_script = f"""#!/usr/bin/env bash
set -euo pipefail
WANNIER_DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
SOURCE_DIR="{source}"
PW="${{PW_EXE:-{PW_DEFAULT}}}"
cd "$SOURCE_DIR"
if [[ -n "${{QE_LAUNCH:-}}" ]]; then
  ${{QE_LAUNCH}} "$PW" -in "$WANNIER_DIR/pw.nscf.in" > "$WANNIER_DIR/pw.nscf.out" 2>&1
else
  "$PW" -in "$WANNIER_DIR/pw.nscf.in" > "$WANNIER_DIR/pw.nscf.out" 2>&1
fi
"""
    else:
        nscf_script = f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
PW="${{PW_EXE:-{PW_DEFAULT}}}"
if [[ -n "${{QE_LAUNCH:-}}" ]]; then
  ${{QE_LAUNCH}} "$PW" -in pw.nscf.in > pw.nscf.out 2>&1
else
  "$PW" -in pw.nscf.in > pw.nscf.out 2>&1
fi
"""
    write_executable(out_root / "run_nscf.sh", nscf_script)
    write_executable(
        out_root / "run_wannier90.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
W90="${{W90_EXE:-{W90_DEFAULT}}}"
PW2WAN="${{PW2WAN_EXE:-{PW2WAN_DEFAULT}}}"
POSTW90="${{POSTW90_EXE:-{POSTW90_DEFAULT}}}"

ask_action() {{
  local label="$1" default="$2"
  local ans
  if [[ "${{QE_WANNIER_STEP_MODE:-ask}}" == "run" ]]; then
    echo "r"
    return
  fi
  if [[ "${{QE_WANNIER_STEP_MODE:-ask}}" == "skip" ]]; then
    echo "s"
    return
  fi
  if [[ "${{QE_WANNIER_STEP_MODE:-ask}}" == "auto" ]]; then
    echo "$default"
    return
  fi
  read -r -p "$label [r]un/[s]kip/[q]uit (default: $default): " ans
  ans="${{ans:-$default}}"
  case "$ans" in
    r|run) echo "r" ;;
    s|skip) echo "s" ;;
    q|quit) echo "q" ;;
    *) echo "$default" ;;
  esac
}}

run_or_skip() {{
  local label="$1" done_test="$2" outputs="$3" default_missing="$4"
  shift 4
  if eval "$done_test"; then
    echo "[$label] existing complete outputs found; skipping."
    return 0
  fi
  local default="$default_missing"
  if [[ -n "$outputs" ]] && compgen -G "$outputs" >/dev/null; then
    default="s"
  fi
  local action
  action="$(ask_action "[$label] complete outputs not found" "$default")"
  case "$action" in
    s) echo "[$label] skipped by user."; return 0 ;;
    q) echo "[$label] stopped by user."; exit 2 ;;
  esac
  echo "[$label] running: $*"
  "$@"
  if ! eval "$done_test"; then
    echo "[$label] command finished but expected complete outputs were not found; check log files." >&2
    exit 3
  fi
}}

run_or_skip "wannier90 -pp" 'test -s "{seed}.nnkp"' "wannier90.pp.out {seed}.nnkp" "r" \
  bash -c '"$0" -pp "$1" > wannier90.pp.out 2>&1' "$W90" "{seed}"

if [[ -n "${{QE_LAUNCH:-}}" ]]; then
  run_or_skip "pw2wannier90" 'test -s "{seed}.amn" -a -s "{seed}.mmn" -a -s "{seed}.eig"' "pw2wan.out {seed}.amn {seed}.mmn {seed}.eig" "r" \
    bash -c '${{QE_LAUNCH}} "$0" -in pw2wan.in > pw2wan.out 2>&1' "$PW2WAN"
else
  run_or_skip "pw2wannier90" 'test -s "{seed}.amn" -a -s "{seed}.mmn" -a -s "{seed}.eig"' "pw2wan.out {seed}.amn {seed}.mmn {seed}.eig" "r" \
    bash -c '"$0" -in pw2wan.in > pw2wan.out 2>&1' "$PW2WAN"
fi

run_or_skip "wannier90" 'test -s "{seed}.chk" && test -s "{seed}.wout" && grep -Eq "Final State|All done|Omega Total" "{seed}.wout" && ! grep -qi "Error" wannier90.out' "wannier90.out {seed}.wout {seed}.chk" "r" \
  bash -c '"$0" "$1" > wannier90.out 2>&1' "$W90" "{seed}"

if [[ -n "${{POSTW90_CMD:-}}" ]]; then
  run_or_skip "postw90" 'test -s "{seed}.wpout" && grep -q "All done: postw90 exiting" "{seed}.wpout" && ! grep -qi "Error" postw90.out && ls "{seed}"*dos* "{seed}"*band* >/dev/null 2>&1' "postw90.out {seed}*dos* {seed}*band*" "r" \
    bash -lc "${{POSTW90_CMD}} {seed} > postw90.out 2>&1"
elif [[ -x "$POSTW90" ]]; then
  run_or_skip "postw90" 'test -s "{seed}.wpout" && grep -q "All done: postw90 exiting" "{seed}.wpout" && ! grep -qi "Error" postw90.out && ls "{seed}"*dos* "{seed}"*band* >/dev/null 2>&1' "postw90.out {seed}*dos* {seed}*band*" "r" \
    bash -c '"$0" "$1" > postw90.out 2>&1' "$POSTW90" "{seed}"
fi

test -s "{seed}.amn" -a -s "{seed}.mmn" -a -s "{seed}.eig"
""",
    )
    scf_done_test = 'test -s pw.scf.out && grep -q "JOB DONE" pw.scf.out'
    if reuse_existing_scf:
        save_for_done = reused_save_dir if (direct_reuse_scf and reused_save_dir is not None) else Path("tmp") / f"{prefix}.save"
        scf_done_test = scf_done_test + f' || test -s "{save_for_done}/data-file-schema.xml" -a -s "{save_for_done}/charge-density.dat"'
    write_executable(
        out_root / "run_all.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi

ask_action() {{
  local label="$1" default="$2"
  local ans
  if [[ "${{QE_WANNIER_STEP_MODE:-ask}}" == "run" ]]; then
    echo "r"
    return
  fi
  if [[ "${{QE_WANNIER_STEP_MODE:-ask}}" == "skip" ]]; then
    echo "s"
    return
  fi
  if [[ "${{QE_WANNIER_STEP_MODE:-ask}}" == "auto" ]]; then
    echo "$default"
    return
  fi
  read -r -p "$label [r]un/[s]kip/[q]uit (default: $default): " ans
  ans="${{ans:-$default}}"
  case "$ans" in
    r|run) echo "r" ;;
    s|skip) echo "s" ;;
    q|quit) echo "q" ;;
    *) echo "$default" ;;
  esac
}}

run_step() {{
  local label="$1" done_test="$2" outputs="$3" default_missing="$4" script="$5"
  if eval "$done_test"; then
    echo "[$label] existing complete outputs found; skipping."
    return 0
  fi
  local default="$default_missing"
  if [[ -n "$outputs" ]] && compgen -G "$outputs" >/dev/null; then
    default="s"
  fi
  local action
  action="$(ask_action "[$label] complete outputs not found" "$default")"
  case "$action" in
    s) echo "[$label] skipped by user; moving to next step."; return 0 ;;
    q) echo "[$label] stopped by user."; exit 2 ;;
  esac
  echo "[$label] running $script"
  bash "$script"
  if ! eval "$done_test"; then
    echo "[$label] script finished but expected complete outputs were not found; check log files." >&2
    exit 3
  fi
}}

run_step "SCF" '{scf_done_test}' "pw.scf.out tmp/*.save tmp/*/*.save" "r" run_scf.sh
run_step "NSCF" 'test -s pw.nscf.out && grep -q "JOB DONE" pw.nscf.out && ! grep -q "Cannot read rho" pw.nscf.out' "pw.nscf.out" "r" run_nscf.sh
run_step "Wannier/postw90" 'test -s "{seed}.amn" -a -s "{seed}.mmn" -a -s "{seed}.eig" && test -s "{seed}.chk" && test -s "{seed}.wout" && test -s "{seed}.wpout" && grep -q "All done: postw90 exiting" "{seed}.wpout" && ! grep -qi "Error" wannier90.out postw90.out' "pw2wan.out wannier90.out postw90.out {seed}.*" "r" run_wannier90.sh
""",
    )

    requested_note = ""
    if source_soc and not soc:
        requested_note = (
            "\nWARNING: source input is SOC, but this folder was generated as non-SOC. "
            "It is intentionally a fresh SCF/NSCF workflow and must not reuse the SOC save directory. "
            "Use scalar-relativistic pseudopotentials for a clean non-SOC comparison.\n"
        )
    elif (not source_soc) and soc:
        requested_note = (
            "\nWARNING: source input is non-SOC, but this folder was generated as SOC. "
            "Use fully relativistic pseudopotentials before running.\n"
        )
    (out_root / "README_wannier.md").write_text(
        f"""# QE Wannier Folder

- Source QE folder: `{source}`
- Source input: `{base_in}`
- Mode: `{mode}`
- Seed: `{seed}`
- Prefix: `{prefix}`
- Outdir: `{outdir_rel}`
- pw2wannier90 outdir: `{pw2wan_outdir}`
- Reuse existing SCF save: `{reuse_existing_scf}`
- Direct parent-save reuse: `{direct_reuse_scf}`
- SCF k-points source: `{scf_k_in}`
- Wannier NSCF mesh: `{mesh_text(wannier_mesh)}`
- SOC flags: `noncolin/lspinorb = {soc}`, `spinors = {soc}`
- `write_spn`: `{bool(soc and args.write_spn)}`
- Fermi energy used in `.win`: `{fermi if fermi is not None else "not set"}`
{requested_note}
Run:

```bash
QE_LAUNCH="mpirun -np 4" OMP_NUM_THREADS=2 bash run_all.sh
```

For separate SOC, non-SOC, and pressure studies, keep each calculation in a
separate parent folder. Each parent folder can safely contain one `wannier/`
subfolder with independent SCF/NSCF saves.
""",
        encoding="utf-8",
    )

    warns = validate_win_kpoints((out_root / f"{seed}.win").read_text())
    print(f"Prepared Wannier folder: {out_root}")
    print(f"Mode: {mode}; source SOC detected: {source_soc}")
    for w in warns:
        print(f"WARNING: {w}")
    if requested_note:
        print(requested_note.strip())
    return 0


# ------------------------- main -------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true", help="(kept for backwards compat; not implemented here)")
    ap.add_argument("--run-only", action="store_true", help="Run calculations but skip plotting.")
    ap.add_argument("--win-template", type=str, default="", help="Template/reference .win (e.g. Cu.win) to copy missing settings from.")
    ap.add_argument("--generated-win", type=str, default="", help="Existing/generated .win to patch (default: seedname.win).")
    ap.add_argument("--out-win", type=str, default="", help="Output .win path (default: overwrite seedname.win after backup).")
    ap.add_argument("--fix-win-only", action="store_true", help="Only patch/validate .win and exit (no QE/W90 runs).")
    ap.add_argument("--prepare-from-qe", default="", help="Prepare a fresh Wannier workflow from a QE/NanoLabo folder.")
    ap.add_argument("--qe-input", default="", help="Base QE input for --prepare-from-qe (default: auto-detect).")
    ap.add_argument("--scf-kpoints-input", default="", help="QE input whose SCF K_POINTS card should be reused.")
    ap.add_argument("--soc", choices=["auto", "on", "off"], default="auto", help="SOC mode for generated workflow.")
    ap.add_argument("--outdir", default="", help="Output folder for --prepare-from-qe.")
    ap.add_argument("--seed", default="", help="Wannier seed for generated workflow.")
    ap.add_argument("--prefix", default="", help="QE prefix for generated workflow.")
    ap.add_argument("--scf-mesh", default="", help="Override SCF automatic mesh, e.g. 6x2x2.")
    ap.add_argument("--wannier-mesh", default="8x4x4", help="Uniform NSCF/Wannier mesh, e.g. 8x4x4. (Old default 6x2x2 caused MAE ~0.3 eV interpolation errors on ZrTe5; raised 2026-05-20.)")
    ap.add_argument("--dos-kmesh", default="60x20x20", help="postw90 DOS interpolation mesh.")
    ap.add_argument("--num-wann", type=int, default=40, help="num_wann for generated .win.")
    ap.add_argument("--num-bands", type=int, default=None, help="num_bands/nbnd override.")
    ap.add_argument("--scf-conv-thr", default="", help="Override SCF conv_thr for generated pw.scf.in, e.g. 1.0e-4 for pilot tests.")
    ap.add_argument("--projections", default="Zr:d;Te:p", help="Semicolon-separated Wannier projections.")
    ap.add_argument("--dis-win", default="-8 +10", help="dis_win_min dis_win_max. Interpreted as eV relative to E_F when --abs-windows is off (default). Old 'absolute eV' default '-10 10' put the upper bound only 3 eV above E_F for ZrTe5.")
    ap.add_argument("--dis-froz", default="-2 +2", help="dis_froz_min dis_froz_max. Interpreted as eV relative to E_F when --abs-windows is off (default). MUST bracket E_F.")
    ap.add_argument("--abs-windows", action="store_true", default=False, help="Treat --dis-win / --dis-froz as ABSOLUTE eV (legacy behaviour). Default: relative to E_F.")
    ap.add_argument("--dos-range", default="-8 8", help="postw90 DOS energy min/max in eV.")
    ap.add_argument("--fermi", type=float, default=None, help="Fermi energy for .win.")
    ap.add_argument("--kmesh-pl", default="", help="Path to kmesh.pl.")
    ap.add_argument("--reuse-scf", choices=["auto", "symlink", "direct", "off"], default="off", help="Reuse completed parent SCF save for fresh Wannier NSCF. Default off keeps a clean independent save inside wannier/. Use direct to point NSCF/pw2wannier90 at the parent outdir.")
    ap.add_argument("--write-spn", action="store_true", default=True, help="Write .spn for SOC workflows (default: on).")
    ap.add_argument("--no-write-spn", dest="write_spn", action="store_false", help="Do not write .spn for SOC workflows.")
    args = ap.parse_args()

    if args.prepare_from_qe:
        return prepare_from_qe_folder(args)

    # Seedname
    win_files = sorted(Path(".").glob("*.win"))
    default_seed = win_files[0].stem if len(win_files) == 1 else "seed"
    seed = ask("Wannier seedname (base name of seedname.win/mmn/amn/...)", default=default_seed).strip()
    if not seed:
        print("Seedname cannot be empty.")
        return 2

    # WIN doctor mode (what you asked for)
    template_path = Path(args.win_template).expanduser() if args.win_template else Path(ask("Template .win (optional, e.g. Cu.win). Blank to skip", default="")).expanduser()
    gen_win_path = Path(args.generated_win).expanduser() if args.generated_win else Path(ask("Generated .win to check/fix", default=f"{seed}.win")).expanduser()
    out_win_path = Path(args.out_win).expanduser() if args.out_win else gen_win_path

    if template_path and str(template_path).strip() and template_path.exists() and gen_win_path.exists():
        gen_text = gen_win_path.read_text(errors="ignore")
        tmpl_text = template_path.read_text(errors="ignore")

        print()
        print(report_template_differences(gen_text, tmpl_text))
        print()

        if ask_yes_no("Apply fixes by copying missing blocks/keywords from template into generated .win?", default=True):
            fixed = merge_missing_from_template_interactive(gen_text, tmpl_text)

            # Validate kpoints/mp_grid
            warns = validate_win_kpoints(fixed)
            if warns:
                print("\n.win validation warnings:")
                for w in warns:
                    print(f"  - {w}")
                print("If your kpoints/mp_grid are wrong, regenerate them with kmesh.pl and patch the file.")
            else:
                print(".win validation: mp_grid and kpoints are consistent.")

            # Write
            if out_win_path.exists() and out_win_path.resolve() == gen_win_path.resolve():
                backup(out_win_path)
            out_win_path.write_text(fixed)
            print(f"\nWrote fixed .win: {out_win_path}")
        else:
            print("No changes made.")
    else:
        if template_path and str(template_path).strip() and not template_path.exists():
            print(f"Template file not found: {template_path}")
        if not gen_win_path.exists():
            print(f"Generated .win file not found: {gen_win_path}")
        print("Skipping template-based fix.")

    if args.fix_win_only:
        return 0

    # ----- Optional: continue with QE/Wannier90 steps (same idea as earlier script) -----
    scf_in = Path(ask("SCF input file", default=f"{seed}.scf"))
    nscf_in = Path(ask("NSCF input file", default=f"{seed}.nscf"))
    pw2wan_in = Path(ask("pw2wannier90 input file", default=f"{seed}.pw2wan"))

    print("\n--- Executables / MPI ---")
    default_mpi_prefix = os.environ.get("QE_LAUNCH", "")
    if not default_mpi_prefix:
        nprocs = os.environ.get("DFT_NPROCS") or os.environ.get("NPROCS") or "8"
        rankfile = os.environ.get("QE_RANKFILE") or os.environ.get("DFT_RANKFILE")
        default_mpi_prefix = f"mpirun -np {nprocs} --map-by rankfile:file={rankfile}" if rankfile else f"mpirun -np {nprocs}"
    mpi_prefix_str = ask("MPI launcher prefix (e.g. 'mpirun -np 4' or 'srun -n 4'). Blank for serial", default=default_mpi_prefix)
    mpi_prefix = split_cmd(mpi_prefix_str) if mpi_prefix_str.strip() else []

    pw_exe = split_cmd(ask("pw.x command", default=which_hint("pw.x")))
    pw2_exe = split_cmd(ask("pw2wannier90.x command", default=which_hint("pw2wannier90.x")))
    w90_exe = split_cmd(ask("wannier90.x command", default=which_hint("wannier90.x")))

    use_mpi_pw = ask_yes_no("Use MPI prefix for pw.x steps?", default=bool(mpi_prefix))
    use_mpi_pw2 = ask_yes_no("Use MPI prefix for pw2wannier90.x?", default=bool(mpi_prefix))
    use_mpi_w90 = ask_yes_no("Use MPI prefix for wannier90.x?", default=False)

    scf_out = Path("scf.out")
    nscf_out = Path("nscf.out")
    pp_out = Path("wannier90_pp.out")
    pw2_out = Path("pw2wan.out")
    w90_run_out = Path("wannier90_run.out")

    nnkp = Path(f"{seed}.nnkp")
    amn = Path(f"{seed}.amn")
    mmn = Path(f"{seed}.mmn")
    wout = Path(f"{seed}.wout")
    chk = Path(f"{seed}.chk")

    steps: List[Step] = [
        Step(
            name="1) SCF (pw.x)",
            cmd=build_cmd(mpi_prefix, pw_exe, use_mpi_pw),
            stdin_file=scf_in if scf_in.exists() else None,
            log_file=scf_out,
            outputs_to_backup=[scf_out],
            success=lambda p=scf_out: file_contains_any(p, ["JOB DONE"]),
        ),
        Step(
            name="2) NSCF (pw.x)",
            cmd=build_cmd(mpi_prefix, pw_exe, use_mpi_pw),
            stdin_file=nscf_in if nscf_in.exists() else None,
            log_file=nscf_out,
            outputs_to_backup=[nscf_out],
            success=lambda p=nscf_out: file_contains_any(p, ["JOB DONE"]),
        ),
        Step(
            name="3) wannier90.x -pp seedname  (generates seedname.nnkp)",
            cmd=build_cmd(mpi_prefix, w90_exe + ["-pp", seed], use_mpi_w90),
            stdin_file=None,
            log_file=pp_out,
            outputs_to_backup=[pp_out, nnkp],
            success=lambda p=nnkp: p.exists() and p.stat().st_size > 0,
        ),
        Step(
            name="4) pw2wannier90.x (reads seedname.nnkp; writes seedname.mmn/amn/...)",
            cmd=build_cmd(mpi_prefix, pw2_exe, use_mpi_pw2),
            stdin_file=pw2wan_in if pw2wan_in.exists() else None,
            log_file=pw2_out,
            outputs_to_backup=[pw2_out, amn, mmn],
            success=lambda a=amn, m=mmn: a.exists() and m.exists() and a.stat().st_size > 0 and m.stat().st_size > 0,
        ),
        Step(
            name="5) wannier90.x seedname (MLWFs; writes seedname.wout, seedname.chk, seedname_*.xsf if enabled)",
            cmd=build_cmd(mpi_prefix, w90_exe + [seed], use_mpi_w90),
            stdin_file=None,
            log_file=w90_run_out,
            outputs_to_backup=[w90_run_out, wout, chk],
            success=lambda p=wout: p.exists() and file_contains_any(p, ["Final State", "All done", "Omega Total"]),
        ),
    ]

    print("\n--- Running workflow ---")
    for st in steps:
        print(f"\n{st.name}")

        done = False
        try:
            done = bool(st.success())
        except Exception:
            done = False

        if st.stdin_file is None and ("pw.x" in " ".join(st.cmd) or "pw2wannier90" in " ".join(st.cmd)):
            if st.name.startswith(("1)", "2)", "4)")):
                print("  Input file missing; cannot run this step.")
                continue

        default_action = "c" if done else ("o" if st.log_file.exists() else "c")
        action = ask_choice("Action: (c)ontinue / (o)verride / (s)kip", choices=["c", "o", "s"], default=default_action)

        if action == "s":
            print("  skipped.")
            continue

        if action == "c" and done:
            print("  using existing results.")
            continue

        if action == "o":
            for f in st.outputs_to_backup:
                backup(f)

        print(f"  running: {' '.join(st.cmd)}")
        rc = run_and_log(st.cmd, st.stdin_file, st.log_file)
        if rc != 0:
            print(f"  ERROR: command exited with code {rc}. See: {st.log_file}")
            return rc

        if st.success():
            print("  finished OK.")
        else:
            print("  finished, but success pattern not detected. Check outputs/logs.")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
