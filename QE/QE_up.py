#!/usr/bin/env python3
"""QE_up.py

Update Quantum ESPRESSO input files in-place WITHOUT needing a reference espresso.in.

This script is careful to treat SCF, OPT (vc-relax), DOS (NSCF+DOS/PROJWFC), BANDS, PHONON and
phonon-dispersion (PHDISP) as DIFFERENT templates.

When you run it on a directory, it searches recursively for:
  - espresso.scf.in
  - espresso.opt.in
  - espresso.dos.in
  - espresso.band.in
  - espresso.phonon.in
  - espresso.phdisp.in

Main updates:
  1) Enforces user-selected directories (prompt/CLI, with defaults):
       - pseudo_dir (inside &CONTROL)
       - outdir/wfcdir (inside &CONTROL and any other namelists that use outdir)
  2) Updates selected parameters in namelist blocks according to built-in templates.
  3) Adds missing parameters ("extra tags") from the template into existing namelist blocks.
  4) Optionally inserts missing namelist blocks that exist in the template but not in the file.
  5) Keeps Linux-style paths (converts backslashes to forward slashes inside quoted strings).
  6) Forces Linux newlines on write.

Extra generators:
  A) From a combined espresso.phonon.in (contains &INPUTPH and &INPUT_DYNMAT), generate:
       - espresso.ph.in        (ph.x input: &INPUTPH + a single q-point line)
       - espresso.dynamat.in   (dynmat.x input: &INPUT)

  B) From a combined espresso.phdisp.in (contains &INPUTPH + &INPUT_Q2R + &INPUT_MATDYN_* + Q_POINTS), generate:
       - espresso.ph.disp.in   (ph.x dispersion input: title + &INPUTPH)
       - espresso.q2r.in       (q2r.x input: &INPUT from &INPUT_Q2R)
       - espresso.phdos.in     (matdyn.x DOS input: &INPUT from &INPUT_MATDYN_DOS)
       - espresso.phband.in    (matdyn.x band input: &INPUT from &INPUT_MATDYN_BAND + converted Q_POINTS list)

The Q_POINTS conversion supports:
  - Numeric Q_POINTS lines (already "x y z n"), passed through.
  - Symbolic lines like "gG 16", "X 16", ... for common Bravais lattices (ibrav = 1,2,3,4,6,8).

Usage:
  # Update all default target files under current dir (recursive)
  QE_up.py .

  # Update a single file (even if it is named differently)
  QE_up.py /path/to/some_input.in

  # Dry-run (show diffs, no writing)
  QE_up.py . --dry-run

  # Preview mode (do not overwrite; write updated.<file> + original.<file> + difference.<file>)
  QE_up.py . --no-inplace

  # Write difference.<file> as a standard patch diff
  QE_up.py . --difference-style unified

  # Override directories (prompts if omitted in interactive runs)
  QE_up.py . --outdir /scratch/$USER/qe_tmp --pseudo-dir /path/to/UPF

  # Generate fat-band helper input templates next to espresso.band.in
  QE_up.py . --gen-fatband
"""

from __future__ import annotations

from collections import OrderedDict, Counter
from dataclasses import dataclass
from pathlib import Path
import argparse
import difflib
import math
import re
import sys


# -------------------- USER CONFIG --------------------------------------------

# Defaults (used if you press Enter at the prompts below)
DEFAULT_PSEUDO_DIR_OVERRIDE = "/home/shahi/.nanolabo/.pseudopot"
DEFAULT_OUTDIR_OVERRIDE = "./tmpdir"

# Runtime overrides (set in main via CLI args or interactive prompts)
PSEUDO_DIR_OVERRIDE = DEFAULT_PSEUDO_DIR_OVERRIDE
OUTDIR_OVERRIDE = DEFAULT_OUTDIR_OVERRIDE

# -------------------- Templates ---------------------------------------------

# Template applied for SCF inputs
TEMPLATE_SCF = {
    "CONTROL": OrderedDict([
        ("calculation", '"scf"'),
        ("max_seconds", "86400.0"),
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
        ("restart_mode", '"from_scratch"'),
        ("title", '"Test(SCF)"'),
        ("tprnfor", ".TRUE."),
        ("tstress", ".TRUE."),
        ("verbosity", '"low"'),
        ("wf_collect", ".TRUE."),
        ("wfcdir", '"./tmpdir"'),
        # pseudo_dir is forced separately
    ]),
    # Leave SYSTEM/ELECTRONS empty so we don't touch them
    "SYSTEM": OrderedDict([]),
    "ELECTRONS": OrderedDict([]),

}

# Template applied for OPT inputs (vc-relax optimization)
TEMPLATE_OPT = {
    "CONTROL": OrderedDict([
        ("calculation", '"vc-relax"'),
        ("forc_conv_thr", "0.001"),
        ("max_seconds", "86400.0"),
        ("nstep", "100"),
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
        ("restart_mode", '"from_scratch"'),
        ("title", '"Test(Optimize)"'),
        ("tprnfor", ".TRUE."),
        ("tstress", ".TRUE."),
        ("verbosity", '"low"'),
        ("wf_collect", ".TRUE."),
        ("wfcdir", '"./tmpdir"'),
        # pseudo_dir is forced separately
    ]),
    "SYSTEM": OrderedDict([]),
    "ELECTRONS": OrderedDict([]),
    "IONS": OrderedDict([
        ("ion_dynamics", '"bfgs"'),
    ]),
    "CELL": OrderedDict([
        ("cell_dofree", '"all"'),
        ("cell_dynamics", '"bfgs"'),
        ("press", "0.0"),
        ("press_conv_thr", "0.5"),
    ]),
}

# Template applied for DOS workflow inputs (usually calculation="nscf" + &DOS / &PROJWFC)
TEMPLATE_DOS = {
    "CONTROL": OrderedDict([
        ("calculation", '"nscf"'),
        ("max_seconds", "86400.0"),
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
        ("restart_mode", '"from_scratch"'),
        ("title", '"Test(DOS)"'),
        ("tprnfor", ".TRUE."),
        ("tstress", ".TRUE."),
        ("verbosity", '"low"'),
        ("wf_collect", ".TRUE."),
        ("wfcdir", '"./tmpdir"'),
        # pseudo_dir is forced separately
    ]),
    "SYSTEM": OrderedDict([]),
    "ELECTRONS": OrderedDict([]),

    # Post-processing namelists (dos.x / projwfc.x)
    "DOS": OrderedDict([
        ("degauss", "0.01"),
        ("deltae", "0.01"),
        ("emax", "50.0"),
        ("emin", "-50.0"),
        ("fildos", '"espresso.dos"'),
        ("ngauss", "0"),
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
    ]),
    "PROJWFC": OrderedDict([
        ("degauss", "0.01"),
        ("deltae", "0.01"),
        ("emax", "50.0"),
        ("emin", "-50.0"),
        ("filpdos", '"espresso"'),
        ("ngauss", "0"),
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
    ]),
}

# Template applied for BANDS workflow inputs (calculation="bands" + &BANDS)
TEMPLATE_BANDS = {
    "CONTROL": OrderedDict([
        ("calculation", '"bands"'),
        ("max_seconds", "86400.0"),
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
        ("restart_mode", '"from_scratch"'),
        ("title", '"Test(Band)"'),
        ("tprnfor", ".TRUE."),
        ("tstress", ".TRUE."),
        ("verbosity", '"low"'),
        ("wf_collect", ".TRUE."),
        ("wfcdir", '"./tmpdir"'),
        # pseudo_dir is forced separately
    ]),
    "SYSTEM": OrderedDict([]),
    "ELECTRONS": OrderedDict([]),

    # bands.x-like namelist (kept in your combined file)
    "BANDS": OrderedDict([
        # per your request
        ("filband", '"espresso.band1"'),
        ("lsym", ".FALSE."),
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
        ("spin_component", "1"),
    ]),
}

# Template applied for PHONON workflow inputs (SCF + &INPUTPH + &INPUT_DYNMAT)
TEMPLATE_PHONON = {
    "CONTROL": OrderedDict([
        ("calculation", '"scf"'),
        ("max_seconds", "86400.0"),
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
        ("restart_mode", '"from_scratch"'),
        ("title", '"Test(Phonon)"'),
        ("tprnfor", ".TRUE."),
        ("tstress", ".TRUE."),
        ("verbosity", '"low"'),
        ("wf_collect", ".TRUE."),
        ("wfcdir", '"./tmpdir"'),
        # pseudo_dir is forced separately
    ]),
    "SYSTEM": OrderedDict([]),
    "ELECTRONS": OrderedDict([]),

    # ph.x namelist
    "INPUTPH": OrderedDict([
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
        ("fildyn", '"espresso.dyn"'),
    ]),

    # dynmat.x-like namelist used by some wrappers/flows
    "INPUT_DYNMAT": OrderedDict([
        ("asr", '"crystal"'),
        ("fildyn", '"espresso.dyn"'),
        ("filmol", '"espresso.dyn.mold"'),
        ("filout", '"espresso.dyn.out"'),
        ("filxsf", '"espresso.dyn.axsf"'),
    ]),
}

# Template applied for phonon dispersion workflows (SCF + PH + Q2R + MATDYN)
TEMPLATE_PHDISP = {
    "CONTROL": OrderedDict([
        ("calculation", '"scf"'),
        ("max_seconds", "86400.0"),
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
        ("restart_mode", '"from_scratch"'),
        ("title", '"Test(PhDisp)"'),
        ("tprnfor", ".TRUE."),
        ("tstress", ".TRUE."),
        ("verbosity", '"low"'),
        ("wf_collect", ".TRUE."),
        ("wfcdir", '"./tmpdir"'),
        # pseudo_dir is forced separately
    ]),
    "SYSTEM": OrderedDict([]),
    "ELECTRONS": OrderedDict([]),

    # ph.x namelist
    "INPUTPH": OrderedDict([
        ("outdir", '"./tmpdir"'),
        ("prefix", '"espresso"'),
        ("fildyn", '"espresso.dyn"'),
    ]),

    # q2r.x wrapper namelist
    "INPUT_Q2R": OrderedDict([
        ("fildyn", '"espresso.dyn"'),
        ("flfrc", '"espresso.ifc"'),
        ("zasr", '"crystal"'),
    ]),

    # matdyn DOS wrapper namelist
    "INPUT_MATDYN_DOS": OrderedDict([
        ("asr", '"crystal"'),
        ("fldos", '"espresso.phdos"'),
        ("flfrc", '"espresso.ifc"'),
        ("flvec", '"espresso.phdos.modes"'),
    ]),

    # matdyn band wrapper namelist
    "INPUT_MATDYN_BAND": OrderedDict([
        ("asr", '"crystal"'),
        ("flfrc", '"espresso.ifc"'),
        ("flfrq", '"espresso.freq"'),
        ("flvec", '"espresso.freq.modes"'),
        ("q_in_band_form", ".TRUE."),
    ]),
}

# Filenames to search for when a DIRECTORY is provided
DEFAULT_TARGET_FILENAMES = (
    "espresso.scf.in",
    "espresso.opt.in",
    "espresso.dos.in",
    "espresso.band.in",
    "espresso.phonon.in",
    "espresso.phdisp.in",
)

# Keys that hold paths (normalized to Linux slashes)
PATH_KEYS = {"outdir", "wfcdir", "pseudo_dir"}

# -----------------------------------------------------------------------------

_NAMELIST_START_RE = re.compile(r"^\s*&([A-Za-z_]\w*)")
_KEY_AT_END_RE = re.compile(r"([A-Za-z_]\w*(?:\([^)]*\))?)\s*$")


# -------------------- Basic parsing / updating -------------------------------

def split_into_blocks(text: str):
    """Split QE input into blocks: namelist blocks and raw blocks (cards, blank lines, etc.)."""
    lines = text.splitlines(True)
    blocks = []
    raw = []

    def flush_raw():
        nonlocal raw
        if raw:
            blocks.append({"type": "raw", "lines": raw})
            raw = []

    i = 0
    while i < len(lines):
        line = lines[i]
        m = _NAMELIST_START_RE.match(line)
        if m:
            flush_raw()
            name = m.group(1).upper()
            block_lines = [line]
            i += 1
            while i < len(lines):
                block_lines.append(lines[i])
                if lines[i].strip().startswith("/"):
                    i += 1
                    break
                i += 1
            blocks.append({"type": "namelist", "name": name, "lines": block_lines})
        else:
            raw.append(line)
            i += 1

    flush_raw()
    return blocks


def split_comment_preserve(line: str):
    """Split line into (code_without_comment, comment_with_leading_spaces, newline).

    Comment begins at first ! or # outside double quotes.
    Whitespace immediately before comment marker is kept with the comment.
    """
    newline = "\n" if line.endswith("\n") else ""
    s = line[:-1] if newline else line

    in_quote = False
    for i, ch in enumerate(s):
        if ch == '"':
            in_quote = not in_quote
        elif (ch == "!" or ch == "#") and not in_quote:
            j = i
            while j > 0 and s[j - 1] in (" ", "\t"):
                j -= 1
            return s[:j], s[j:], newline

    return s, "", newline


def normalize_path_value(val: str) -> str:
    """Convert backslashes to forward slashes inside a quoted QE string (or unquoted fallback)."""
    v = val.strip()

    if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
        q = v[0]
        inner = v[1:-1].replace("\\", "/")
        inner = re.sub(r"/+", "/", inner)
        return f"{q}{inner}{q}"

    v = v.replace("\\", "/")
    v = re.sub(r"/+", "/", v)
    return v


def template_to_params(template_map: OrderedDict[str, str]) -> OrderedDict[str, tuple[str, str]]:
    """Convert template map into internal format: lkey -> (value, original_key)."""
    out: OrderedDict[str, tuple[str, str]] = OrderedDict()
    for key, val in template_map.items():
        out[key.lower()] = (val, key)
    return out


def parse_namelist_params(block_lines):
    """Parse parameters in a namelist block.

    Returns OrderedDict[lkey] = (value_string, original_key_string)

    Notes:
      - keys like $something are ignored (not standard QE keys)
    """
    params: OrderedDict[str, tuple[str, str]] = OrderedDict()
    for line in block_lines[1:]:
        if line.strip().startswith("/"):
            break
        code, _, _ = split_comment_preserve(line)
        if "=" not in code:
            continue
        for part in code.split(","):
            if "=" not in part:
                continue
            left, right = part.split("=", 1)
            m = _KEY_AT_END_RE.search(left)
            if not m:
                continue
            key = m.group(1)
            lkey = key.lower()
            params[lkey] = (right.strip(), key)
    return params


def sanitize_control_block_lines(block_lines):
    """Remove structure-only variables that must not appear in &CONTROL.

    In pw.x input files, variables like ibrav/nat/ntyp belong to &SYSTEM.
    If they appear in &CONTROL, pw.x stops with an input parse error, e.g.:

        Error in routine read_namelists (1):
        bad line in namelist &control: ... ibrav = 0

    This helper drops those offending assignment lines *only when they are active*
    (commented lines starting with '!' or '#' are preserved).
    """

    # Common "gotchas": some inputs/scripts use natom/ntype instead of nat/ntyp.
    # They are still invalid inside &CONTROL.
    bad = {"ibrav", "nat", "ntyp", "natom", "ntype"}
    out = []
    assign_re = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", re.IGNORECASE)

    for ln in block_lines:
        s = ln.lstrip()
        if s.startswith("!") or s.startswith("#"):
            out.append(ln)
            continue
        m = assign_re.match(ln)
        if m and m.group(1).lower() in bad:
            # Drop illegal CONTROL variables
            continue
        out.append(ln)

    return out


def update_namelist_block(
    block_lines,
    desired_params: OrderedDict[str, tuple[str, str]],
    *,
    name_upper: str,
    pseudo_dir_override: str,
    outdir_override: str,
    path_keys: set[str],
):
    """Update a target namelist block using desired_params, preserving formatting of existing lines.

    Missing keys are inserted right before the '/' line.
    """
    line_info: dict[str, dict] = {}
    eq_positions = []
    sp2_counts: Counter[str] = Counter()
    indent_candidates = []

    for idx in range(1, len(block_lines)):
        line = block_lines[idx]
        if line.strip().startswith("/"):
            break

        code, comment, newline = split_comment_preserve(line)
        if "=" not in code:
            continue

        eq_idx = code.index("=")
        left = code[:eq_idx]
        right = code[eq_idx + 1 :]

        m = _KEY_AT_END_RE.search(left)
        if not m:
            continue

        key = m.group(1)
        lkey = key.lower()

        msp = re.match(r"\s*", right)
        sp2 = msp.group(0)
        rest = right[len(sp2) :]
        had_comma = rest.rstrip().endswith(",")

        pre_value = code[: eq_idx + 1] + sp2  # keep '=' + spaces after '='

        line_info[lkey] = {
            "idx": idx,
            "pre": pre_value,
            "comment": comment,
            "newline": newline,
            "had_comma": had_comma,
        }

        eq_positions.append(eq_idx)
        sp2_counts[sp2] += 1
        indent_candidates.append(re.match(r"^\s*", line).group(0))

    indent = indent_candidates[0] if indent_candidates else "    "
    eq_col = Counter(eq_positions).most_common(1)[0][0] if eq_positions else len(indent) + 12
    sp2_default = sp2_counts.most_common(1)[0][0] if sp2_counts else " "

    keys_in_order = list(desired_params.keys())

    # Always enforce pseudo_dir in CONTROL
    if name_upper == "CONTROL" and "pseudo_dir" not in keys_in_order:
        keys_in_order.append("pseudo_dir")

    updated = list(block_lines)
    inserted_lines: list[str] = []

    for lkey in keys_in_order:
        # IMPORTANT: never override an existing &CONTROL/calculation.
        # Users may keep separate relax/vc-relax/bands/nscf inputs. We only add missing tags.
        if name_upper == "CONTROL" and lkey == "calculation" and lkey in line_info:
            continue

        if lkey == "pseudo_dir" and name_upper == "CONTROL":
            new_val = f'"{pseudo_dir_override}"'
            key_print = "pseudo_dir"
        elif lkey in {"outdir", "wfcdir"}:
            # Override QE scratch directory everywhere it appears (CONTROL/DOS/PROJWFC/INPUTPH/...)
            new_val = f'"{outdir_override}"'
            key_print = desired_params.get(lkey, ("", lkey))[1]
        else:
            new_val, key_print = desired_params[lkey]

        if lkey in path_keys or "\\" in new_val:
            new_val = normalize_path_value(new_val)

        if lkey in line_info:
            info = line_info[lkey]
            comma = "," if info["had_comma"] and not new_val.rstrip().endswith(",") else ""
            updated[info["idx"]] = info["pre"] + new_val + comma + info["comment"] + info["newline"]
        else:
            left = indent + key_print
            pad_len = max(1, eq_col - len(left))
            left = left + (" " * pad_len) + "=" + sp2_default
            inserted_lines.append(left + new_val + "\n")

    if inserted_lines:
        slash_idx = next((i for i, ln in enumerate(updated) if ln.strip().startswith("/")), len(updated))
        updated = updated[:slash_idx] + inserted_lines + updated[slash_idx:]

    return updated


def render_new_namelist_block(
    name_upper: str,
    desired_params: OrderedDict[str, tuple[str, str]],
    *,
    pseudo_dir_override: str,
    outdir_override: str,
) -> list[str]:
    """Create a new namelist block from desired_params with simple Linux-friendly formatting."""
    params = OrderedDict(desired_params)
    if name_upper == "CONTROL":
        params["pseudo_dir"] = (f'"{pseudo_dir_override}"', "pseudo_dir")

    # Override outdir/wfcdir if present in this namelist
    for k in ("outdir", "wfcdir"):
        if k in params:
            params[k] = (f'"{outdir_override}"', k)

    keys = [orig_key for (_, orig_key) in params.values()]
    max_key_len = max((len(k) for k in keys), default=10)
    indent = "    "

    lines = [f"&{name_upper}\n"]
    for _, (val, orig_key) in params.items():
        v = val
        if orig_key.lower() in PATH_KEYS or "\\" in v:
            v = normalize_path_value(v)
        lines.append(f"{indent}{orig_key.ljust(max_key_len)} = {v}\n")
    lines.append("/\n")
    return lines


def update_qe_text(text: str, template: dict[str, OrderedDict[str, str]], pseudo_dir_override: str, outdir_override: str) -> str:
    blocks = split_into_blocks(text)

    desired_by_name = {name.upper(): template_to_params(vals) for name, vals in template.items()}

    seen = set()
    out_blocks = []

    for b in blocks:
        if b["type"] != "namelist":
            out_blocks.append(b)
            continue

        name = b["name"]
        seen.add(name)

        desired_params = desired_by_name.get(name, OrderedDict())

        updated_lines = update_namelist_block(
            b["lines"],
            desired_params,
            name_upper=name,
            pseudo_dir_override=pseudo_dir_override,
            outdir_override=outdir_override,
            path_keys=PATH_KEYS,
        )

        # pw.x is strict: ibrav/nat/ntyp must NOT appear inside &CONTROL.
        # Some upstream generators (or manual edits) accidentally place them there.
        # Fix it automatically so the resulting *.in runs without namelist errors.
        if name == "CONTROL":
            updated_lines = sanitize_control_block_lines(updated_lines)

        out_blocks.append({"type": "namelist", "name": name, "lines": updated_lines})

    # Insert missing namelist blocks from template (optional but helpful)
    missing = [nm for nm in desired_by_name.keys() if nm not in seen]
    if missing and "CONTROL" in seen:
        last_nl = max((i for i, b in enumerate(out_blocks) if b["type"] == "namelist"), default=-1)
        insert_at = last_nl + 1
        new_nls = []
        for nm in missing:
            new_nls.append({
                "type": "namelist",
                "name": nm,
                "lines": render_new_namelist_block(nm, desired_by_name[nm], pseudo_dir_override=pseudo_dir_override, outdir_override=outdir_override),
            })
        out_blocks = out_blocks[:insert_at] + new_nls + out_blocks[insert_at:]

    out_text = "".join("".join(b["lines"]) for b in out_blocks)
    out_text = out_text.replace("\r\n", "\n").replace("\r", "\n")
    if not out_text.endswith("\n"):
        out_text += "\n"
    return out_text


def detect_mode(text: str) -> str | None:
    """Detect whether a file is SCF, OPT (vc-relax), DOS-like, BANDS, PHONON, or PHDISP.

    Returns: 'scf', 'opt', 'dos', 'bands', 'phonon', 'phdisp', or None.
    """
    blocks = split_into_blocks(text)

    has_phdisp_blocks = any(
        (b.get("type") == "namelist" and b.get("name") in {"INPUT_Q2R", "INPUT_MATDYN_DOS", "INPUT_MATDYN_BAND"})
        for b in blocks
    )
    if has_phdisp_blocks:
        return "phdisp"

    has_phonon_blocks = any(
        (b.get("type") == "namelist" and b.get("name") in {"INPUTPH", "INPUT_DYNMAT"})
        for b in blocks
    )
    if has_phonon_blocks:
        return "phonon"

    has_dos_blocks = any((b.get("type") == "namelist" and b.get("name") in {"DOS", "PROJWFC"}) for b in blocks)
    has_bands_block = any((b.get("type") == "namelist" and b.get("name") == "BANDS") for b in blocks)

    calc = None
    for b in blocks:
        if b.get("type") == "namelist" and b.get("name") == "CONTROL":
            params = parse_namelist_params(b["lines"])
            calc = params.get("calculation", ("", ""))[0].strip().strip('"').strip("'").lower()
            break

    if calc == "vc-relax":
        return "opt"

    if calc == "bands" or has_bands_block:
        return "bands"

    if calc == "nscf":
        return "dos" if has_dos_blocks else None

    if calc == "scf":
        return "scf"

    return None


# -------------------- Utilities for generating extra files -------------------

def _qe_float(val: str, default: float = 0.0) -> float:
    """Parse QE/Fortran-ish floats like 1.0d-6 safely."""
    try:
        v = val.strip().strip(",")
        v = v.replace("D", "E").replace("d", "e")
        return float(v)
    except Exception:
        return default


def _unquote(val: str) -> str:
    v = val.strip()
    if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
        return v[1:-1]
    return v


def _reorder_params(
    params: "OrderedDict[str, tuple[str, str]]",
    preferred_order: list[str],
) -> "OrderedDict[str, tuple[str, str]]":
    """Return params reordered so preferred keys come first (if present), preserving the rest."""
    out: "OrderedDict[str, tuple[str, str]]" = OrderedDict()
    for k in preferred_order:
        lk = k.lower()
        if lk in params:
            out[lk] = params[lk]
    for lk, v in params.items():
        if lk not in out:
            out[lk] = v
    return out


def _extract_namelist_params(text: str, namelist_upper: str) -> "OrderedDict[str, tuple[str, str]] | None":
    """Extract a namelist's params (lowercased keys) from a QE combined input text."""
    for b in split_into_blocks(text):
        if b.get("type") == "namelist" and b.get("name") == namelist_upper:
            return parse_namelist_params(b["lines"])
    return None


def _extract_control_title(text: str) -> str | None:
    p = _extract_namelist_params(text, "CONTROL")
    if not p:
        return None
    if "title" not in p:
        return None
    return _unquote(p["title"][0])



# -------------------- Backup / difference helpers ----------------------------

ORIGINAL_PREFIX = "original."
DIFFERENCE_PREFIX = "difference."
UPDATED_PREFIX = "updated."


# Store helper artifacts in subfolders next to each input file.
ORIGINAL_DIRNAME = "original"
DIFFERENCE_DIRNAME = "difference"


def _artifact_path(path: Path, prefix: str, *, subdir: str | None = None) -> Path:
    """Return an artifact path for *path*.

    If subdir is provided, the artifact is written into a folder (created if missing)
    next to the original file, e.g. 01_scf/original/original.espresso.scf.in
    """
    if subdir:
        d = path.parent / subdir
        d.mkdir(parents=True, exist_ok=True)
        return d / (prefix + path.name)
    return path.with_name(prefix + path.name)


def _prefixed_sibling(path: Path, prefix: str) -> Path:
    """Return a sibling path with a prefix added to the filename.

    NOTE: kept for backward-compatibility. Prefer _artifact_path for original/difference.
    """
    return path.with_name(prefix + path.name)


def build_difference_delta(old_text: str, new_text: str, *, from_name: str, to_name: str) -> str:
    """Build a *QE-style* "delta" file that lists only changed/added/removed namelist parameters.

    The output is meant for inspection (human-readable), not necessarily for running.
    """
    old_blocks = split_into_blocks(old_text)
    new_blocks = split_into_blocks(new_text)

    def _namelist_map(blocks):
        m: dict[str, OrderedDict[str, tuple[str, str]]] = {}
        order: list[str] = []
        for b in blocks:
            if b.get("type") == "namelist":
                name = b.get("name")
                if not name:
                    continue
                if name not in order:
                    order.append(name)
                m[name] = parse_namelist_params(b["lines"])
        return m, order

    old_map, old_order = _namelist_map(old_blocks)
    new_map, new_order = _namelist_map(new_blocks)

    # Prefer new-file ordering (so inserted blocks appear where they were added)
    order: list[str] = []
    for nm in new_order + old_order:
        if nm not in order:
            order.append(nm)

    out: list[str] = []
    out.append(f"! difference: {from_name}  ->  {to_name}\n")
    out.append("! This file lists ONLY what changed or was added by QE_up.\n")
    out.append("! Format:\n")
    out.append("!   key = NEW_VALUE    ! old: OLD_VALUE        (for modified keys)\n")
    out.append("!   key = NEW_VALUE    ! added                (for new keys)\n")
    out.append("!   ! key = OLD_VALUE  ! removed              (for removed keys)\n")
    out.append("\n")

    changed_any = False

    for nm in order:
        if nm in new_map and nm not in old_map:
            params = new_map[nm]
            if not params:
                continue
            changed_any = True
            out.append(f"! NAMELIST ADDED: &{nm}\n")
            out.append(f"&{nm}\n")
            maxk = max((len(korig) for (_, korig) in params.values()), default=0)
            for _, (v, korig) in params.items():
                out.append(f"    {korig.ljust(maxk)} = {v}  ! added\n")
            out.append("/\n\n")
            continue

        if nm in old_map and nm not in new_map:
            params = old_map[nm]
            if not params:
                continue
            changed_any = True
            out.append(f"! NAMELIST REMOVED: &{nm}\n")
            out.append(f"&{nm}\n")
            maxk = max((len(korig) for (_, korig) in params.values()), default=0)
            for _, (v, korig) in params.items():
                out.append(f"!   {korig.ljust(maxk)} = {v}  ! removed\n")
            out.append("/\n\n")
            continue

        if nm not in new_map or nm not in old_map:
            continue

        old_params = old_map[nm]
        new_params = new_map[nm]

        modified: list[tuple[str, str, str]] = []  # (key_print, new_val, old_val)
        added: list[tuple[str, str]] = []          # (key_print, new_val)
        removed: list[tuple[str, str]] = []        # (key_print, old_val)

        for lk, (new_val, new_key) in new_params.items():
            if lk not in old_params:
                added.append((new_key, new_val))
            else:
                old_val = old_params[lk][0]
                if new_val.strip() != old_val.strip():
                    modified.append((new_key, new_val, old_val))

        for lk, (old_val, old_key) in old_params.items():
            if lk not in new_params:
                removed.append((old_key, old_val))

        if not (modified or added or removed):
            continue

        changed_any = True
        out.append(f"&{nm}\n")
        all_keys = [k for (k, _, _) in modified] + [k for (k, _) in added] + [k for (k, _) in removed]
        maxk = max((len(k) for k in all_keys), default=0)

        for k, nv, ov in modified:
            out.append(f"    {k.ljust(maxk)} = {nv}  ! old: {ov}\n")
        for k, nv in added:
            out.append(f"    {k.ljust(maxk)} = {nv}  ! added\n")
        for k, ov in removed:
            out.append(f"!   {k.ljust(maxk)} = {ov}  ! removed\n")

        out.append("/\n\n")

    if not changed_any:
        out.append("! No namelist parameter changes detected (only formatting may have changed).\n")

    return "".join(out)


def build_difference_unified(old_text: str, new_text: str, *, from_name: str, to_name: str) -> str:
    """Build a standard unified diff string."""
    diff = difflib.unified_diff(
        old_text.splitlines(True),
        new_text.splitlines(True),
        fromfile=from_name,
        tofile=to_name,
    )
    return "".join(diff)


def write_updated_with_artifacts(
    src_path: Path,
    old_text: str,
    new_text: str,
    *,
    dry_run: bool,
    no_backup: bool,
    no_inplace: bool,
    keep_original: bool,
    write_difference: bool,
    difference_style: str,
):
    """Write updated text and helper artifacts.

    - If no_inplace=False: overwrite src_path
    - If no_inplace=True : write updated.<name> and keep src_path untouched

    This version writes helper files into subfolders next to each input file:
      original/original.<name>
      difference/difference.<name>

    (No .bak backups are created.)
    """
    if new_text == old_text:
        print(f"[ok]   {src_path} (no change)")
        return

    if dry_run:
        # For dry-run we only print the unified diff (like original behaviour)
        sys.stdout.write(
            build_difference_unified(old_text, new_text, from_name=str(src_path), to_name=str(src_path) + " (updated)")
        )
        return

    # Helper files are always named from the *source* filename
    if keep_original:
        _artifact_path(src_path, ORIGINAL_PREFIX, subdir=ORIGINAL_DIRNAME).write_text(old_text)

    if write_difference:
        if difference_style == "unified":
            diff_text = build_difference_unified(old_text, new_text, from_name=str(src_path), to_name=str(src_path) + " (updated)")
        else:
            diff_text = build_difference_delta(old_text, new_text, from_name=str(src_path), to_name=str(src_path) + " (updated)")
        _artifact_path(src_path, DIFFERENCE_PREFIX, subdir=DIFFERENCE_DIRNAME).write_text(diff_text)

    # Decide where to write the updated file
    dst_path = src_path if not no_inplace else _prefixed_sibling(src_path, UPDATED_PREFIX)

    dst_path.write_text(new_text)
    if no_inplace:
        print(f"[write] {dst_path}  (kept original untouched)")
    else:
        print(f"[write] {dst_path}")


def _write_text_if_changed(path: Path, new_text: str, *, dry_run: bool, no_backup: bool):
    """Write path if contents differ; supports dry-run. (No .bak backups in this version.)"""
    old_text = ""
    exists = path.exists()
    if exists:
        try:
            old_text = path.read_text()
        except Exception:
            old_text = ""

    if exists and old_text == new_text:
        print(f"[ok]   {path} (no change)")
        return

    if dry_run:
        if exists:
            diff = difflib.unified_diff(
                old_text.splitlines(True),
                new_text.splitlines(True),
                fromfile=str(path),
                tofile=str(path) + " (generated)",
            )
            sys.stdout.writelines(diff)
        else:
            print(f"[gen]  {path} (new file would be created)")
        return

    path.write_text(new_text)
    print(f"[gen]  {path}")


# -------------------- PHONON split generation (existing requirement) ---------

PH_SPLIT_PH_FILENAME = "espresso.ph.in"
PH_SPLIT_DYNMAT_FILENAME = "espresso.dynamat.in"

_INPUTPH_PREFERRED_ORDER = [
    "alpha_mix(1)",
    "amass(1)",
    "asr",
    "epsil",
    "fildyn",
    "ldisp",
    "max_seconds",
    "niter_ph",
    "outdir",
    "prefix",
    "recover",
    "tr2_ph",
    "verbosity",
    "zeu",
]

_DYNMAT_PREFERRED_ORDER = ["asr", "fildyn", "filmol", "filout", "filxsf"]


def build_ph_in_from_phonon_text(phonon_text: str) -> str | None:
    """Build espresso.ph.in (ph.x input) from a combined espresso.phonon.in."""
    params = _extract_namelist_params(phonon_text, "INPUTPH")
    if not params:
        return None

    # Read q1/q2/q3 and remove them from the namelist
    q1 = _qe_float(params.get("q1", ("0.0", "q1"))[0], 0.0)
    q2 = _qe_float(params.get("q2", ("0.0", "q2"))[0], 0.0)
    q3 = _qe_float(params.get("q3", ("0.0", "q3"))[0], 0.0)
    for k in ("q1", "q2", "q3"):
        params.pop(k, None)

    # Enforce Linux-style standard values used elsewhere in this script
    params["outdir"] = (f'"{OUTDIR_OVERRIDE}"', "outdir")
    params["prefix"] = ('"espresso"', "prefix")
    params["fildyn"] = ('"espresso.dyn"', "fildyn")

    params = _reorder_params(params, _INPUTPH_PREFERRED_ORDER)

    title = _extract_control_title(phonon_text) or "Test(Phonon)"

    lines: list[str] = []
    lines.append(f"{title}\n")
    lines.extend(render_new_namelist_block("INPUTPH", params, pseudo_dir_override=PSEUDO_DIR_OVERRIDE, outdir_override=OUTDIR_OVERRIDE))
    # q-point line (format like the attached example)
    lines.append(f"{q1:10.6f} {q2:10.6f} {q3:10.6f}\n")
    return "".join(lines)


def build_dynamat_in_from_phonon_text(phonon_text: str) -> str | None:
    """Build espresso.dynamat.in (dynmat.x input) from a combined espresso.phonon.in."""
    params = _extract_namelist_params(phonon_text, "INPUT_DYNMAT")
    if not params:
        return None

    # Enforce standard filenames (consistent with other templates)
    params["asr"] = ('"crystal"', "asr")
    params["fildyn"] = ('"espresso.dyn"', "fildyn")
    params["filmol"] = ('"espresso.dyn.mold"', "filmol")
    params["filout"] = ('"espresso.dyn.out"', "filout")
    params["filxsf"] = ('"espresso.dyn.axsf"', "filxsf")

    params = _reorder_params(params, _DYNMAT_PREFERRED_ORDER)

    # dynmat.x uses &INPUT (not &INPUT_DYNMAT)
    lines = render_new_namelist_block("INPUT", params, pseudo_dir_override=PSEUDO_DIR_OVERRIDE, outdir_override=OUTDIR_OVERRIDE)
    return "".join(lines)


def generate_phonon_split_files(phonon_file: Path, phonon_text: str, *, dry_run: bool, no_backup: bool):
    """Generate espresso.ph.in and espresso.dynamat.in next to the phonon file."""
    ph_text = build_ph_in_from_phonon_text(phonon_text)
    dyn_text = build_dynamat_in_from_phonon_text(phonon_text)

    if ph_text:
        _write_text_if_changed(phonon_file.with_name(PH_SPLIT_PH_FILENAME), ph_text, dry_run=dry_run, no_backup=no_backup)
    else:
        print(f"[skip] {phonon_file}: cannot generate {PH_SPLIT_PH_FILENAME} (missing &INPUTPH)")

    if dyn_text:
        _write_text_if_changed(phonon_file.with_name(PH_SPLIT_DYNMAT_FILENAME), dyn_text, dry_run=dry_run, no_backup=no_backup)
    else:
        print(f"[skip] {phonon_file}: cannot generate {PH_SPLIT_DYNMAT_FILENAME} (missing &INPUT_DYNMAT)")


# -------------------- PHDISP split generation (new requirement) --------------

PHDISP_PH_FILENAME = "espresso.ph.disp.in"
PHDISP_Q2R_FILENAME = "espresso.q2r.in"
PHDISP_PHDOS_FILENAME = "espresso.phdos.in"
PHDISP_PHBAND_FILENAME = "espresso.phband.in"

_INPUTPH_DISP_PREFERRED_ORDER = [
    "alpha_mix(1)",
    "amass(1)",
    "fildyn",
    "ldisp",
    "max_seconds",
    "niter_ph",
    "nq1",
    "nq2",
    "nq3",
    "outdir",
    "prefix",
    "recover",
    "tr2_ph",
    "verbosity",
]

_Q2R_PREFERRED_ORDER = ["fildyn", "flfrc", "zasr"]

_MATDYN_DOS_PREFERRED_ORDER = [
    "amass(1)",
    "asr",
    "deltae",
    "dos",
    "fldos",
    "flfrc",
    "flfrq",
    "flvec",
    "nk1",
    "nk2",
    "nk3",
    "nosym",
]

_MATDYN_BAND_PREFERRED_ORDER = [
    "amass(1)",
    "asr",
    "fldos",
    "flfrc",
    "flfrq",
    "flvec",
    "q_in_band_form",
]


@dataclass(frozen=True)
class Vec3:
    x: float
    y: float
    z: float

    def __add__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __mul__(self, s: float) -> "Vec3":
        return Vec3(self.x * s, self.y * s, self.z * s)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


def _dot(a: Vec3, b: Vec3) -> float:
    return a.x * b.x + a.y * b.y + a.z * b.z


def _system_get_length_params(system_params: "OrderedDict[str, tuple[str, str]]") -> tuple[float, float, float, float]:
    """Return (ibrav, a, b, c, alat).

    Units are kept consistent with what is provided (angstrom or bohr). We only need
    ratios and internal consistency for k-point conversion.

    Supported keys:
      - a, b, c (angstrom)
      - celldm(1..3) (bohr, with celldm(2)=b/a, celldm(3)=c/a)

    Returns:
      (ibrav_int, a_len, b_len, c_len, alat)
    """
    def getf(key: str) -> float | None:
        if key.lower() not in system_params:
            return None
        return _qe_float(system_params[key.lower()][0], None)  # type: ignore[arg-type]

    ibrav_val = int(round(getf("ibrav") or 0.0))

    a = getf("a")
    b = getf("b")
    c = getf("c")

    celldm1 = getf("celldm(1)")
    celldm2 = getf("celldm(2)")
    celldm3 = getf("celldm(3)")

    if a is None and celldm1 is not None:
        a = celldm1
    if a is None:
        raise ValueError("Cannot determine lattice parameter 'a' (need a=... or celldm(1)=...).")

    # For QE, alat is celldm(1) or a
    alat = a

    if b is None and celldm2 is not None:
        b = a * celldm2
    if c is None and celldm3 is not None:
        c = a * celldm3

    # If still missing, assume b=a or c=a where appropriate
    b = b if b is not None else a
    c = c if c is not None else a

    return ibrav_val, a, b, c, alat


def _direct_lattice_vectors_from_ibrav(ibrav: int, a: float, b: float, c: float) -> tuple[Vec3, Vec3, Vec3]:
    """Direct lattice vectors in Cartesian coordinates for a subset of QE ibrav values.

    Supported:
      1 (cubic P), 2 (cubic F), 3 (cubic I), 4 (hexagonal), 6 (tetragonal P), 8 (orthorhombic P)

    Returns primitive vectors (a1,a2,a3).
    """
    ib = abs(int(ibrav))
    if ib == 1:
        return Vec3(a, 0.0, 0.0), Vec3(0.0, a, 0.0), Vec3(0.0, 0.0, a)
    if ib == 2:
        return Vec3(0.0, a / 2.0, a / 2.0), Vec3(a / 2.0, 0.0, a / 2.0), Vec3(a / 2.0, a / 2.0, 0.0)
    if ib == 3:
        return Vec3(-a / 2.0, a / 2.0, a / 2.0), Vec3(a / 2.0, -a / 2.0, a / 2.0), Vec3(a / 2.0, a / 2.0, -a / 2.0)
    if ib == 4:
        # Hexagonal
        return (
            Vec3(a, 0.0, 0.0),
            Vec3(-a / 2.0, a * math.sqrt(3.0) / 2.0, 0.0),
            Vec3(0.0, 0.0, c),
        )
    if ib == 6:
        return Vec3(a, 0.0, 0.0), Vec3(0.0, a, 0.0), Vec3(0.0, 0.0, c)
    if ib == 8:
        return Vec3(a, 0.0, 0.0), Vec3(0.0, b, 0.0), Vec3(0.0, 0.0, c)

    raise ValueError(f"Unsupported ibrav={ibrav} for automatic Q_POINTS label conversion. Supported: 1,2,3,4,6,8")


def _reciprocal_vectors_tpiba(a1: Vec3, a2: Vec3, a3: Vec3, alat: float) -> tuple[Vec3, Vec3, Vec3]:
    """Return reciprocal lattice vectors in *tpiba* units (i.e., divided by 2π/alat).

    b_i(tpiba) = b_i / (2π/alat) = alat * (a_j × a_k) / V
    where V = a1 · (a2 × a3)
    """
    v = _dot(a1, _cross(a2, a3))
    if abs(v) < 1e-12:
        raise ValueError("Lattice vectors are degenerate (volume ~ 0).")

    b1p = _cross(a2, a3) * (alat / v)
    b2p = _cross(a3, a1) * (alat / v)
    b3p = _cross(a1, a2) * (alat / v)
    return b1p, b2p, b3p


def _norm_q_label(label: str) -> str:
    """Normalize Q-point labels used by NanoLabo/QE-like inputs."""
    s = label.strip()
    if not s:
        return s

    # common Gamma spellings
    if s in {"gG", "G", "GG", "Γ", "Gamma", "GAMMA", "\u0393"}:
        return "G"

    # Replace unicode Gamma if embedded
    s = s.replace("Γ", "G").replace("\u0393", "G")

    # Keep simple alphanumerics, uppercase
    return s.upper()


# Fractional coordinates in reciprocal basis (b1,b2,b3) for common Bravais lattices.
# These match the conventional high-symmetry points for the *primitive* cell.
_SPECIAL_POINTS_FRAC: dict[int, dict[str, tuple[float, float, float]]] = {
    # ibrav=1: simple cubic (cP)
    1: {
        "G": (0.0, 0.0, 0.0),
        "X": (0.5, 0.0, 0.0),
        "M": (0.5, 0.5, 0.0),
        "R": (0.5, 0.5, 0.5),
    },
    # ibrav=2: fcc (cF) (QE primitive vectors)
    2: {
        "G": (0.0, 0.0, 0.0),
        "X": (0.0, 0.5, 0.5),
        "W": (0.25, 0.5, 0.75),
        "K": (0.375, 0.375, 0.75),
        "L": (0.5, 0.5, 0.5),
        "U": (0.25, 0.625, 0.625),
    },
    # ibrav=3: bcc (cI) (QE primitive vectors)
    3: {
        "G": (0.0, 0.0, 0.0),
        # These fractional coords reproduce the conventional H/N/P points once converted to tpiba.
        # H -> (0,0,1) ; N -> (0,0.5,0) ; P -> (0.25,0.25,0.25)
        "H": (0.5, 0.5, -0.5),
        "N": (0.25, -0.25, 0.25),
        "P": (0.125, 0.125, 0.125),
    },
    # ibrav=4: hexagonal (hP)
    4: {
        "G": (0.0, 0.0, 0.0),
        "M": (0.5, 0.0, 0.0),
        "K": (1.0 / 3.0, 1.0 / 3.0, 0.0),
        "A": (0.0, 0.0, 0.5),
        "L": (0.5, 0.0, 0.5),
        "H": (1.0 / 3.0, 1.0 / 3.0, 0.5),
    },
    # ibrav=6: tetragonal (tP)
    6: {
        "G": (0.0, 0.0, 0.0),
        "X": (0.5, 0.0, 0.0),
        "M": (0.5, 0.5, 0.0),
        "Z": (0.0, 0.0, 0.5),
        "R": (0.5, 0.0, 0.5),
        "A": (0.5, 0.5, 0.5),
    },
    # ibrav=8: orthorhombic (oP)
    8: {
        "G": (0.0, 0.0, 0.0),
        "X": (0.5, 0.0, 0.0),
        "Y": (0.0, 0.5, 0.0),
        "Z": (0.0, 0.0, 0.5),
        "S": (0.5, 0.5, 0.0),
        "R": (0.5, 0.0, 0.5),
        "T": (0.0, 0.5, 0.5),
        "U": (0.5, 0.5, 0.5),
    },
}


def _label_to_tpiba_xyz(label: str, *, ibrav: int, b1p: Vec3, b2p: Vec3, b3p: Vec3) -> Vec3:
    """Convert a special-point label to a q-vector in tpiba Cartesian coordinates."""
    ib = abs(int(ibrav))
    lab = _norm_q_label(label)

    if lab == "G":
        return Vec3(0.0, 0.0, 0.0)

    if ib not in _SPECIAL_POINTS_FRAC:
        raise ValueError(f"No label mapping implemented for ibrav={ibrav}.")

    mapping = _SPECIAL_POINTS_FRAC[ib]
    if lab not in mapping:
        raise ValueError(f"Unknown special point label '{label}' for ibrav={ibrav}.")

    f1, f2, f3 = mapping[lab]
    q = b1p * f1 + b2p * f2 + b3p * f3

    # Match NanoLabo-like convention for fcc shown in your screenshot:
    # flip x -> -x.
    if ib == 2:
        q = Vec3(-q.x, q.y, q.z)

    return q


def _extract_q_points_section(text: str) -> tuple[int, list[tuple[str, int]]]:
    """Extract Q_POINTS section as (N, [(token, nseg), ...]).

    token is either a label (e.g. "X") or a numeric triple string (first token of a numeric line).

    We keep the original first token as string so we can decide numeric vs label later.
    """
    lines = text.splitlines()
    idx = None
    for i, ln in enumerate(lines):
        if ln.strip().upper().startswith("Q_POINTS"):
            idx = i
            break
    if idx is None:
        raise ValueError("No Q_POINTS section found.")

    # Next non-empty line is N
    j = idx + 1
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j >= len(lines):
        raise ValueError("Q_POINTS section is incomplete (missing count line).")

    try:
        n = int(lines[j].strip().split()[0])
    except Exception as e:
        raise ValueError(f"Invalid Q_POINTS count line: '{lines[j]}'") from e

    entries: list[tuple[str, int]] = []
    k = j + 1
    while k < len(lines) and len(entries) < n:
        ln = lines[k].strip()
        k += 1
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 2:
            continue
        token = parts[0]
        try:
            nseg = int(parts[-1])
        except Exception:
            # If can't parse, skip line
            continue
        entries.append((token, nseg))

    if len(entries) != n:
        raise ValueError(f"Q_POINTS section expected {n} entries but found {len(entries)}.")

    return n, entries


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def _format_q_line(q: Vec3, nseg: int) -> str:
    # Match the style in your screenshot: 6 decimals, one space between columns.
    return f"{q.x:10.6f} {q.y:10.6f} {q.z:10.6f} {nseg:d}\n"


def build_ph_disp_in_from_phdisp_text(phdisp_text: str) -> str | None:
    """Build espresso.ph.disp.in from a combined espresso.phdisp.in."""
    params = _extract_namelist_params(phdisp_text, "INPUTPH")
    if not params:
        return None

    # Standardize
    params["outdir"] = (f'"{OUTDIR_OVERRIDE}"', "outdir")
    params["prefix"] = ('"espresso"', "prefix")
    params["fildyn"] = ('"espresso.dyn"', "fildyn")
    params["ldisp"] = (".TRUE.", "ldisp")

    params = _reorder_params(params, _INPUTPH_DISP_PREFERRED_ORDER)

    title = _extract_control_title(phdisp_text) or "Test(PhDisp)"
    # Make it look like your screenshot
    title = title.replace("PhDisp", "Ph.Disp.")

    out = []
    out.append(f"{title}\n")
    out.extend(render_new_namelist_block("INPUTPH", params, pseudo_dir_override=PSEUDO_DIR_OVERRIDE, outdir_override=OUTDIR_OVERRIDE))
    out.append("\n")
    return "".join(out)


def build_q2r_in_from_phdisp_text(phdisp_text: str) -> str | None:
    params = _extract_namelist_params(phdisp_text, "INPUT_Q2R")
    if not params:
        return None

    # Keep only real q2r.x keys (drop any NanoLabo helper tags like "$foo")
    q2r_allowed = {"fildyn", "flfrc", "zasr"}
    params = OrderedDict((k, v) for k, v in params.items() if k in q2r_allowed)

    params["fildyn"] = ('"espresso.dyn"', "fildyn")
    params["flfrc"] = ('"espresso.ifc"', "flfrc")
    params["zasr"] = ('"crystal"', "zasr")

    params = _reorder_params(params, _Q2R_PREFERRED_ORDER)

    # q2r.x uses &INPUT
    out = render_new_namelist_block("INPUT", params, pseudo_dir_override=PSEUDO_DIR_OVERRIDE, outdir_override=OUTDIR_OVERRIDE)
    out.append("\n")
    return "".join(out)


def build_phdos_in_from_phdisp_text(phdisp_text: str) -> str | None:
    params = _extract_namelist_params(phdisp_text, "INPUT_MATDYN_DOS")
    if not params:
        return None

    # Keep only valid matdyn.x DOS keys (drop NanoLabo helper tags)
    dos_allowed = {
        "amass(1)",
        "asr",
        "deltae",
        "dos",
        "fldos",
        "flfrc",
        "flfrq",
        "flvec",
        "nk1",
        "nk2",
        "nk3",
        "nosym",
    }
    params = OrderedDict((k, v) for k, v in params.items() if k in dos_allowed)

    params["asr"] = ('"crystal"', "asr")
    params["flfrc"] = ('"espresso.ifc"', "flfrc")
    params["fldos"] = ('"espresso.phdos"', "fldos")
    params["flvec"] = ('"espresso.phdos.modes"', "flvec")

    params = _reorder_params(params, _MATDYN_DOS_PREFERRED_ORDER)

    out = render_new_namelist_block("INPUT", params, pseudo_dir_override=PSEUDO_DIR_OVERRIDE, outdir_override=OUTDIR_OVERRIDE)
    out.append("\n")
    return "".join(out)


def build_phband_in_from_phdisp_text(phdisp_text: str) -> str | None:
    params = _extract_namelist_params(phdisp_text, "INPUT_MATDYN_BAND")
    if not params:
        return None

    # Keep only valid matdyn.x band keys (drop NanoLabo helper tags)
    band_allowed = {
        "amass(1)",
        "asr",
        "fldos",
        "flfrc",
        "flfrq",
        "flvec",
        "q_in_band_form",
    }
    params = OrderedDict((k, v) for k, v in params.items() if k in band_allowed)

    params["asr"] = ('"crystal"', "asr")
    params["flfrc"] = ('"espresso.ifc"', "flfrc")
    params["flfrq"] = ('"espresso.freq"', "flfrq")
    params["flvec"] = ('"espresso.freq.modes"', "flvec")
    params["q_in_band_form"] = (".TRUE.", "q_in_band_form")

    # Ensure fldos exists (as empty string) like your screenshot
    if "fldos" not in params:
        params["fldos"] = ('""', "fldos")

    params = _reorder_params(params, _MATDYN_BAND_PREFERRED_ORDER)

    # Extract Q_POINTS and convert
    n, entries = _extract_q_points_section(phdisp_text)

    # Determine lattice mapping info
    sys_params = _extract_namelist_params(phdisp_text, "SYSTEM")
    if not sys_params:
        raise ValueError("Cannot convert Q_POINTS labels without &SYSTEM (need ibrav and lattice parameters).")

    ibrav, a_len, b_len, c_len, alat = _system_get_length_params(sys_params)

    a1, a2, a3 = _direct_lattice_vectors_from_ibrav(ibrav, a_len, b_len, c_len)
    b1p, b2p, b3p = _reciprocal_vectors_tpiba(a1, a2, a3, alat)

    q_lines: list[str] = []
    q_lines.append(f"{n}\n")

    for token, nseg in entries:
        # numeric format? token is first column; numeric lines must have 3 floats, so token alone isn't enough.
        # If token is numeric, we expect the original line had 3 floats, but _extract_q_points_section
        # only kept the first token. So: if token is float, assume the Q_POINTS section is already numeric
        # and re-parse the whole section as numeric.
        if _is_float(token):
            # Fall back: re-read raw numeric q-point lines
            # (This happens if user writes Q_POINTS in numeric x y z n format.)
            lines = phdisp_text.splitlines()
            start = next(i for i, ln in enumerate(lines) if ln.strip().upper().startswith("Q_POINTS"))
            # find n line
            j = start + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            j += 1  # first entry line
            q_lines = [f"{n}\n"]
            got = 0
            while j < len(lines) and got < n:
                ln = lines[j].strip()
                j += 1
                if not ln:
                    continue
                parts = ln.split()
                if len(parts) < 4:
                    continue
                if not (_is_float(parts[0]) and _is_float(parts[1]) and _is_float(parts[2])):
                    continue
                try:
                    nseg2 = int(parts[3])
                except Exception:
                    continue
                q = Vec3(float(parts[0]), float(parts[1]), float(parts[2]))
                q_lines.append(_format_q_line(q, nseg2))
                got += 1
            if got != n:
                raise ValueError(f"Numeric Q_POINTS: expected {n} lines but got {got}.")
            break

        q = _label_to_tpiba_xyz(token, ibrav=ibrav, b1p=b1p, b2p=b2p, b3p=b3p)
        q_lines.append(_format_q_line(q, nseg))

    out = []
    out.extend(render_new_namelist_block("INPUT", params, pseudo_dir_override=PSEUDO_DIR_OVERRIDE, outdir_override=OUTDIR_OVERRIDE))
    out.append("\n")
    out.extend(q_lines)
    out.append("\n")
    return "".join(out)


def generate_phdisp_split_files(phdisp_file: Path, phdisp_text: str, *, dry_run: bool, no_backup: bool):
    """Generate the 4 phonon-dispersion helper files next to espresso.phdisp.in."""
    ph_disp_text = build_ph_disp_in_from_phdisp_text(phdisp_text)
    q2r_text = build_q2r_in_from_phdisp_text(phdisp_text)
    phdos_text = build_phdos_in_from_phdisp_text(phdisp_text)
    phband_text = build_phband_in_from_phdisp_text(phdisp_text)

    if ph_disp_text:
        _write_text_if_changed(phdisp_file.with_name(PHDISP_PH_FILENAME), ph_disp_text, dry_run=dry_run, no_backup=no_backup)
    else:
        print(f"[skip] {phdisp_file}: cannot generate {PHDISP_PH_FILENAME} (missing &INPUTPH)")

    if q2r_text:
        _write_text_if_changed(phdisp_file.with_name(PHDISP_Q2R_FILENAME), q2r_text, dry_run=dry_run, no_backup=no_backup)
    else:
        print(f"[skip] {phdisp_file}: cannot generate {PHDISP_Q2R_FILENAME} (missing &INPUT_Q2R)")

    if phdos_text:
        _write_text_if_changed(phdisp_file.with_name(PHDISP_PHDOS_FILENAME), phdos_text, dry_run=dry_run, no_backup=no_backup)
    else:
        print(f"[skip] {phdisp_file}: cannot generate {PHDISP_PHDOS_FILENAME} (missing &INPUT_MATDYN_DOS)")

    if phband_text:
        _write_text_if_changed(phdisp_file.with_name(PHDISP_PHBAND_FILENAME), phband_text, dry_run=dry_run, no_backup=no_backup)
    else:
        print(f"[skip] {phdisp_file}: cannot generate {PHDISP_PHBAND_FILENAME} (missing &INPUT_MATDYN_BAND or Q_POINTS)")



# -------------------- PP (post-processing) split generation from SCF ---------

def _parse_plot_num_list(val: str) -> list[int]:
    """Parse plot_num that may look like 0, "0|1", "0,1", etc. into a list of ints."""
    v = _unquote(val)
    parts = re.split(r"[|,\s]+", v.strip())
    nums: list[int] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        try:
            nums.append(int(part))
        except Exception:
            pass

    # De-duplicate while preserving order
    out: list[int] = []
    for n in nums:
        if n not in out:
            out.append(n)
    return out


def build_pp_variant_from_scf_text(scf_text: str, *, plot_num: int, fileout: str) -> str:
    """Return a copy of the SCF input text but with &INPUTPP/plot_num and &PLOT/fileout replaced.

    This keeps the *full espresso.scf.in format* (CONTROL/SYSTEM/ELECTRONS/K_POINTS/ATOMIC_* etc),
    only touching those two keys.
    """
    blocks = split_into_blocks(scf_text)
    out_blocks = []

    for b in blocks:
        if b["type"] == "namelist" and b["name"] == "INPUTPP":
            desired = OrderedDict([("plot_num", (str(plot_num), "plot_num"))])
            new_lines = update_namelist_block(
                b["lines"],
                desired,
                name_upper="INPUTPP",
                pseudo_dir_override=PSEUDO_DIR_OVERRIDE,
                outdir_override=OUTDIR_OVERRIDE,
                path_keys=PATH_KEYS,
            )
            out_blocks.append({"type": "namelist", "name": "INPUTPP", "lines": new_lines})
        elif b["type"] == "namelist" and b["name"] == "PLOT":
            desired = OrderedDict([("fileout", (f'"{fileout}"', "fileout"))])
            new_lines = update_namelist_block(
                b["lines"],
                desired,
                name_upper="PLOT",
                pseudo_dir_override=PSEUDO_DIR_OVERRIDE,
                outdir_override=OUTDIR_OVERRIDE,
                path_keys=PATH_KEYS,
            )
            out_blocks.append({"type": "namelist", "name": "PLOT", "lines": new_lines})
        else:
            out_blocks.append(b)

    out_text = "".join("".join(b["lines"]) for b in out_blocks)
    out_text = out_text.replace("\r\n", "\n").replace("\r", "\n")
    if not out_text.endswith("\n"):
        out_text += "\n"
    return out_text


def _render_minimal_pp_input(prefix: str, outdir: str, plot_num: int, fileout: str) -> str:
    """Render a clean minimal pp.x input (INPUTPP + PLOT).

    This is used when your SCF file does *not* already contain &INPUTPP and &PLOT blocks.
    """
    filplot = f"{prefix}.pp"
    return f"""! Auto-generated pp.x input
&INPUTPP
    prefix         = '{prefix}'
    outdir         = '{outdir}'
    filplot        = '{filplot}'
    plot_num       = {plot_num}
    spin_component = 0
/

&PLOT
    iflag         = 3
    output_format = 6
    fileout       = '{fileout}'
/
"""


def generate_pp_inputs_from_scf(scf_file: Path, scf_text: str, *, dry_run: bool, no_backup: bool):
    """Generate pp.x helper inputs from an SCF input.

    Creates (next to the SCF file):
      - <prefix>.pp.chg.in  (plot_num=0, fileout=<prefix>.chg.cube)
      - <prefix>.pp.pot.in  (plot_num=1, fileout=<prefix>.pot.cube)

    If the SCF file already contains both &INPUTPP and &PLOT namelists, we reuse those
    blocks and only change plot_num + fileout. Otherwise, we write clean minimal
    pp.x templates.

    Returns a list of created/updated file paths.
    """

    prefix, outdir = _get_prefix_outdir_from_control(scf_text)
    prefix = prefix or "espresso"
    outdir = outdir or OUTDIR_OVERRIDE or "./tmp"

    has_blocks = ("&INPUTPP" in scf_text.upper()) and ("&PLOT" in scf_text.upper())

    created: list[Path] = []
    for pn, fileout_suffix, out_name in [
        (0, "chg", f"{prefix}.pp.chg.in"),
        (1, "pot", f"{prefix}.pp.pot.in"),
    ]:
        fileout = f"{prefix}.{fileout_suffix}.cube"
        out_path = scf_file.with_name(out_name)

        if has_blocks:
            new_text = build_pp_variant_from_scf_text(scf_text, plot_num=pn, fileout=fileout)
        else:
            new_text = _render_minimal_pp_input(prefix, outdir, plot_num=pn, fileout=fileout)

        _write_text_if_changed(out_path, new_text, dry_run=dry_run, no_backup=no_backup)
        created.append(out_path)

    return created


# -------------------- FATBAND helper input generation -------------------------

FATBAND_PROJWFC_FILENAME = "espresso.fatband.projwfc.in"
FATBAND_BANDSX_FILENAME = "espresso.fatband.bandsx.in"
FATBAND_PLOTBAND_FILENAME = "espresso.fatband.plotband.in"
FATBAND_README_FILENAME = "espresso.fatband.README.txt"


def _get_prefix_outdir_from_control(text: str) -> tuple[str, str]:
    """Return (prefix, outdir) from &CONTROL (with fallbacks)."""
    ctl = _extract_namelist_params(text, "CONTROL") or OrderedDict()
    prefix = _unquote(ctl.get("prefix", ('"espresso"', "prefix"))[0]) if "prefix" in ctl else "espresso"
    outdir = _unquote(ctl.get("outdir", (f'"{OUTDIR_OVERRIDE}"', "outdir"))[0]) if "outdir" in ctl else OUTDIR_OVERRIDE
    return prefix, outdir


def generate_fatband_inputs_from_band(
    band_file: Path,
    band_text: str,
    *,
    dry_run: bool,
    no_backup: bool,
):
    """Generate minimal projwfc.x / bands.x / plotband.x template inputs for fat bands.

    These are *templates*: you will still need to edit the plotband input (wfc indices)
    and provide the correct Fermi energy for your system.
    """
    prefix, outdir = _get_prefix_outdir_from_control(band_text)

    projwfc_text = f"""&PROJWFC
    prefix = '{prefix}',
    outdir = '{outdir}',
    lsym = .FALSE.,
    kresolveddos = .true.,
    DeltaE = 0.01,
    ngauss = 0,
    degauss = 0.01,
    filpdos = '{prefix}.k',
    filproj = '{prefix}.proj'
/
"""

    bandsx_text = f"""&BANDS
    prefix = '{prefix}',
    outdir = '{outdir}',
    lsym   = .TRUE.,
    filband = '{prefix}.bands.dat'
/
"""

    # NOTE: plotband.x is line-based input (not a namelist).
    # Line 2 (wfc indices) MUST be edited by the user.
    plotband_text = "\n".join([
        f"{prefix}.bands.dat",
        "1",               # <-- EDIT: atomic wavefunction indices to project (e.g. '11 12')
        "-10 10",           # energy window (Emin Emax)
        f"{prefix}.fatband",
        f"{prefix}.fatband.ps",
        "0.0",             # <-- EDIT: Fermi energy (Ry or eV depending on your plotband.x build)
        "2.0 0.0",         # (scale) (efermi) for shifting
        "",
    ])

    readme = f"""Fat band helper inputs generated by QE_up

Files:
  - {FATBAND_PROJWFC_FILENAME}   : input for projwfc.x (writes projections)
  - {FATBAND_BANDSX_FILENAME}    : input for bands.x  (writes {prefix}.bands.dat)
  - {FATBAND_PLOTBAND_FILENAME}  : input for plotband.x (YOU MUST EDIT WFC INDICES + FERMI)

Typical workflow (manual):
  1) pw.x scf      -> produces charge density in outdir
  2) pw.x bands    -> band eigenvalues on a k-path
  3) projwfc.x < {FATBAND_PROJWFC_FILENAME}
       - check which file is produced (often something like: {prefix}.proj.projwfc_up)
  4) bands.x  < {FATBAND_BANDSX_FILENAME}
       - produces {prefix}.bands.dat
  5) Link projection file to what plotband expects:
       ln -s <projection_file_from_step3>  {prefix}.bands.dat.proj
  6) EDIT {FATBAND_PLOTBAND_FILENAME}:
       - line 2: atomic wavefunction indices (from projwfc.x stdout)
       - line 6: correct Fermi energy
  7) plotband.x < {FATBAND_PLOTBAND_FILENAME}

Notes:
  - For SOC/noncolin runs, you need fully-relativistic pseudopotentials.
  - For k-path runs, projwfc.x usually works better with lsym = .FALSE.
"""

    _write_text_if_changed(band_file.with_name(FATBAND_PROJWFC_FILENAME), projwfc_text, dry_run=dry_run, no_backup=no_backup)
    _write_text_if_changed(band_file.with_name(FATBAND_BANDSX_FILENAME), bandsx_text, dry_run=dry_run, no_backup=no_backup)
    _write_text_if_changed(band_file.with_name(FATBAND_PLOTBAND_FILENAME), plotband_text, dry_run=dry_run, no_backup=no_backup)
    _write_text_if_changed(band_file.with_name(FATBAND_README_FILENAME), readme, dry_run=dry_run, no_backup=no_backup)


# -------------------- BANDS (non-fat) helper input generation ----------------

BANDSX_FILENAME = "espresso.bandsx.in"
PLOTBAND_FILENAME = "espresso.plotband.in"
KPDOS_FILENAME = "espresso.kpdos.in"


def _write_text_if_missing(path: Path, new_text: str, *, dry_run: bool, no_backup: bool):
    """Write file only if it does not exist (safer for user-edited helper inputs)."""
    if path.exists():
        print(f"[ok]   {path} (exists, not overwriting)")
        return
    _write_text_if_changed(path, new_text, dry_run=dry_run, no_backup=no_backup)


def generate_band_helpers_from_band(
    band_file: Path,
    band_text: str,
    *,
    dry_run: bool,
    no_backup: bool,
):
    """Generate helper templates for the standard BANDS + kPDOS workflow.

    Files generated (if missing):
      - espresso.bandsx.in   : input for bands.x
      - espresso.plotband.in : input for plotband.x (standard, non-projected)
      - espresso.kpdos.in    : input for projwfc.x with kresolveddos=.true.

    NOTE: These are templates; you may want to adjust energy ranges and smearing.
    """
    prefix, outdir = _get_prefix_outdir_from_control(band_text)

    # Try to get filband from an existing &BANDS block (after template update it may exist)
    bparams = _extract_namelist_params(band_text, "BANDS") or OrderedDict()
    if "filband" in bparams:
        filband = _unquote(bparams["filband"][0])
    else:
        filband = f"{prefix}.bands.dat"

    bandsx_text = f"""&BANDS
    prefix = '{prefix}',
    outdir = '{outdir}',
    lsym   = .TRUE.,
    filband = '{filband}',
/
"""

    plotband_text = "\n".join([
        filband,
        "-10 10",
        f"{prefix}.bands",
        f"{prefix}.bands.ps",
        "0.0",
        "2.0 0.0",
        "",
    ])

    kpdos_text = f"""&PROJWFC
    prefix = '{prefix}',
    outdir = '{outdir}',
    kresolveddos = .true.,
    lsym = .false.,
    DeltaE = 0.01,
    ngauss = 0,
    degauss = 0.01,
    filpdos = '{prefix}.k',
/
"""

    _write_text_if_missing(band_file.with_name(BANDSX_FILENAME), bandsx_text, dry_run=dry_run, no_backup=no_backup)
    _write_text_if_missing(band_file.with_name(PLOTBAND_FILENAME), plotband_text, dry_run=dry_run, no_backup=no_backup)
    _write_text_if_missing(band_file.with_name(KPDOS_FILENAME), kpdos_text, dry_run=dry_run, no_backup=no_backup)



# -------------------- FERMI SURFACE helper generation ------------------------

FS_BAND_FILENAME = "espresso.fs.band.in"
FS_FSX_FILENAME = "espresso.fs.in"
FS_PROJ_FILENAME = "espresso.fs.proj.in"

DEFAULT_FS_KGRID = "30 30 30 0 0 0"  # edit or override in the file later


def _replace_k_points_with_automatic(text: str, k_grid: str) -> str:
    """Replace the first K_POINTS block with an 'automatic' uniform grid.

    Supports:
      - K_POINTS automatic / {automatic}
      - K_POINTS gamma
      - K_POINTS [crystal|tpiba|...], where the next line is an integer count.
    """
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    replaced = False

    while i < len(lines):
        line = lines[i]
        if not replaced and re.match(r"^\s*K_POINTS\b", line, flags=re.IGNORECASE):
            tokens = line.strip().split()
            mode = ""
            if len(tokens) >= 2:
                mode = tokens[1].strip().strip("{}").lower()

            # Determine how many lines to skip in the original block
            j = i + 1
            if mode == "automatic":
                # one extra line: mesh
                if j < len(lines):
                    j += 1
            elif mode == "gamma":
                # no extra lines
                pass
            else:
                # assume explicit list: next line is N, followed by N lines
                if j < len(lines):
                    try:
                        n = int(lines[j].split()[0])
                        j = j + 1 + n
                    except Exception:
                        # unknown format, only replace the header line
                        pass

            out.append("K_POINTS automatic")
            out.append(f" {k_grid}")
            replaced = True
            i = j
            continue

        out.append(line)
        i += 1

    if not replaced:
        # append at end
        if out and out[-1].strip() != "":
            out.append("")
        out.append("K_POINTS automatic")
        out.append(f" {k_grid}")

    return "\n".join(out).rstrip() + "\n"


def build_fs_band_in_from_scf_text(scf_text: str, *, k_grid: str = DEFAULT_FS_KGRID) -> str:
    """Build a *valid* pw.x dense-uniform-k input for Fermi-surface tools.

    Key differences vs SCF:
      - calculation='nscf'
      - occupations='tetrahedra' (recommended for reliable Ef)
      - K_POINTS automatic dense unshifted mesh
      - strips pp.x-only namelists (&INPUTPP / &PLOT) if present

    We keep everything else (cell/atoms/etc.) from the SCF input.
    """
    blocks = split_into_blocks(scf_text)
    out_blocks = []

    for b in blocks:
        if b["type"] != "namelist":
            out_blocks.append(b)
            continue

        name_upper = b["name"].upper()
        if name_upper in {"INPUTPP", "PLOT"}:
            # pp.x namelists must NOT be in pw.x inputs
            continue

        if name_upper == "CONTROL":
            desired = OrderedDict([("calculation", ("'nscf'", "calculation"))])
            new_lines = update_namelist_block(
                b["lines"],
                desired,
                name_upper=name_upper,
                pseudo_dir_override=PSEUDO_DIR_OVERRIDE,
                outdir_override=OUTDIR_OVERRIDE,
                path_keys=PATH_KEYS,
            )
            out_blocks.append({"type": "namelist", "name": b["name"], "lines": new_lines})
            continue

        if name_upper == "SYSTEM":
            desired = OrderedDict([("occupations", ("'tetrahedra'", "occupations"))])
            new_lines = update_namelist_block(
                b["lines"],
                desired,
                name_upper=name_upper,
                pseudo_dir_override=PSEUDO_DIR_OVERRIDE,
                outdir_override=OUTDIR_OVERRIDE,
                path_keys=PATH_KEYS,
            )
            out_blocks.append({"type": "namelist", "name": b["name"], "lines": new_lines})
            continue

        out_blocks.append(b)

    # Rebuild text
    out_lines: list[str] = []
    for b in out_blocks:
        out_lines.extend(b["lines"])
        if out_lines and out_lines[-1].strip() != "":
            out_lines.append("")

    txt = "\n".join(out_lines).rstrip() + "\n"
    txt = _replace_k_points_with_automatic(txt, k_grid)

    header = (
        "! Auto-generated from espresso.scf.in for Fermi-surface tools\n"
        f"! Default grid: {k_grid}  (edit K_POINTS if needed)\n"
    )
    return header + txt


def _render_fs_x_input(prefix: str, outdir: str) -> str:
    return (
        "! fs.x input (BXSF for XCrySDen)\n"
        "&fermi\n"
        f"    prefix = '{prefix}'\n"
        f"    outdir = '{outdir}'\n"
        "/\n"
    )


def _render_fs_proj_input(prefix: str, outdir: str) -> str:
    return (
        "! projwfc.x + fermi_proj.x input\n"
        "! 1) Run projwfc.x first. Inspect projwfc output (grep 'state') to find the WFC indices.\n"
        "! 2) Edit the two lines at the bottom for fermi_proj.x selection.\n"
        "&projwfc\n"
        f"    prefix = '{prefix}'\n"
        f"    outdir = '{outdir}'\n"
        "/\n"
        "1\n"
        "1\n"
    )


def generate_fermi_surface_helpers_from_scf(
    scf_file: Path,
    scf_text: str,
    *,
    dry_run: bool,
    no_backup: bool,
    k_grid: str = DEFAULT_FS_KGRID,
) -> list[Path]:
    """Generate Fermi-surface workflow helper inputs next to an SCF input.

    Creates (or repairs) in the same directory as the SCF:
      - espresso.fs.band.in   (pw.x nscf on dense uniform grid)
      - espresso.fs.in        (fs.x)
      - espresso.fs.proj.in   (projwfc.x + fermi_proj.x)
    """
    created: list[Path] = []
    prefix, outdir = _get_prefix_outdir_from_control(scf_text)
    prefix = prefix or "espresso"
    outdir = outdir or OUTDIR_OVERRIDE or "./tmp"

    # 1) Dense uniform-grid pw.x input
    fs_band_path = scf_file.with_name(FS_BAND_FILENAME)
    fs_band_text = build_fs_band_in_from_scf_text(scf_text, k_grid=k_grid)

    if fs_band_path.exists():
        try:
            existing = fs_band_path.read_text(errors="replace")
        except Exception:
            existing = ""
        looks_incomplete = ("ATOMIC_SPECIES" not in existing.upper()) or ("ATOMIC_POSITIONS" not in existing.upper())
        if looks_incomplete:
            _write_text_if_changed(fs_band_path, fs_band_text, dry_run=dry_run, no_backup=no_backup)
            created.append(fs_band_path)
    else:
        _write_text_if_changed(fs_band_path, fs_band_text, dry_run=dry_run, no_backup=no_backup)
        created.append(fs_band_path)

    # 2) fs.x input
    fsx_path = scf_file.with_name(FS_FSX_FILENAME)
    if _write_text_if_missing(fsx_path, _render_fs_x_input(prefix, outdir), dry_run=dry_run, no_backup=no_backup):
        created.append(fsx_path)

    # 3) projwfc / fermi_proj input
    proj_path = scf_file.with_name(FS_PROJ_FILENAME)
    if _write_text_if_missing(proj_path, _render_fs_proj_input(prefix, outdir), dry_run=dry_run, no_backup=no_backup):
        created.append(proj_path)

    return created


# -------------------- CLI / file iteration ----------------------------------

def iter_target_files(paths: list[Path]):
    for p in paths:
        if p.is_dir():
            for fname in DEFAULT_TARGET_FILENAMES:
                yield from p.rglob(fname)
        else:
            yield p


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "paths",
        nargs="*",
        default=["."],
        help="File(s) or directory(ies). Directories are searched recursively for espresso.scf.in, espresso.opt.in, espresso.dos.in, espresso.band.in, espresso.phonon.in, espresso.phdisp.in.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Show diffs, do not write files.")
    ap.add_argument("--no-backup", action="store_true", help="(Deprecated) .bak backups are disabled in this version.")
    ap.add_argument(
        "--no-inplace",
        action="store_true",
        help="Do not overwrite the original inputs; write updated.<file> next to them instead.",
    )
    ap.add_argument("--no-original", action="store_true", help="Do not write original.<file> backup copies.")
    ap.add_argument("--no-difference", action="store_true", help="Do not write difference.<file> change summaries.")
    ap.add_argument(
        "--difference-style",
        choices=["delta", "unified"],
        default="delta",
        help="How to write difference.<file>: 'delta' lists changed tags; 'unified' is a patch-style diff.",
    )
    ap.add_argument(
        "--outdir",
        default=None,
        help="Override QE scratch directory used for outdir/wfcdir (and any other outdir keys). If omitted, you will be prompted in interactive runs.",
    )
    ap.add_argument(
        "--pseudo-dir",
        dest="pseudo_dir",
        default=None,
        help="Override pseudo_dir (folder containing UPF pseudopotentials). If omitted, you will be prompted in interactive runs.",
    )
    ap.add_argument(
        "--gen-fatband",
        action="store_true",
        help="Generate fat-band post-processing template inputs next to each espresso.band.in.",
    )

    ap.add_argument(
        "--gen-band",
        action="store_true",
        help="Generate BANDS helper templates (bands.x/plotband.x/kPDOS projwfc.x) next to each espresso.band.in.",
    )
    ap.add_argument(
        "--gen-fs",
        action="store_true",
        help="Generate Fermi-surface helper inputs (espresso.fs.band.in, espresso.fs.in, espresso.fs.proj.in) next to each espresso.scf.in.",
    )

    args = ap.parse_args(argv)

    # ---- Ask user for pseudo_dir and outdir (scratch) if not provided ----
    # In non-interactive runs (e.g. batch jobs), we silently fall back to defaults.
    global PSEUDO_DIR_OVERRIDE, OUTDIR_OVERRIDE

    def _clean_path(p: str) -> str:
        p = p.strip()
        # strip surrounding quotes
        if len(p) >= 2 and ((p[0] == p[-1] == '"') or (p[0] == p[-1] == "'")):
            p = p[1:-1]
        # normalize Windows slashes to Linux slashes
        p = p.replace("\\", "/")
        # collapse repeated slashes
        import re as _re
        p = _re.sub(r"/+", "/", p)
        return p

    if args.outdir is None:
        if sys.stdin.isatty():
            try:
                resp = input(f"Temporary folder for QE scratch files (outdir/wfcdir) [{DEFAULT_OUTDIR_OVERRIDE}]: ").strip()
            except EOFError:
                resp = ""
            OUTDIR_OVERRIDE = _clean_path(resp) if resp else DEFAULT_OUTDIR_OVERRIDE
        else:
            OUTDIR_OVERRIDE = DEFAULT_OUTDIR_OVERRIDE
    else:
        OUTDIR_OVERRIDE = _clean_path(args.outdir)

    if args.pseudo_dir is None:
        if sys.stdin.isatty():
            try:
                resp = input(f"Pseudopotential directory (pseudo_dir) [{DEFAULT_PSEUDO_DIR_OVERRIDE}]: ").strip()
            except EOFError:
                resp = ""
            PSEUDO_DIR_OVERRIDE = _clean_path(resp) if resp else DEFAULT_PSEUDO_DIR_OVERRIDE
        else:
            PSEUDO_DIR_OVERRIDE = DEFAULT_PSEUDO_DIR_OVERRIDE
    else:
        PSEUDO_DIR_OVERRIDE = _clean_path(args.pseudo_dir)


    # ---- Optional generators (interactive) ----
    # If flags are not provided and we are in a TTY, ask once and apply to all matching folders.
    if sys.stdin.isatty() and (not args.dry_run):
        if not args.gen_band:
            try:
                resp = input("Generate helper inputs for BANDS workflow (bandsx/plotband/kpdos)? [y/N]: ").strip().lower()
            except EOFError:
                resp = ""
            if resp in {"y", "yes"}:
                args.gen_band = True

        if not args.gen_fatband:
            try:
                resp = input("Generate helper inputs for FATBAND workflow (projwfc/bandsx/plotband)? [y/N]: ").strip().lower()
            except EOFError:
                resp = ""
            if resp in {"y", "yes"}:
                args.gen_fatband = True

        if not args.gen_fs:
            try:
                resp = input("Generate helper inputs for FERMI SURFACE workflow (fs.band/fs/fs.proj)? [y/N]: ").strip().lower()
            except EOFError:
                resp = ""
            if resp in {"y", "yes"}:
                args.gen_fs = True

    paths = [Path(x).expanduser() for x in args.paths]
    files = list(iter_target_files(paths))

    if not files:
        print("No target files found.")
        return 1

    any_changed = False

    for f in files:
        try:
            old = f.read_text()
        except Exception as e:
            print(f"[skip] {f}: cannot read ({e})")
            continue

        mode = detect_mode(old)
        if mode is None:
            # Fallback: if filename matches, use that; otherwise skip
            if f.name == "espresso.scf.in":
                mode = "scf"
            elif f.name == "espresso.opt.in":
                mode = "opt"
            elif f.name == "espresso.dos.in":
                mode = "dos"
            elif f.name == "espresso.band.in":
                mode = "bands"
            elif f.name == "espresso.phonon.in":
                mode = "phonon"
            elif f.name == "espresso.phdisp.in":
                mode = "phdisp"
            else:
                print(f"[skip] {f}: cannot detect mode from &CONTROL/calculation")
                continue

        template = (
            TEMPLATE_PHDISP
            if mode == "phdisp"
            else TEMPLATE_PHONON
            if mode == "phonon"
            else TEMPLATE_SCF
            if mode == "scf"
            else TEMPLATE_OPT
            if mode == "opt"
            else TEMPLATE_DOS
            if mode == "dos"
            else TEMPLATE_BANDS
        )

        new = update_qe_text(old, template, pseudo_dir_override=PSEUDO_DIR_OVERRIDE, outdir_override=OUTDIR_OVERRIDE)

        if new == old:
            print(f"[ok]   {f} (no change)")
        else:
            any_changed = True
            write_updated_with_artifacts(
                f,
                old,
                new,
                dry_run=args.dry_run,
                no_backup=args.no_backup,
                no_inplace=args.no_inplace,
                keep_original=(not args.no_original),
                write_difference=(not args.no_difference),
                difference_style=args.difference_style,
            )

        # Extra generators
        if mode == "scf":
            generate_pp_inputs_from_scf(f, new, dry_run=args.dry_run, no_backup=args.no_backup)
            if args.gen_fs:
                generate_fermi_surface_helpers_from_scf(
                    scf_file=f,
                    scf_text=new,
                    dry_run=args.dry_run,
                    no_backup=args.no_backup,
                )

        if mode == "phonon":
            generate_phonon_split_files(f, new, dry_run=args.dry_run, no_backup=args.no_backup)
        elif mode == "phdisp":
            try:
                generate_phdisp_split_files(f, new, dry_run=args.dry_run, no_backup=args.no_backup)
            except Exception as e:
                # Don't kill the updater for other files
                print(f"[skip] {f}: cannot generate PHDISP split files ({e})")

        if mode == "bands" and args.gen_band:
            generate_band_helpers_from_band(f, new, dry_run=args.dry_run, no_backup=args.no_backup)

        if args.gen_fatband and mode == "bands":
            generate_fatband_inputs_from_band(f, new, dry_run=args.dry_run, no_backup=args.no_backup)

    return 0 if any_changed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

