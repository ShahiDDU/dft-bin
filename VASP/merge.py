#!/usr/bin/env python3
"""make_incar_from_two_inputs.py

Create a NEW VASP INCAR file (default: ./INCAR) by combining two inputs:

  1) INCAR.VASPKIT  -> used as the *template / format / section layout*
  2) INCAR.VASP     -> used as the *preferred source of tag values*

This matches your requirements:
- ✅ Does NOT modify either input file.
- ✅ Produces a new merged file (default name: INCAR).
- ✅ Keeps the *section headings / category order / formatting* exactly like INCAR.VASPKIT.
- ✅ No duplicate tags in the output (even if INCAR.VASPKIT contains duplicates like PREC).
- ✅ If a tag exists in INCAR.VASP, its value is used in the merged file (default behavior),
     but the line is kept in the VASPKIT-style format (same spacing + same parenthesis text).
- ✅ Optional: report conflicts (tags in both files with different values).

Typical usage
-------------
Interactive (recommended):
  python3 make_incar_from_two_inputs.py

Non-interactive:
  python3 make_incar_from_two_inputs.py --vasp INCAR.VASP --vaspkit INCAR.VASPKIT --out INCAR

Report conflicts:
  python3 make_incar_from_two_inputs.py --report-conflicts

Notes
-----
- This script preserves the *headings* in INCAR.VASPKIT (e.g. "DFT-D3 Correction", "Global Parameters").
  Those heading lines are not standard INCAR syntax, but you asked to keep the format exactly.

"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

COMMENT_PREFIXES = ("#", "!")

# Treat trailing parenthesis blocks like "(Activate SOC)" as "annotation" to strip
# when extracting a clean value from INCAR.VASP.
_PAREN_TRAIL_RE = re.compile(r"\s*\(.*$")


@dataclass(frozen=True)
class TagValue:
    tag: str  # upper
    value_raw: str
    value_norm: str
    commented: bool
    line_no: int


@dataclass(frozen=True)
class VaspkitAssign:
    tag: str  # upper
    commented: bool
    prefix: Optional[str]
    eq_pos: int
    value_span: Tuple[int, int]  # [start,end) in line body (no trailing \n)


def _strip_inline_hash_bang(s: str) -> str:
    """Strip inline comments starting with # or ! (first occurrence)."""
    cut: Optional[int] = None
    for c in COMMENT_PREFIXES:
        j = s.find(c)
        if j != -1:
            cut = j if cut is None else min(cut, j)
    return s if cut is None else s[:cut]


def _normalize_value(v: str) -> str:
    v = _strip_inline_hash_bang(v).strip()
    v = _PAREN_TRAIL_RE.sub("", v).strip()
    v = re.sub(r"\s+", " ", v).strip()
    return v


def _parse_assignment_generic(line: str) -> Optional[Tuple[str, str, str, bool]]:
    """Parse a line like:

        TAG = value
        # TAG = value
        ! TAG = value

    Returns: (TAG_UPPER, value_raw, value_norm, commented)
    """
    if not line.strip():
        return None

    s = line.rstrip("\n")
    s_l = s.lstrip()
    commented = False

    if s_l.startswith(COMMENT_PREFIXES):
        commented = True
        s_work = s_l[1:].lstrip()
    else:
        s_work = s_l

    if "=" not in s_work:
        return None

    # Remove inline #/! comments before splitting
    s_nocom = _strip_inline_hash_bang(s_work)
    if "=" not in s_nocom:
        return None

    left, right = s_nocom.split("=", 1)
    tag = left.strip()
    if not tag:
        return None

    if not all(ch.isalnum() or ch == "_" for ch in tag):
        return None

    value_raw = _strip_inline_hash_bang(right).strip()
    value_raw = _PAREN_TRAIL_RE.sub("", value_raw).strip()
    value_norm = _normalize_value(value_raw)

    return tag.upper(), value_raw, value_norm, commented


def read_values_map(path: Path) -> Tuple[Dict[str, TagValue], Dict[str, TagValue]]:
    """Return (active_map, commented_map) from an INCAR-like file."""
    active: Dict[str, TagValue] = {}
    commented: Dict[str, TagValue] = {}

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, ln in enumerate(lines, start=1):
        info = _parse_assignment_generic(ln)
        if not info:
            continue
        tag, value_raw, value_norm, is_commented = info
        tv = TagValue(tag=tag, value_raw=value_raw, value_norm=value_norm, commented=is_commented, line_no=i)
        # Last occurrence wins (like VASP)
        if is_commented:
            commented[tag] = tv
        else:
            active[tag] = tv

    return active, commented


def parse_vaspkit_assignment(line: str) -> Optional[VaspkitAssign]:
    """Parse a VASPKIT-style INCAR assignment line and return enough info to
    replace the value while preserving the formatting.

    Example line:
      "IVDW   =  11           (DFT-D3 ...)"
      "# ENCUT  =  400        (Cut-off ...)"

    We locate the '=' and then treat the comment/annotation part as starting at
    the first '(' (or inline #/! in the RHS).
    """
    if not line.strip():
        return None

    newline = "\n" if line.endswith("\n") else ""
    body = line[:-1] if newline else line

    # Identify comment prefix at first non-space char
    stripped = body.lstrip()
    commented = False
    prefix: Optional[str] = None
    if stripped.startswith(COMMENT_PREFIXES):
        commented = True
        prefix = stripped[0]

    # Must contain '='
    if "=" not in body:
        return None

    # For tag parsing, remove leading comment prefix
    body_l = body.lstrip()
    if body_l.startswith(COMMENT_PREFIXES):
        body_work = body_l[1:].lstrip()
    else:
        body_work = body_l

    if "=" not in body_work:
        return None

    left, _right = body_work.split("=", 1)
    tag = left.strip()
    if not tag or not all(ch.isalnum() or ch == "_" for ch in tag):
        return None

    # Find '=' position in original body (first '=')
    eq_pos = body.find("=")
    rhs = body[eq_pos + 1 :]

    # Comment/annotation begins at first '(' OR inline '#'/'!' in RHS
    candidates: List[int] = []
    j = rhs.find("(")
    if j != -1:
        candidates.append(j)
    for c in COMMENT_PREFIXES:
        k = rhs.find(c)
        if k != -1:
            candidates.append(k)
    comment_rel = min(candidates) if candidates else len(rhs)

    val_start = eq_pos + 1
    val_end = eq_pos + 1 + comment_rel

    return VaspkitAssign(tag=tag.upper(), commented=commented, prefix=prefix, eq_pos=eq_pos, value_span=(val_start, val_end))


def _uncomment_line_keep_indent(line: str) -> str:
    """If the first non-space character is '#' or '!', remove it (and one
    following space if present).
    """
    if not line:
        return line
    newline = "\n" if line.endswith("\n") else ""
    body = line[:-1] if newline else line

    # Find first non-space
    i = 0
    while i < len(body) and body[i].isspace():
        i += 1
    if i >= len(body):
        return line
    if body[i] not in COMMENT_PREFIXES:
        return line

    # Remove prefix char
    body2 = body[:i] + body[i + 1 :]
    # Remove one extra space right after prefix if it exists
    if i < len(body2) and body2[i : i + 1] == " ":
        body2 = body2[:i] + body2[i + 1 :]

    return body2 + newline


def _replace_value_preserving_format(line: str, assign: VaspkitAssign, new_value: str) -> str:
    """Replace the RHS value field of a VASPKIT assignment line, preserving
    spacing + annotation text.
    """
    newline = "\n" if line.endswith("\n") else ""
    body = line[:-1] if newline else line

    s, e = assign.value_span
    value_field = body[s:e]
    lead_ws = value_field[: len(value_field) - len(value_field.lstrip())]
    trail_ws = value_field[len(value_field.rstrip()) :]

    new_field = f"{lead_ws}{new_value}{trail_ws}"
    body2 = body[:s] + new_field + body[e:]
    return body2 + newline


def best_occurrence_indices_vaspkit(lines: List[str]) -> Dict[str, int]:
    """VASPKIT templates sometimes contain the same tag more than once
    (e.g. commented + active). You asked for *no duplicate tags*.

    Rule used here:
      - Prefer ACTIVE over COMMENTED
      - If same type, prefer the LATER occurrence (last-one-wins style)

    Returns: tag -> best_line_index (0-based)
    """
    best: Dict[str, Tuple[int, int]] = {}  # tag -> (active_flag, idx)
    best_idx: Dict[str, int] = {}

    for idx, ln in enumerate(lines):
        info = _parse_assignment_generic(ln)
        if not info:
            continue
        tag, _vr, _vn, is_commented = info
        active_flag = 0 if is_commented else 1
        key = (active_flag, idx)
        if tag not in best or key > best[tag]:
            best[tag] = key
            best_idx[tag] = idx

    return best_idx


def report_conflicts(vasp_active: Dict[str, TagValue], vaspkit_active: Dict[str, TagValue], vaspkit_commented: Dict[str, TagValue]) -> None:
    """Print tags present in both inputs but with different values."""
    # active vs active
    common = sorted(set(vasp_active) & set(vaspkit_active))
    diffs: List[Tuple[str, TagValue, TagValue]] = []
    for t in common:
        if vasp_active[t].value_norm != vaspkit_active[t].value_norm:
            diffs.append((t, vasp_active[t], vaspkit_active[t]))

    # vasp active vs vaspkit commented (suggestions)
    common2 = sorted(set(vasp_active) & set(vaspkit_commented))
    diffs2: List[Tuple[str, TagValue, TagValue]] = []
    for t in common2:
        if vasp_active[t].value_norm != vaspkit_commented[t].value_norm:
            diffs2.append((t, vasp_active[t], vaspkit_commented[t]))

    if not diffs and not diffs2:
        print("No conflicts found (normalized values match for common tags).")
        return

    if diffs:
        print("\nConflicts (ACTIVE vs ACTIVE)")
        print("-" * 26)
        for t, a, b in diffs:
            print(f"{t}:")
            print(f"  INCAR.VASP    : {a.value_raw}  (line {a.line_no})")
            print(f"  INCAR.VASPKIT : {b.value_raw}  (line {b.line_no})")

    if diffs2:
        print("\nConflicts (VASP ACTIVE vs VASPKIT COMMENTED)")
        print("-" * 44)
        for t, a, b in diffs2:
            print(f"{t}:")
            print(f"  INCAR.VASP    : {a.value_raw}  (line {a.line_no})")
            print(f"  INCAR.VASPKIT : {b.value_raw}  (line {b.line_no}, commented)")


def build_incar(
    vasp_path: Path,
    vaspkit_path: Path,
    out_path: Path,
    prefer: str = "vasp",
    activate_from_vasp: bool = True,
    do_report_conflicts: bool = False,
    dry_run: bool = False,
) -> None:
    """Build merged INCAR."""

    if not vaspkit_path.exists():
        raise FileNotFoundError(f"Missing template file: {vaspkit_path}")
    if not vasp_path.exists():
        raise FileNotFoundError(f"Missing values file: {vasp_path}")

    vasp_active, vasp_commented = read_values_map(vasp_path)
    vaspkit_active, vaspkit_commented = read_values_map(vaspkit_path)

    if do_report_conflicts:
        report_conflicts(vasp_active, vaspkit_active, vaspkit_commented)

    tmpl_lines = vaspkit_path.read_text(encoding="utf-8", errors="replace").splitlines(True)
    best_idx = best_occurrence_indices_vaspkit(tmpl_lines)

    emitted: set[str] = set()
    out_lines: List[str] = []

    for idx, raw in enumerate(tmpl_lines):
        assign = parse_vaspkit_assignment(raw)
        if not assign:
            # Non-tag line (headings/blank) -> keep exactly
            out_lines.append(raw)
            continue

        tag = assign.tag

        # Enforce: only keep the "best" occurrence of duplicated tags in the template
        if best_idx.get(tag, idx) != idx:
            continue

        if tag in emitted:
            continue

        line_out = raw

        # Choose value source
        if prefer.lower() == "vasp" and tag in vasp_active:
            v = vasp_active[tag].value_raw
            line_out = _replace_value_preserving_format(line_out, assign, v)
            if activate_from_vasp:
                line_out = _uncomment_line_keep_indent(line_out)
        else:
            # keep template value
            pass

        out_lines.append(line_out)
        emitted.add(tag)

    # Add any active tags present in INCAR.VASP but not in template
    extra_tags = sorted([t for t in vasp_active.keys() if t not in emitted])
    if extra_tags:
        out_lines.append("\n")
        out_lines.append("Extra tags (from INCAR.VASP, not present in INCAR.VASPKIT template)\n")
        # Format similar-ish: TAG = value
        pad = max(len(t) for t in extra_tags)
        for t in extra_tags:
            out_lines.append(f"{t.ljust(pad)} = {vasp_active[t].value_raw}\n")

    if dry_run:
        sys.stdout.write("".join(out_lines))
        return

    out_path.write_text("".join(out_lines), encoding="utf-8")


# ---------------------------
# Interactive
# ---------------------------

def _ask(prompt: str, default: Optional[str] = None) -> str:
    if default:
        ans = input(f"{prompt} [{default}]: ").strip()
        return ans or default
    return input(f"{prompt}: ").strip()


def _ask_yes_no(prompt: str, default: bool = False) -> bool:
    d = "Y/n" if default else "y/N"
    ans = input(f"{prompt} ({d}): ").strip().lower()
    if not ans:
        return default
    return ans in ("y", "yes", "1", "true", "t")


def interactive() -> None:
    print("=" * 72)
    print("Build new INCAR from INCAR.VASPKIT (format) + INCAR.VASP (values)")
    print("=" * 72)
    vaspkit = Path(_ask("INCAR.VASPKIT path", "INCAR.VASPKIT")).expanduser().resolve()
    vasp = Path(_ask("INCAR.VASP path", "INCAR.VASP")).expanduser().resolve()

    out_default = str(vasp.parent / "INCAR")
    out = Path(_ask("Output file", out_default)).expanduser().resolve()

    prefer = _ask("Prefer values from", "vasp").strip().lower()
    if prefer not in ("vasp", "vaspkit"):
        prefer = "vasp"

    activate = _ask_yes_no("If a tag is present in INCAR.VASP, activate it (remove leading #/!) in output?", True)
    rep = _ask_yes_no("Report conflicts before writing?", True)
    dry = _ask_yes_no("Dry-run (print result, do not write file)?", False)

    build_incar(
        vasp_path=vasp,
        vaspkit_path=vaspkit,
        out_path=out,
        prefer=prefer,
        activate_from_vasp=activate,
        do_report_conflicts=rep,
        dry_run=dry,
    )

    if not dry:
        print(f"\nWrote: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Create a new INCAR using VASPKIT format + VASP values (no duplicates).")
    p.add_argument("--vasp", default="INCAR.VASP", help="INCAR.VASP path (values source)")
    p.add_argument("--vaspkit", default="INCAR.VASPKIT", help="INCAR.VASPKIT path (format/template source)")
    p.add_argument("--out", default=None, help="Output file (default: <dir of --vasp>/INCAR)")
    p.add_argument("--prefer", choices=["vasp", "vaspkit"], default="vasp", help="Prefer tag values from this file")
    p.add_argument(
        "--no-activate-from-vasp",
        action="store_true",
        help="Do NOT uncomment (#/!) template lines even if the tag exists in INCAR.VASP",
    )
    p.add_argument("--report-conflicts", action="store_true", help="Print tags with different values between files")
    p.add_argument("--dry-run", action="store_true", help="Print merged INCAR to stdout (do not write)")
    p.add_argument("--interactive", action="store_true", help="Force interactive prompts")

    # No args -> interactive
    if len(sys.argv) == 1:
        interactive()
        return

    args = p.parse_args()
    if args.interactive:
        interactive()
        return

    vasp = Path(args.vasp).expanduser().resolve()
    vaspkit = Path(args.vaspkit).expanduser().resolve()
    out = Path(args.out).expanduser().resolve() if args.out else (vasp.parent / "INCAR")

    build_incar(
        vasp_path=vasp,
        vaspkit_path=vaspkit,
        out_path=out,
        prefer=args.prefer,
        activate_from_vasp=not args.no_activate_from_vasp,
        do_report_conflicts=args.report_conflicts,
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        print(f"Wrote: {out}")


if __name__ == "__main__":
    main()

