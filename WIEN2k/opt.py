#!/usr/bin/env python3
"""
qe_struct_opt_wizard.py

Interactive structure-optimization (RELAX / VC-RELAX) input generator for Quantum ESPRESSO (pw.x).

This is the "Structure Optimization" module split out from the monolithic QE_v40.py wizard.

What it does
------------
- Reads a QE geometry/template input file (typically ibrav=0 with ATOMIC_SPECIES, ATOMIC_POSITIONS, CELL_PARAMETERS).
- Prompts you for key relaxation + electronic settings (with safe defaults).
- Writes a ready-to-run pw.x input for:
    * calculation = 'relax'     (ions only)
    * calculation = 'vc-relax'  (ions + cell)

It also tries to:
- help choose pseudopotentials in pseudo_dir
- recommend ecutwfc/ecutrho from UPF headers
- pick a K_POINTS {automatic} mesh via k-spacing

Usage
-----
Interactive:
    python qe_struct_opt_wizard.py --geom geom.in --out relax.in

Non-interactive (accept defaults):
    python qe_struct_opt_wizard.py --geom geom.in --out relax.in --auto

Optional: load QE options DB to populate cell_dofree / assume_isolated choices:
    python qe_struct_opt_wizard.py --geom geom.in --out relax.in --options-db ~/.qe_options_db.json
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import argparse
import re
import subprocess
import sys

import qe_wizard_core as core


@dataclass
class StructOptConfig:
    # Paths / labels
    prefix: str = "qe_run"
    outdir: str = "./out"
    pseudo_dir: str = "./pseudo"

    # Core system settings
    ecutwfc: float = 40.0
    ecutrho: float = 320.0
    input_dft: Optional[str] = None  # None => do not set (read from UPF)

    # Relaxation control
    relax_kind: str = "vc-relax"  # 'relax' or 'vc-relax'
    ion_dynamics: str = "bfgs"
    cell_dynamics: str = "bfgs"
    cell_dofree: Optional[str] = None  # None => don't set (QE default)
    press_kbar: float = 0.0
    press_conv_thr: float = 0.5

    # Convergence / runtime
    nstep: int = 200
    etot_conv_thr: float = 1.0e-4
    forc_conv_thr: float = 1.0e-3
    conv_thr: float = 1.0e-8
    mixing_beta: float = 0.3
    electron_maxstep: int = 200
    diagonalization: str = "david"
    mixing_mode: str = "plain"
    max_seconds: Optional[int] = None
    restart_mode: str = "from_scratch"
    verbosity: str = "high"

    # Symmetry
    nosym: bool = False
    noinv: bool = False

    # Metallic / occupations
    occupations: str = "fixed"  # fixed|smearing|tetrahedra
    smearing: str = "gaussian"  # gaussian|mp|mv|fd
    degauss_ry: float = 0.02

    # Magnetism / SOC
    magnetism: str = "nonmag"  # nonmag|collinear|noncolin
    soc: bool = False
    starting_magnetization: Dict[str, float] = field(default_factory=dict)

    # Slab helpers
    system_kind: str = "bulk"  # bulk|slab
    assume_isolated: str = "none"
    tefield: bool = False
    dipfield: bool = True
    edir: int = 3
    eamp: float = 0.0
    eopreg: float = 0.0

    # DFT+U (classic)
    use_dftu: bool = False
    lda_plus_u_kind: int = 1
    hubbard_u: Dict[str, float] = field(default_factory=dict)
    hubbard_j0: Dict[str, float] = field(default_factory=dict)

    # Advanced overrides: namelist -> (key -> value-string already formatted for QE)
    overrides: Dict[str, Dict[str, str]] = field(default_factory=dict)

    # K-points
    kmesh: Tuple[int, int, int] = (6, 6, 6)
    kshift: Tuple[int, int, int] = (0, 0, 0)
    kscheme: str = "gamma"


def _guess_defaults_from_geom(geom: core.QEGeometry) -> StructOptConfig:
    cfg = StructOptConfig()
    # Try to inherit prefix/outdir/pseudo_dir from template
    ctrl = geom.namelists.get("CONTROL", {})
    sysnl = geom.namelists.get("SYSTEM", {})
    elec = geom.namelists.get("ELECTRONS", {})

    if "prefix" in ctrl:
        cfg.prefix = core.strip_quotes(ctrl["prefix"])
    if "outdir" in ctrl:
        cfg.outdir = core.strip_quotes(ctrl["outdir"])
    if "pseudo_dir" in ctrl:
        cfg.pseudo_dir = core.strip_quotes(ctrl["pseudo_dir"])

    if "ecutwfc" in sysnl:
        try:
            cfg.ecutwfc = float(core.strip_quotes(sysnl["ecutwfc"]))
        except Exception:
            pass
    if "ecutrho" in sysnl:
        try:
            cfg.ecutrho = float(core.strip_quotes(sysnl["ecutrho"]))
        except Exception:
            pass
    if "input_dft" in sysnl:
        cfg.input_dft = core.strip_quotes(sysnl["input_dft"])

    if "occupations" in sysnl:
        cfg.occupations = core.strip_quotes(sysnl["occupations"])
    if "smearing" in sysnl:
        cfg.smearing = core.strip_quotes(sysnl["smearing"])
    if "degauss" in sysnl:
        try:
            cfg.degauss_ry = float(core.strip_quotes(sysnl["degauss"]))
        except Exception:
            pass

    if "conv_thr" in elec:
        try:
            cfg.conv_thr = float(core.strip_quotes(elec["conv_thr"]).replace("d", "e").replace("D", "e"))
        except Exception:
            pass
    if "mixing_beta" in elec:
        try:
            cfg.mixing_beta = float(core.strip_quotes(elec["mixing_beta"]))
        except Exception:
            pass

    # Try to infer slab from existing K_POINTS {automatic} (nk3=1)
    kp = geom.get_card("K_POINTS")
    if kp and "automatic" in kp.header.lower() and kp.lines:
        parts = kp.lines[0].split()
        if len(parts) >= 6:
            try:
                nk1, nk2, nk3 = int(parts[0]), int(parts[1]), int(parts[2])
                s1, s2, s3 = int(parts[3]), int(parts[4]), int(parts[5])
                cfg.kmesh = (max(1, nk1), max(1, nk2), max(1, nk3))
                cfg.kshift = (0 if nk1 == 1 else s1, 0 if nk2 == 1 else s2, 0 if nk3 == 1 else s3)
                cfg.system_kind = "slab" if nk3 == 1 else "bulk"
            except Exception:
                pass

    return cfg


def _prompt_overrides(cfg: StructOptConfig, *, auto: bool = False) -> None:
    """
    Allow the user to set arbitrary extra namelist variables.

    Syntax:
      CONTROL: wf_collect=.true.
      SYSTEM:  london=.true.
      ELECTRONS: mixing_beta=0.4
      IONS: pot_extrapolation='second_order'
      CELL: cell_factor=2.0
    """
    if not core.ask_yes_no("Add any advanced overrides (raw namelist key=value)?", False, auto=auto):
        return
    print("Enter overrides one per line. Blank line to finish.")
    print("Format: NAMELIST: key=value   (example: SYSTEM: london=.true.)")
    while True:
        line = core.ask("> ", "", auto=auto).strip()
        if not line:
            break
        if ":" not in line or "=" not in line:
            print("  Invalid. Expected: NAMELIST: key=value")
            continue
        nl, rest = line.split(":", 1)
        nl = nl.strip().upper()
        k, v = rest.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not nl or not k:
            print("  Invalid. Expected: NAMELIST: key=value")
            continue
        cfg.overrides.setdefault(nl, {})[k] = v
    if cfg.overrides:
        print("Overrides recorded:")
        for nl, kv in cfg.overrides.items():
            for k, v in kv.items():
                print(f"  {nl}: {k} = {v}")


def _prompt_interactive(cfg: StructOptConfig, geom: core.QEGeometry, options_db: Dict[str, Any], *, auto: bool = False) -> StructOptConfig:
    species = [s[0] for s in geom.atomic_species()]

    print(core.hr("="))
    print("QE Structure Optimization Wizard (pw.x: relax / vc-relax)")
    print(core.hr("="))
    print(f"Detected: nat={geom.nat()}  ntyp={geom.ntyp()}  species={species}")

    # Basic paths / labels
    cfg.prefix = core.ask("prefix", cfg.prefix, auto=auto).strip() or cfg.prefix
    cfg.outdir = core.ask("outdir", cfg.outdir, auto=auto).strip() or cfg.outdir
    cfg.pseudo_dir = core.ask("pseudo_dir", cfg.pseudo_dir, auto=auto).strip() or cfg.pseudo_dir

    # Optional pseudo selection
    if core.ask_yes_no("Select pseudopotentials from pseudo_dir now?", True, auto=auto):
        core.choose_pseudos_for_geometry(geom, Path(cfg.pseudo_dir).expanduser(), auto=auto)

    # Cutoffs (try to recommend from UPF headers)
    print(core.hr("-"))
    print("Plane-wave cutoffs (ecutwfc/ecutrho)")
    pinfos: List[core.PseudoInfo] = []
    # parse UPF files referenced by ATOMIC_SPECIES
    pseudo_dir = Path(cfg.pseudo_dir).expanduser()
    for sym, _mass, pseudo in geom.atomic_species():
        p = Path(pseudo)
        if not p.is_absolute():
            p = pseudo_dir / p
        info = core.parse_pseudo_file(p, element_hint=sym)
        if info:
            pinfos.append(info)

    rec_wfc, rec_rho, dual = core.recommend_cutoffs_from_pseudos(pinfos)
    if pinfos:
        for p in pinfos:
            rec = []
            if p.suggested_ecutwfc_ry:
                rec.append(f"ecutwfc~{p.suggested_ecutwfc_ry:g} Ry")
            if p.suggested_ecutrho_ry:
                rec.append(f"ecutrho~{p.suggested_ecutrho_ry:g} Ry")
            print(f"  {p.element}: {p.filename} [{p.pp_type or '?'}] -> {', '.join(rec) if rec else 'no hint'}")
        if rec_wfc:
            print(f"Recommended (max over species): ecutwfc≈{rec_wfc:g} Ry")
        if rec_rho:
            print(f"Recommended (max over species): ecutrho≈{rec_rho:g} Ry")
        print(f"Heuristic dual (ecutrho/ecutwfc) ≈ {dual:g}")
    else:
        print("Could not read UPF metadata (or no UPFs found). Using your defaults.")

    if core.ask_yes_no("Set/override cutoffs now?", True, auto=auto):
        default_wfc = rec_wfc if rec_wfc else cfg.ecutwfc
        cfg.ecutwfc = core.ask_float("ecutwfc (Ry)", float(default_wfc), minv=1.0, auto=auto)
        default_rho = rec_rho if rec_rho else max(cfg.ecutrho, dual * cfg.ecutwfc)
        cfg.ecutrho = core.ask_float("ecutrho (Ry)", float(default_rho), minv=float(cfg.ecutwfc), auto=auto)

    # Exchange-correlation functional override (input_dft)
    # Default behavior in QE: read XC from pseudopotential; setting input_dft overrides it (use with care).
    print(core.hr("-"))
    current_dft = cfg.input_dft
    if current_dft:
        default_set = True
        suggested = str(current_dft)
        prompt = f"Set input_dft explicitly (override XC from UPF)? [current: {suggested}]"
    else:
        default_set = False
        suggested = "PBE"
        prompt = "Set input_dft explicitly (override XC from UPF)?"

    if core.ask_yes_no(prompt, default_set, auto=auto):
        common = [
            "PBE", "PBEsol", "BLYP", "PW91", "LDA", "PZ",
            "SCAN", "PBE0", "B3LYP", "HSE", "BEEF-vdW",
            "custom...",
        ]
        opts: List[str] = []
        # Put suggested first (if any), then common list
        for v in ([suggested] if suggested else []) + common:
            if v and v not in opts:
                opts.append(v)

        def_idx = opts.index(suggested) if suggested in opts else 0
        choice = core.choose("input_dft:", opts, def_idx, auto=auto)
        if choice.lower().startswith("custom"):
            choice = core.ask("input_dft value (string)", suggested, auto=auto).strip()
        choice = (choice or "").strip()
        cfg.input_dft = choice if choice else None
    else:
        cfg.input_dft = None


    # System kind + relaxation type
    print(core.hr("-"))
    cfg.system_kind = core.choose("System kind:", ["bulk", "slab"], 0 if cfg.system_kind == "bulk" else 1, auto=auto)
    if cfg.system_kind == "slab":
        cfg.relax_kind = core.choose("Relaxation for slab:", ["relax (ions only)", "vc-relax (cell+ions)"], 0, auto=auto)
        cfg.relax_kind = "relax" if cfg.relax_kind.startswith("relax") else "vc-relax"
    else:
        cfg.relax_kind = core.choose("Relaxation type:", ["vc-relax (cell+ions)", "relax (ions only)"], 0, auto=auto)
        cfg.relax_kind = "vc-relax" if cfg.relax_kind.startswith("vc-relax") else "relax"

    # Relaxation settings
    print(core.hr("-"))
    cfg.ion_dynamics = core.choose("ion_dynamics:", ["bfgs", "damp", "verlet"], 0, auto=auto)
    cfg.forc_conv_thr = core.ask_float("forc_conv_thr (Ry/Bohr)", cfg.forc_conv_thr, minv=1e-8, auto=auto)
    cfg.etot_conv_thr = core.ask_float("etot_conv_thr (Ry)", cfg.etot_conv_thr, minv=0.0, auto=auto)
    cfg.nstep = core.ask_int("nstep (max ionic steps)", cfg.nstep, minv=1, auto=auto)

    if cfg.relax_kind == "vc-relax":
        cfg.cell_dynamics = core.choose("cell_dynamics:", ["bfgs", "damp-pr", "damp-w"], 0, auto=auto)
        cfg.press_kbar = core.ask_float("External pressure press (kbar)", cfg.press_kbar, auto=auto)
        cfg.press_conv_thr = core.ask_float("press_conv_thr (kbar)", cfg.press_conv_thr, minv=0.0, auto=auto)

        # cell_dofree options: fallback + options_db (if provided)
        cell_opts = dict(core.CELL_DOFREE_FALLBACK)
        db_opts = core.get_db_options(options_db, "pw.x", "cell_dofree")
        cell_opts.update(db_opts)

        preferred = [
            "all", "ibrav", "a", "b", "c",
            "fixa", "fixb", "fixc",
            "x", "y", "z",
            "xy", "xz", "yz", "xyz",
            "shape", "volume",
            "2Dxy", "2Dshape",
            "epitaxial_ab", "epitaxial_ac", "epitaxial_bc",
        ]
        ordered: List[str] = []
        for k in preferred:
            if k in cell_opts and k not in ordered:
                ordered.append(k)
        for k in sorted(cell_opts.keys(), key=lambda s: s.lower()):
            if k not in ordered:
                ordered.append(k)

        menu = ["<default>"] + ordered
        descs = ["Do not set (QE default: 'all')"] + [cell_opts.get(k, "") for k in ordered]

        default_val = cfg.cell_dofree if cfg.cell_dofree else ("2Dxy" if cfg.system_kind == "slab" else "all")
        default_index = menu.index(default_val) if default_val in menu else 0
        choice = core.choose("cell_dofree (vc-relax only):", menu, default_index, auto=auto, descriptions=descs)
        cfg.cell_dofree = None if choice == "<default>" else choice

    # KPOINTS mesh
    print(core.hr("-"))
    default_mesh = cfg.kmesh
    default_kspacing = 0.04 if cfg.relax_kind in ("relax", "vc-relax") else 0.03
    nosym_ref = [cfg.nosym]
    mesh, shift, scheme_key = core.wizard_choose_kmesh(
        geom,
        system_kind=cfg.system_kind,
        step_label="relax",
        default_mesh=default_mesh,
        default_kspacing=default_kspacing,
        auto=auto,
        nosym_ref=nosym_ref,
    )
    cfg.kmesh, cfg.kshift, cfg.kscheme = mesh, shift, scheme_key
    cfg.nosym = nosym_ref[0]

    # Slab helpers
    if cfg.system_kind == "slab":
        print(core.hr("-"))
        # assume_isolated options from DB if possible
        ai_opts = core.get_db_options(options_db, "pw.x", "assume_isolated")
        if ai_opts:
            vals = list(dict.fromkeys([k.strip("'\"") for k in ai_opts.keys()]))  # keep order, unique
            desc_map = {k.strip("'\"").lower(): v for k, v in ai_opts.items()}
            descs = [desc_map.get(v.lower(), "") for v in vals]
            def_idx = 0
            for i, v in enumerate(vals):
                if v.lower() == (cfg.assume_isolated or "none").lower():
                    def_idx = i
                    break
            cfg.assume_isolated = core.choose("assume_isolated:", vals, def_idx, auto=auto, descriptions=descs)
        else:
            cfg.assume_isolated = core.choose("assume_isolated:", ["none", "2D", "esm", "martyna-tuckerman"], 0, auto=auto)

        cfg.tefield = core.ask_yes_no("Apply external sawtooth electric field (tefield)?", False, auto=auto)
        if cfg.tefield:
            cfg.dipfield = core.ask_yes_no("Apply dipole correction (dipfield)?", True, auto=auto)
            cfg.edir = core.ask_int("edir (1=x, 2=y, 3=z)", cfg.edir, minv=1, maxv=3, auto=auto)
            cfg.eamp = core.ask_float("eamp (a.u.)", cfg.eamp or 0.0, auto=auto)
            cfg.eopreg = core.ask_float("eopreg (a.u.)", cfg.eopreg or 0.0, auto=auto)

    # DFT+U
    print(core.hr("-"))
    cfg.use_dftu = core.ask_yes_no("Enable DFT+U (lda_plus_u)?", False, auto=auto)
    if cfg.use_dftu:
        kind_opts = core.get_db_options(options_db, "pw.x", "lda_plus_u_kind")
        if kind_opts:
            keys = sorted(kind_opts.keys(), key=lambda x: int(re.sub(r"[^0-9]", "", x) or "0"))
            descs = [kind_opts[k] for k in keys]
            choice = core.choose("lda_plus_u_kind:", keys, 0, auto=auto, descriptions=descs)
            try:
                cfg.lda_plus_u_kind = int(choice)
            except Exception:
                cfg.lda_plus_u_kind = 1
        else:
            cfg.lda_plus_u_kind = core.ask_int("lda_plus_u_kind", cfg.lda_plus_u_kind, minv=0, auto=auto)

        print("Enter Hubbard_U values per element (blank/0 => skip).")
        for sym in species:
            u = core.ask_float(f"Hubbard_U for {sym} (eV)", cfg.hubbard_u.get(sym, 0.0), auto=auto)
            if abs(u) > 1e-12:
                cfg.hubbard_u[sym] = u
        if core.ask_yes_no("Set Hubbard_J0 values too?", False, auto=auto):
            for sym in species:
                j0 = core.ask_float(f"Hubbard_J0 for {sym} (eV)", cfg.hubbard_j0.get(sym, 0.0), auto=auto)
                if abs(j0) > 1e-12:
                    cfg.hubbard_j0[sym] = j0

    # Magnetism + SOC
    print(core.hr("-"))
    cfg.magnetism = core.choose("Magnetism:", ["nonmag", "collinear", "noncolin"], 0, auto=auto)
    if cfg.magnetism in ("collinear", "noncolin"):
        print("Starting magnetizations (per atomic species):")
        for sym in species:
            m0 = cfg.starting_magnetization.get(sym, 0.0)
            m0 = core.ask_float(f"starting_magnetization for {sym}", m0, auto=auto)
            cfg.starting_magnetization[sym] = m0
    cfg.soc = False
    if cfg.magnetism == "noncolin":
        cfg.soc = core.ask_yes_no("Enable SOC (lspinorb)?", True, auto=auto)

    # Occupations / smearing
    print(core.hr("-"))
    is_metal = core.ask_yes_no("Is your system metallic?", False, auto=auto)
    if is_metal:
        cfg.occupations = "smearing"
    else:
        if cfg.occupations == "smearing":
            cfg.occupations = "fixed"
    cfg.occupations = core.choose("occupations:", ["smearing", "fixed", "tetrahedra"], 0 if cfg.occupations=="smearing" else (1 if cfg.occupations=="fixed" else 2), auto=auto)
    if cfg.occupations == "smearing":
        cfg.smearing = core.choose("smearing:", ["gaussian", "mp", "mv", "fd"], 0, auto=auto)
        cfg.degauss_ry = core.ask_float("degauss (Ry)", cfg.degauss_ry, minv=1e-6, auto=auto)

    # Electronic defaults
    print(core.hr("-"))
    cfg.conv_thr = core.ask_float("conv_thr (SCF)", cfg.conv_thr, minv=1e-12, auto=auto)
    cfg.mixing_beta = core.ask_float("mixing_beta", cfg.mixing_beta, minv=0.01, maxv=0.99, auto=auto)
    cfg.electron_maxstep = core.ask_int("electron_maxstep", cfg.electron_maxstep, minv=10, auto=auto)
    # diagonalization: restrict to rmm / david / cg as requested
    diag_opts = ["rmm", "david", "cg"]
    def_idx = diag_opts.index(cfg.diagonalization) if cfg.diagonalization in diag_opts else 1  # default david
    cfg.diagonalization = core.choose("diagonalization:", diag_opts, def_idx, auto=auto)
    cfg.mixing_mode = core.choose("mixing_mode:", ["plain", "local-TF", "TF"], 0, auto=auto)

    # Advanced overrides
    print(core.hr("-"))
    _prompt_overrides(cfg, auto=auto)

    return cfg


def _apply_overrides(namelists: Dict[str, Dict[str, str]], overrides: Dict[str, Dict[str, str]]) -> None:
    for nl, kv in overrides.items():
        if not kv:
            continue
        d = namelists.setdefault(nl.upper(), {})
        d.update(kv)


def make_pw_struct_opt_input(geom: core.QEGeometry, cfg: StructOptConfig) -> Tuple[List[Tuple[str, Dict[str, str]]], List[core.CardBlock], Dict[Tuple[str, str], str]]:
    """
    Build pw.x input data structures (namelists ordered + cards) for relax/vc-relax.
    """
    # Start from existing namelists if present
    nl: Dict[str, Dict[str, str]] = {k.upper(): dict(v) for k, v in (geom.namelists or {}).items()}

    ctrl = nl.setdefault("CONTROL", {})
    sysnl = nl.setdefault("SYSTEM", {})
    elec = nl.setdefault("ELECTRONS", {})
    ions = nl.setdefault("IONS", {})
    cell = nl.setdefault("CELL", {})

    # CONTROL
    ctrl["calculation"] = core.qe_str(cfg.relax_kind)
    ctrl["restart_mode"] = core.qe_str(cfg.restart_mode)
    ctrl["prefix"] = core.qe_str(cfg.prefix)
    ctrl["outdir"] = core.qe_str(cfg.outdir)
    ctrl["pseudo_dir"] = core.qe_str(cfg.pseudo_dir)
    ctrl["tstress"] = core.qe_bool(True)
    ctrl["tprnfor"] = core.qe_bool(True)
    ctrl["nstep"] = core.qe_num(cfg.nstep)
    # QE uses Fortran double notation often; QE can read 1.0d-4, but standard float is OK.
    ctrl["etot_conv_thr"] = f"{cfg.etot_conv_thr:.6g}"
    ctrl["forc_conv_thr"] = f"{cfg.forc_conv_thr:.6g}"
    if cfg.max_seconds is not None:
        ctrl["max_seconds"] = core.qe_num(int(cfg.max_seconds))
    if cfg.verbosity:
        ctrl["verbosity"] = core.qe_str(cfg.verbosity)

    # SYSTEM
    sysnl["nat"] = str(geom.nat())
    sysnl["ntyp"] = str(geom.ntyp())
    sysnl["ecutwfc"] = core.qe_num(cfg.ecutwfc)
    sysnl["ecutrho"] = core.qe_num(cfg.ecutrho)
    # input_dft is optional; if not set we remove it so QE reads XC from pseudopotentials
    if cfg.input_dft:
        sysnl["input_dft"] = core.qe_str(cfg.input_dft)
    else:
        sysnl.pop("input_dft", None)

    # Symmetry flags
    if cfg.nosym:
        sysnl["nosym"] = core.qe_bool(True)
    else:
        sysnl.pop("nosym", None)
    if cfg.noinv:
        sysnl["noinv"] = core.qe_bool(True)
    else:
        sysnl.pop("noinv", None)

    # Slab settings
    if cfg.system_kind == "slab" and cfg.assume_isolated and cfg.assume_isolated.lower() != "none":
        sysnl["assume_isolated"] = core.qe_str(cfg.assume_isolated)
    else:
        sysnl.pop("assume_isolated", None)

    # external E-field
    if cfg.tefield:
        sysnl["tefield"] = core.qe_bool(True)
        sysnl["dipfield"] = core.qe_bool(bool(cfg.dipfield))
        sysnl["edir"] = core.qe_num(int(cfg.edir))
        sysnl["eamp"] = core.qe_num(cfg.eamp)
        sysnl["eopreg"] = core.qe_num(cfg.eopreg)
    else:
        for k in ("tefield", "dipfield", "edir", "eamp", "eopreg"):
            sysnl.pop(k, None)

    # Occupations
    sysnl["occupations"] = core.qe_str(cfg.occupations)
    if cfg.occupations == "smearing":
        sysnl["smearing"] = core.qe_str(cfg.smearing)
        sysnl["degauss"] = core.qe_num(cfg.degauss_ry)
    else:
        sysnl.pop("smearing", None)
        sysnl.pop("degauss", None)

    # Magnetism
    # Clear spin-related keys, then set as needed
    for k in list(sysnl.keys()):
        kl = k.lower()
        if kl.startswith("starting_magnetization"):
            sysnl.pop(k, None)
    for k in ("nspin", "noncolin", "lspinorb"):
        sysnl.pop(k, None)

    species = geom.atomic_species()
    if cfg.magnetism == "collinear":
        sysnl["nspin"] = "2"
        for i, (sym, _m, _p) in enumerate(species, 1):
            m0 = float(cfg.starting_magnetization.get(sym, 0.0))
            sysnl[f"starting_magnetization({i})"] = core.qe_num(m0)
    elif cfg.magnetism == "noncolin":
        sysnl["noncolin"] = core.qe_bool(True)
        if cfg.soc:
            sysnl["lspinorb"] = core.qe_bool(True)
        for i, (sym, _m, _p) in enumerate(species, 1):
            m0 = float(cfg.starting_magnetization.get(sym, 0.0))
            sysnl[f"starting_magnetization({i})"] = core.qe_num(m0)
    else:
        # nonmag: default (no nspin/noncolin)
        pass

    # DFT+U
    if cfg.use_dftu:
        sysnl["lda_plus_u"] = core.qe_bool(True)
        sysnl["lda_plus_u_kind"] = str(int(cfg.lda_plus_u_kind))
        # Map sym->type index based on ATOMIC_SPECIES ordering
        sym_to_i = {sym: i for i, (sym, _m, _p) in enumerate(species, 1)}
        # Clear existing Hubbard_U/J0 keys
        for k in list(sysnl.keys()):
            if k.lower().startswith("hubbard_u") or k.lower().startswith("hubbard_j0"):
                sysnl.pop(k, None)
        for sym, u in cfg.hubbard_u.items():
            if sym not in sym_to_i:
                continue
            sysnl[f"Hubbard_U({sym_to_i[sym]})"] = core.qe_num(float(u))
        for sym, j0 in cfg.hubbard_j0.items():
            if sym not in sym_to_i:
                continue
            sysnl[f"Hubbard_J0({sym_to_i[sym]})"] = core.qe_num(float(j0))
    else:
        for k in ("lda_plus_u", "lda_plus_u_kind"):
            sysnl.pop(k, None)
        for k in list(sysnl.keys()):
            if k.lower().startswith("hubbard_u") or k.lower().startswith("hubbard_j0"):
                sysnl.pop(k, None)

    # ELECTRONS
    elec["conv_thr"] = f"{cfg.conv_thr:.6g}"
    elec["mixing_beta"] = core.qe_num(cfg.mixing_beta)
    elec["electron_maxstep"] = str(int(cfg.electron_maxstep))
    if cfg.diagonalization:
        elec["diagonalization"] = core.qe_str(cfg.diagonalization)
    if cfg.mixing_mode:
        elec["mixing_mode"] = core.qe_str(cfg.mixing_mode)

    # IONS
    ions["ion_dynamics"] = core.qe_str(cfg.ion_dynamics)

    # CELL (only for vc-relax)
    if cfg.relax_kind == "vc-relax":
        cell["cell_dynamics"] = core.qe_str(cfg.cell_dynamics)
        cell["press"] = core.qe_num(cfg.press_kbar)
        cell["press_conv_thr"] = core.qe_num(cfg.press_conv_thr)
        if cfg.cell_dofree:
            cell["cell_dofree"] = core.qe_str(cfg.cell_dofree)
        else:
            cell.pop("cell_dofree", None)
    else:
        # remove CELL namelist entries entirely
        nl.pop("CELL", None)

    # Apply user overrides at the end
    _apply_overrides(nl, cfg.overrides)

    # Cards: keep all from template except K_POINTS, then add new K_POINTS automatic
    out_cards: List[core.CardBlock] = []
    for c in (geom.cards or []):
        if c.name.upper() == "K_POINTS":
            continue
        out_cards.append(core.CardBlock(header=c.header, lines=list(c.lines)))

    out_cards.append(core.CardBlock(
        header="K_POINTS {automatic}",
        lines=[f"{cfg.kmesh[0]} {cfg.kmesh[1]} {cfg.kmesh[2]} {cfg.kshift[0]} {cfg.kshift[1]} {cfg.kshift[2]}"]
    ))

    # For annotation mode: minimal comments on key variables
    comments: Dict[Tuple[str, str], str] = {
        ("CONTROL", "calculation"): "relax = ions only; vc-relax = ions + cell",
        ("CONTROL", "etot_conv_thr"): "total energy convergence threshold (Ry) for ionic steps",
        ("CONTROL", "forc_conv_thr"): "force convergence threshold (Ry/Bohr) for ionic steps",
        ("SYSTEM", "ecutwfc"): "plane-wave cutoff for wavefunctions (Ry)",
        ("SYSTEM", "ecutrho"): "plane-wave cutoff for charge density (Ry)",
        ("ELECTRONS", "conv_thr"): "SCF convergence threshold",
        ("ELECTRONS", "mixing_beta"): "mixing parameter (0<beta<1)",
        ("IONS", "ion_dynamics"): "ionic minimization algorithm",
    }
    if cfg.relax_kind == "vc-relax":
        comments.update({
            ("CELL", "cell_dynamics"): "cell optimization algorithm",
            ("CELL", "press"): "external pressure (kbar)",
            ("CELL", "cell_dofree"): "degrees of freedom allowed for the cell",
        })

    # Namelist order
    ordered: List[Tuple[str, Dict[str, str]]] = []
    for name in ["CONTROL", "SYSTEM", "ELECTRONS", "IONS", "CELL"]:
        if name in nl:
            ordered.append((name, nl[name]))

    return ordered, out_cards, comments


def _find_geom_candidates(cwd: Path) -> List[Path]:
    """
    Find likely QE geometry/template input files in the current directory.
    """
    pats = ["*.in", "*.IN", "*.pw.in", "*.PW.in", "*.pwi", "*.PWI", "*.txt", "*.TXT"]
    seen = set()
    out: List[Path] = []
    for pat in pats:
        for p in sorted(cwd.glob(pat)):
            if not p.is_file():
                continue
            name = p.name
            # avoid generated targets
            if name.lower().startswith("espresso.opt.in"):
                continue
            if name.lower().endswith(".annotated.in"):
                continue
            if name in seen:
                continue
            seen.add(name)
            out.append(p)
    return out


def _prompt_geom_path(*, auto: bool = False) -> Path:
    """
    Ask user for a geometry/template file path (or auto-pick a reasonable default).
    """
    cwd = Path.cwd()
    candidates = _find_geom_candidates(cwd)

    # Default: geom.in if present, else first candidate, else geom.in
    if (cwd / "geom.in").exists():
        default_name = "geom.in"
    elif candidates:
        default_name = candidates[0].name
    else:
        default_name = "geom.in"

    if auto:
        # In auto mode we avoid prompting beyond the file selection.
        p = Path(default_name).expanduser()
        if not p.is_absolute():
            p = (cwd / p)
        if p.exists():
            return p.resolve()
        if candidates:
            return candidates[0].resolve()
        raise SystemExit("AUTO mode: no geometry/template input found. Put geom.in in the current directory.")

    print(core.hr("-"))
    if candidates:
        print("Found these candidate QE input files in the current directory:")
        for i, p in enumerate(candidates, 1):
            print(f"  {i}) {p.name}")
        print("  0) Enter a different path")

        # Default index if possible
        default_idx = 1
        try:
            default_idx = candidates.index(cwd / default_name) + 1
        except Exception:
            default_idx = 1

        while True:
            s = core.ask("Select a file number", str(default_idx), auto=False).strip()
            try:
                idx = int(s)
            except ValueError:
                print("Please enter a number.")
                continue

            if idx == 0:
                user_path = core.ask("Enter geometry/template file path", default_name, auto=False).strip()
                p = Path(user_path).expanduser()
                if not p.is_absolute():
                    p = (cwd / p)
                p = p.resolve()
                if not p.exists():
                    print(f"File not found: {p}")
                    continue
                return p

            if 1 <= idx <= len(candidates):
                return candidates[idx - 1].resolve()

            print("Out of range.")
    else:
        user_path = core.ask("Enter geometry/template file path", default_name, auto=False).strip()
        p = Path(user_path).expanduser()
        if not p.is_absolute():
            p = (cwd / p)
        p = p.resolve()
        if not p.exists():
            raise SystemExit(f"Geometry/template file not found: {p}")
        return p


def _autodetect_options_db() -> Optional[Path]:
    """
    Try to find an options DB automatically (so the user doesn't need --options-db).

    Search order:
      1) QE_OPTIONS_DB env var
      2) ./qe_options_db.json (cwd)
      3) <script_dir>/qe_options_db.json
      4) ~/.qe/qe_options_db.json or ~/.config/qe/qe_options_db.json
    """
    try:
        import os
        env = os.environ.get("QE_OPTIONS_DB", "") or ""
    except Exception:
        env = ""

    if env:
        p = Path(env).expanduser()
        if p.exists():
            return p.resolve()

    here = Path(__file__).resolve().parent
    homes: List[Path] = []
    try:
        homes = [Path.home() / ".qe", Path.home() / ".config" / "qe"]
    except Exception:
        homes = []

    for base in [Path.cwd(), here, *homes]:
        p = base / "qe_options_db.json"
        if p.exists():
            return p.resolve()

    return None



# -----------------------------------------------------------------------------
# Relax output helpers (pw.x): run + extract final geometry
# -----------------------------------------------------------------------------

_FINAL_BEGIN_RE = re.compile(r"^\s*Begin\s+final\s+coordinates\b", re.IGNORECASE)
_FINAL_END_RE = re.compile(r"^\s*End\s+final\s+coordinates\b", re.IGNORECASE)
_CELL_RE = re.compile(r"^\s*CELL_PARAMETERS\b", re.IGNORECASE)
_APOS_RE = re.compile(r"^\s*ATOMIC_POSITIONS\b", re.IGNORECASE)


def _extract_final_coordinates_cards(pw_output_text: str, *, nat: Optional[int] = None) -> Tuple[Optional[core.CardBlock], Optional[core.CardBlock]]:
    """
    Extract final CELL_PARAMETERS and ATOMIC_POSITIONS from pw.x stdout.

    - Prefer last 'Begin final coordinates' block if present.
    - Otherwise fall back to last occurrences in whole output.

    Returns: (cell_card, atomic_positions_card)
    """
    lines = pw_output_text.splitlines()

    def _extract_from_region(region: List[str]) -> Tuple[Optional[core.CardBlock], Optional[core.CardBlock]]:
        cell_idx = None
        for i, ln in enumerate(region):
            if _CELL_RE.match(ln):
                cell_idx = i

        cell_card: Optional[core.CardBlock] = None
        if cell_idx is not None:
            header = region[cell_idx].strip()
            cell_lines: List[str] = []
            k = cell_idx + 1
            while k < len(region) and len(cell_lines) < 3:
                ln = region[k].strip()
                if ln:
                    cell_lines.append(ln)
                k += 1
            if len(cell_lines) == 3:
                cell_card = core.CardBlock(header=header, lines=cell_lines)

        apos_idx = None
        for i, ln in enumerate(region):
            if _APOS_RE.match(ln):
                apos_idx = i

        apos_card: Optional[core.CardBlock] = None
        if apos_idx is not None:
            header = region[apos_idx].strip()
            pos_lines: List[str] = []
            k = apos_idx + 1
            while k < len(region):
                raw = region[k].strip()
                if not raw:
                    if pos_lines:
                        break
                    k += 1
                    continue
                if _FINAL_END_RE.match(raw):
                    break
                if _CELL_RE.match(raw) and pos_lines:
                    break
                if raw.upper().startswith("BEGIN") or raw.upper().startswith("END"):
                    if pos_lines:
                        break

                toks = raw.split()
                if len(toks) < 4:
                    break
                try:
                    float(toks[1].replace("D", "E").replace("d", "e"))
                    float(toks[2].replace("D", "E").replace("d", "e"))
                    float(toks[3].replace("D", "E").replace("d", "e"))
                except Exception:
                    break

                pos_lines.append(raw)
                if nat is not None and len(pos_lines) >= nat:
                    break
                k += 1

            if pos_lines:
                apos_card = core.CardBlock(header=header, lines=pos_lines)

        return cell_card, apos_card

    begins = [i for i, ln in enumerate(lines) if _FINAL_BEGIN_RE.match(ln)]
    if begins:
        start = begins[-1]
        end = None
        for j in range(start + 1, len(lines)):
            if _FINAL_END_RE.match(lines[j]):
                end = j
                break
        region = lines[start:end] if end is not None else lines[start:]
        cell, apos = _extract_from_region(region)
        if cell is not None and apos is not None:
            return cell, apos

    return _extract_from_region(lines)


def _run_pw_with_tee(*, mpiranks: int, pw_exec: str, input_in: Path, log_out: Path) -> int:
    """
    Run: mpirun -np <mpiranks> <pw_exec> < <input_in>
    and tee stdout/stderr to log_out.
    """
    cmd = ["mpirun", "-np", str(int(mpiranks)), pw_exec]
    print(core.hr("-"))
    print("Running (stdin redirect):")
    print("  " + " ".join(cmd) + f" < {input_in.name} | tee {log_out.name}")

    with input_in.open("r", encoding="utf-8", errors="ignore") as fin, log_out.open("w", encoding="utf-8", errors="ignore") as flog:
        p = subprocess.Popen(cmd, stdin=fin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert p.stdout is not None
        for line in p.stdout:
            sys.stdout.write(line)
            flog.write(line)
        return p.wait()


def _write_relaxed_geom_from_log(*, input_in: Path, log_file: Path, geom_out: Path) -> bool:
    """
    Create relax.espresso.geom.in with relaxed CELL_PARAMETERS + ATOMIC_POSITIONS.
    """
    if not log_file.exists():
        print(f"Log file not found: {log_file}")
        return False

    geom = core.parse_qe_input(input_in)
    nat = geom.nat()

    txt = log_file.read_text(encoding="utf-8", errors="ignore")
    cell_card, apos_card = _extract_final_coordinates_cards(txt, nat=nat)

    if apos_card is None:
        print("Could not find final ATOMIC_POSITIONS in the log (no 'Begin final coordinates' block and no parsable ATOMIC_POSITIONS).")
        return False

    cards: List[core.CardBlock] = []

    sp = geom.get_card("ATOMIC_SPECIES")
    if sp is not None:
        cards.append(core.CardBlock(header=sp.header, lines=list(sp.lines)))

    # Prefer extracted CELL; else fallback to input CELL_PARAMETERS
    if cell_card is None:
        c0 = geom.get_card("CELL_PARAMETERS")
        if c0 is not None:
            cell_card = core.CardBlock(header=c0.header, lines=list(c0.lines))
    if cell_card is not None:
        cards.append(cell_card)

    cards.append(apos_card)

    core.write_qe_input(geom_out, [], cards, annotate=False)
    print(core.hr("-"))
    print(f"Wrote relaxed geometry template: {geom_out}")
    return True

def main() -> None:
    """
    Run without mandatory CLI args:
      $ python3 qe_struct_opt_wizard_auto.py

    It will ask you for the geometry/template file path, and write:
      espresso.opt.in
    """
    ap = argparse.ArgumentParser(description="QE structure optimization input generator (relax / vc-relax).")
    ap.add_argument("--auto", action="store_true", help="Non-interactive (accept defaults after file selection).")
    ap.add_argument("--annotate", action="store_true", help="Also write espresso.opt.in.annotated.in")
    args = ap.parse_args()

    geom_path = _prompt_geom_path(auto=args.auto)

    # Output name fixed as requested
    out_path = (Path.cwd() / "espresso.opt.in").resolve()

    # Auto-load options DB if available (optional)
    options_db: Dict[str, Any] = {"programs": {}}
    opt_path = _autodetect_options_db()
    if opt_path:
        options_db = core.load_qe_options_db(opt_path)
        if (options_db.get("programs") or {}):
            print(f"Using options DB: {opt_path}")
        else:
            print(f"Found qe_options_db.json but structure not recognized. Ignoring: {opt_path}")
            options_db = {"programs": {}}
    else:
        print("No qe_options_db.json found. Using built-in fallback option lists.")

    geom = core.parse_qe_input(geom_path)

    cfg = _guess_defaults_from_geom(geom)
    cfg = _prompt_interactive(cfg, geom, options_db, auto=args.auto)

    nl_ordered, cards, comments = make_pw_struct_opt_input(geom, cfg)
    core.write_qe_input(out_path, nl_ordered, cards, annotate=False)
    print(core.hr("="))
    print(f"Wrote: {out_path}")

    if args.annotate:
        ann_path = out_path.with_suffix(out_path.suffix + ".annotated.in")
        core.write_qe_input(ann_path, nl_ordered, cards, annotate=True, comments=comments)
        print(f"Wrote: {ann_path}")

    # ------------------------------------------------------------------
    # Run command + (optional) run now + extract relaxed geometry
    # ------------------------------------------------------------------
    log_path = (Path.cwd() / "espresso.log.opt").resolve()
    geom_relaxed_path = (Path.cwd() / "relax.espresso.geom.in").resolve()

    print(core.hr("="))
    print("Run command (as you requested):")
    print(f"  mpirun -np 4 pw.x {out_path.name} | tee {log_path.name}")
    print("")
    print("NOTE: Standard pw.x usage is usually one of these:")
    print(f"  mpirun -np 4 pw.x -in {out_path.name} | tee {log_path.name}")
    print(f"  mpirun -np 4 pw.x <  {out_path.name} | tee {log_path.name}")

    # If the log already exists, offer extraction
    if log_path.exists() and core.ask_yes_no(f"Found {log_path.name}. Extract relaxed geometry to {geom_relaxed_path.name} now?", False, auto=args.auto):
        _write_relaxed_geom_from_log(input_in=out_path, log_file=log_path, geom_out=geom_relaxed_path)

    # Optional: run now
    if not args.auto and core.ask_yes_no("Run pw.x now (mpirun) and write espresso.log.opt?", False, auto=False):
        mpiranks = core.ask_int("MPI ranks (-np)", 8, minv=1, auto=False)
        pw_exec = core.ask("pw.x executable name", "pw.x", auto=False).strip() or "pw.x"
        rc = _run_pw_with_tee(mpiranks=mpiranks, pw_exec=pw_exec, input_in=out_path, log_out=log_path)
        print(core.hr("-"))
        print(f"pw.x finished with return code: {rc}")
        if rc == 0:
            _write_relaxed_geom_from_log(input_in=out_path, log_file=log_path, geom_out=geom_relaxed_path)
        else:
            print("pw.x did not finish successfully; not extracting relaxed geometry.")


if __name__ == "__main__":

    main()
