#!/usr/bin/env python3
"""
VASP_Wannier — interactive workflow for VASP → Wannier90 (PBE+SOC).

Runs in any folder. Sets up a 06_wann_pbe_soc/ subfolder, launches the
3-stage chain (VASP NSCF → wannier90.x → postw90.x), and plots results.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment & defaults
# ---------------------------------------------------------------------------
HERE         = Path(__file__).parent
TPL_INCAR    = HERE / "INCAR.template"
TPL_KPOINTS  = HERE / "KPOINTS.template"
TPL_RUNSH    = HERE / "run.sh.template"

DEFAULT_VASP_NCL = os.environ.get(
    "VASP_NCL",
    "/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_ncl",
)
DEFAULT_W90 = os.environ.get(
    "W90", "/home/shahi/software/gnu/wannier90-3.1.0/wannier90.x"
)
DEFAULT_PW90 = os.environ.get(
    "PW90", "/home/shahi/software/gnu/wannier90-3.1.0-mpi/postw90.x"
)
DEFAULT_MPI_PATH = "/home/shahi/software/gnu/openmpi-5.0.6/bin"
DEFAULT_NPROCS = os.environ.get("DFT_NPROCS", "4")
DEFAULT_FOLDER_NAME = "06_wann_pbe_soc"
DEFAULT_MESH = "8 8 4"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def col(s, c):
    codes = {"r": 31, "g": 32, "y": 33, "b": 34, "m": 35, "c": 36, "w": 37}
    return f"\033[{codes.get(c, 37)}m{s}\033[0m"


def banner(msg, color="c"):
    line = "=" * 72
    print(col(line, color))
    print(col(f"  {msg}", color))
    print(col(line, color))


def ask(prompt, default=None, choices=None):
    """Ask the user; return string or default."""
    suffix = f" [{default}]" if default is not None else ""
    if choices:
        suffix = f" {{{'/'.join(choices)}}}" + suffix
    while True:
        ans = input(f"{prompt}{suffix}: ").strip()
        if not ans and default is not None:
            return default
        if choices and ans not in choices:
            print(col(f"  must be one of: {choices}", "y"))
            continue
        if ans:
            return ans


def ask_yn(prompt, default="y"):
    a = ask(prompt + " (y/n)", default, choices=["y", "n", "Y", "N"]).lower()
    return a == "y"


def run(cmd, **kw):
    """Echo + run a shell command."""
    if isinstance(cmd, list):
        print(col(f"$ {' '.join(shlex.quote(c) for c in cmd)}", "b"))
    else:
        print(col(f"$ {cmd}", "b"))
    return subprocess.run(cmd, shell=isinstance(cmd, str), **kw)


def unit_name_for(cwd: Path) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", cwd.as_posix()).strip("_")
    return f"dft_vasp_wannier_{safe[-150:]}_{int(time.time())}"


# ---------------------------------------------------------------------------
# Auto-detection of source files
# ---------------------------------------------------------------------------
def detect_source(cwd: Path):
    """Find a sensible source for POSCAR, POTCAR, CHGCAR, OUTCAR for an
    SCF (with SOC) that we'll seed the Wannier NSCF from.
    Search order:
      ./CHGCAR + ./OUTCAR (current dir is a converged SCF)
      ../02_scf_soc/{CHGCAR, OUTCAR, POTCAR}
      ../02_scf/...
      ../scf_soc/..., ../scf/...
    """
    # Look in current dir, immediate subdirs, and parents (covers both
    # "running from inside P1" and "running from inside P1/06_wann_pbe_soc").
    candidates = [
        cwd,
        cwd / "02_scf_soc",   cwd / "02_scf",
        cwd / "scf_soc",      cwd / "scf",
        cwd / "../02_scf_soc", cwd / "../02_scf",
        cwd / "../scf_soc",    cwd / "../scf",
    ]
    src = None
    for c in candidates:
        c = c.resolve()
        if (c / "CHGCAR").is_file() and (c / "OUTCAR").is_file():
            src = c
            break
    return src


def detect_relax(cwd: Path):
    """Find POSCAR/CONTCAR for the cell geometry."""
    for c in [cwd / "01_relax", cwd / "relax",
              cwd / "../01_relax", cwd / "../relax", cwd]:
        c = c.resolve()
        for name in ("CONTCAR", "POSCAR"):
            p = c / name
            if p.is_file():
                return p
    return None


def detect_band_soc(cwd: Path):
    """Find a previous DFT line-mode band-structure folder (for K-path)."""
    for c in [cwd / "04_band_soc", cwd / "band_soc", cwd / "04_band",
              cwd / "../04_band_soc", cwd / "../band_soc", cwd / "../04_band"]:
        c = c.resolve()
        if (c / "KPOINTS").is_file():
            return c
    return None


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def grep_efermi(outcar: Path) -> float:
    """Last E-fermi value in OUTCAR."""
    ef = None
    for line in outcar.read_text().splitlines():
        if "E-fermi" in line:
            try:
                ef = float(line.split()[2])
            except (ValueError, IndexError):
                pass
    return ef


def grep_lowest_band(outcar: Path) -> float | None:
    """Lowest band-1 eigenvalue across the BZ from OUTCAR (sets dis_win_min).

    Uses the "band No.  band energies     occupation" header lines to anchor
    the search (so we don't pick up POTCAR projector descriptions, which
    also have a leading '1' followed by an energy in Rydberg).
    """
    txt = outcar.read_text()
    # Find every eigenvalue table; collect band-1 energy at each k-point.
    # Pattern:  "band No.  band energies     occupation\n   1   <E>   <occ>"
    energies = []
    for m in re.finditer(
        r"band No\.\s+band energies.*?\n\s*1\s+(-?\d+\.\d+)\s+",
        txt, flags=re.DOTALL,
    ):
        energies.append(float(m.group(1)))
    if energies:
        return min(energies)
    # Fallback: try EIGENVAL in the same folder
    eig = outcar.parent / "EIGENVAL"
    if eig.is_file():
        for line in eig.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "1":
                try:
                    return float(parts[1])
                except ValueError:
                    pass
    return None


def read_incar_value(incar: Path, key: str, default: str = "") -> str:
    """Return raw value of an INCAR key (string)."""
    if not incar.is_file():
        return default
    for line in incar.read_text().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip().upper() == key.upper():
            return v.split("!")[0].split("#")[0].strip()
    return default


def parse_poscar_species(poscar: Path):
    """Return (species, counts, total_atoms)."""
    lines = poscar.read_text().splitlines()
    species = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    return species, counts, sum(counts)


def parse_potcar_orbitals(potcar: Path):
    """For each species in POTCAR, return the VALENCE orbital channels
    (s, p, d). f-projectors that PAW includes for accuracy are filtered out
    since they are not wannierised in practice.

    Strategy: read the 'VRHFIN' line which lists valence electrons, e.g.
        VRHFIN =Te: 5s2 5p4
        VRHFIN =Zr: 4s2 4p6 4d2 5s2
    and infer which l-channels are populated.

    Returns: {species_name: ['s', 'p', 'd'], ...}
    """
    orb = {}
    for line in potcar.read_text(errors="ignore").splitlines():
        m = re.match(r"\s*VRHFIN\s*=\s*(\w+)\s*:\s*(.+)", line)
        if not m:
            continue
        sp, valence = m.group(1), m.group(2)
        channels = set()
        # VRHFIN format varies: 'Te: s2p4'  or  'Zr: 4s4p5s4d'.
        # In both cases any orbital channel appears as an s/p/d/f letter,
        # so just collect every such letter. (No false positives — VRHFIN
        # contains only orbital info.)
        for tok in re.findall(r"[spdf]", valence):
            channels.add(tok)
        # Default to s, p, d if parse failed
        if not channels:
            channels = {"s", "p", "d"}
        # Drop f from the default (PAW often lists 4f core states; not wannierised)
        channels.discard("f")
        # Stable ordering
        orb[sp] = [c for c in ("s", "p", "d") if c in channels]
    return orb


# ---------------------------------------------------------------------------
# Wannier90.win helpers
# ---------------------------------------------------------------------------
def kpoint_path_from_vaspkit_kpoints(kpfile: Path) -> str:
    """Convert VASPKIT line-mode KPOINTS to a Wannier Kpoint_Path block."""
    lines = kpfile.read_text().splitlines()
    # Find numeric k-points + labels (comments after '!')
    pts = []
    for L in lines[4:]:                  # skip header (4 lines)
        s = L.strip()
        if not s:
            continue
        if s.lower().startswith(("line", "rec", "frac", "cart")):
            continue
        parts = s.split("!")
        coords = parts[0].split()
        if len(coords) < 3:
            continue
        try:
            x, y, z = [float(coords[i]) for i in range(3)]
        except ValueError:
            continue
        lab = parts[1].strip() if len(parts) > 1 else "X"
        # Normalize wannier-friendly label
        lab = (lab.replace(r"\Gamma", "G").replace("Γ", "G").replace("_", ""))
        pts.append((lab, x, y, z))
    if len(pts) < 2:
        return ""
    # Pair consecutive (start, end) — VASPKIT line-mode uses blocks of 2
    out = []
    for i in range(0, len(pts) - 1, 2):
        a, b = pts[i], pts[i + 1]
        out.append(f"  {a[0]:<3s} {a[1]:8.4f} {a[2]:8.4f} {a[3]:8.4f}    "
                   f"{b[0]:<3s} {b[1]:8.4f} {b[2]:8.4f} {b[3]:8.4f}")
    return "\n".join(out)


def default_kpath_gamma_only() -> str:
    return ("  G  0.0    0.0    0.0       X  0.5    0.0    0.0\n"
            "  X  0.5    0.0    0.0       M  0.5    0.5    0.0\n"
            "  M  0.5    0.5    0.0       G  0.0    0.0    0.0")


# ---------------------------------------------------------------------------
# Main interactive flows
# ---------------------------------------------------------------------------
def setup_wannier_folder(cwd: Path, folder_name=DEFAULT_FOLDER_NAME):
    """Option 1 — set up a Wannier folder in cwd."""
    banner("Set up Wannier folder", "c")

    # ---- locate source SCF ----
    src = detect_source(cwd)
    if src is None:
        print(col("Could not auto-detect a converged SCF folder.", "y"))
        src_str = ask("Path to converged SCF folder (with CHGCAR+OUTCAR+POTCAR)",
                      default=str(cwd))
        src = Path(src_str).expanduser().resolve()
    print(f"  source SCF: {src}")

    # ---- locate geometry ----
    pos = detect_relax(cwd) or (src / "POSCAR")
    if not pos.is_file():
        pos = Path(ask("POSCAR / CONTCAR path", default=str(src / "POSCAR")))
    print(f"  geometry  : {pos}")

    # ---- destination folder ----
    folder_name = ask("Output folder name", default=folder_name)
    dest = cwd / folder_name
    if dest.exists() and not ask_yn(f"{dest} exists; overwrite?", default="n"):
        return
    dest.mkdir(exist_ok=True)
    print(f"  output    : {dest}")

    # ---- accuracy from source INCAR ----
    src_incar = src / "INCAR"
    encut    = read_incar_value(src_incar, "ENCUT",    "450")
    prec     = read_incar_value(src_incar, "PREC",     "Normal")
    lmaxmix  = read_incar_value(src_incar, "LMAXMIX",  "4")

    # ---- counts from POSCAR ----
    species, counts, natoms = parse_poscar_species(pos)
    print(f"  atoms: {dict(zip(species, counts))} (total {natoms})")

    # ---- projections from POTCAR ----
    pot = src / "POTCAR"
    orb_map = parse_potcar_orbitals(pot) if pot.is_file() else {}
    # Build projection block
    proj_lines = []
    print(col("\n  Suggested projections (from POTCAR channels):", "g"))
    for sp in species:
        ll = orb_map.get(sp, ["s", "p", "d"])
        print(f"    {sp} : {'; '.join(ll)}")
        proj_lines.append(f"  {sp} : {'; '.join(ll)}")
    if ask_yn("Edit projections?", default="n"):
        for i, sp in enumerate(species):
            line = ask(f"  projection for {sp}",
                       default=proj_lines[i].split(":", 1)[1].strip())
            proj_lines[i] = f"  {sp} : {line}"
    projections = "\n".join(proj_lines)

    # ---- Fermi level ----
    ef = grep_efermi(src / "OUTCAR")
    print(f"  E_F (from {src.name}/OUTCAR): {ef:.4f} eV" if ef else
          col("  WARNING: could not parse E_F", "y"))
    if ef is None:
        ef = float(ask("Enter E_F (eV)", default="0.0"))

    # ---- disentanglement window ----
    e_lo = grep_lowest_band(src / "OUTCAR")
    dis_win_min = (e_lo - 1.0) if e_lo is not None else (ef - 50.0)
    dis_win_max = ef + 7.0
    dis_froz_min = ef - 2.0
    dis_froz_max = ef + 2.0
    print(f"  Default disentanglement window:")
    print(f"    dis_win_min  = {dis_win_min:.2f}   dis_win_max  = {dis_win_max:.2f}")
    print(f"    dis_froz_min = {dis_froz_min:.2f}  dis_froz_max = {dis_froz_max:.2f}")
    if ask_yn("Edit windows?", default="n"):
        dis_win_min  = float(ask("dis_win_min",  default=f"{dis_win_min:.2f}"))
        dis_win_max  = float(ask("dis_win_max",  default=f"{dis_win_max:.2f}"))
        dis_froz_min = float(ask("dis_froz_min", default=f"{dis_froz_min:.2f}"))
        dis_froz_max = float(ask("dis_froz_max", default=f"{dis_froz_max:.2f}"))

    # ---- NBANDS / NUM_WANN ----
    # Roughly num_wann = total spinor projector count (VASP auto-counts).
    # Use 1.5x as a buffer for NBANDS.
    nwann_est = sum(
        len(orb_map.get(sp, ["s", "p", "d"])) * (2*0 + 2)  # spinors x... hmm placeholder
        for sp in species
    )
    # Simpler upper bound: total orbital channels x 2 atoms each x spinor 2
    n_proj = 0
    for sp, n in zip(species, counts):
        for ll in orb_map.get(sp, ["s", "p", "d"]):
            n_proj += (2 * {"s": 1, "p": 3, "d": 5, "f": 7}[ll]) * n
    nbands_default = max(120, int(n_proj * 1.15) + 12)
    # Cap at a sensible upper limit so a parser mistake doesn't blow memory
    nbands_default = min(nbands_default, 200)
    raw = ask("NBANDS", default=str(nbands_default))
    try:
        nbands = int(raw)
    except ValueError:
        print(col(f"  invalid NBANDS '{raw}', using {nbands_default}", "y"))
        nbands = nbands_default

    # ---- k-mesh ----
    mesh = ask("Monkhorst-Pack mesh for Wannier NSCF (e.g. '8 8 4')",
               default=DEFAULT_MESH)

    # ---- DOS mesh ----
    dos_mesh = ask("Dense MP mesh for postw90 DOS (e.g. '24 24 8')",
                   default="24 24 8")

    # ---- LWRITE_UNK ----
    lwrite_unk = ".TRUE." if ask_yn(
        "Write UNK files (real-space WF plots; large)?", default="n"
    ) else ".FALSE."

    # ---- K-path ----
    bp = detect_band_soc(cwd)
    if bp is not None:
        print(f"  K-path source: {bp / 'KPOINTS'}")
        kpath = kpoint_path_from_vaspkit_kpoints(bp / "KPOINTS")
    else:
        print(col("  No previous band folder found — using a default cubic K-path", "y"))
        kpath = default_kpath_gamma_only()

    # ---- MAGMOM ----
    magmom = ask(f"MAGMOM (typical non-magnetic: '{3*natoms}*0')",
                 default=f"{3*natoms}*0")

    # ---- write files ----
    incar = (TPL_INCAR.read_text()
             .replace("__SYSTEM__",       src.name)
             .replace("__ENCUT__",        encut)
             .replace("__PREC__",         prec)
             .replace("__LMAXMIX__",      lmaxmix)
             .replace("__MAGMOM__",       magmom)
             .replace("__NBANDS__",       str(nbands))
             .replace("__LWRITE_UNK__",   lwrite_unk)
             .replace("__PROJECTIONS__",  projections)
             .replace("__DIS_WIN_MIN__",  f"{dis_win_min:.2f}")
             .replace("__DIS_WIN_MAX__",  f"{dis_win_max:.2f}")
             .replace("__DIS_FROZ_MIN__", f"{dis_froz_min:.2f}")
             .replace("__DIS_FROZ_MAX__", f"{dis_froz_max:.2f}")
             .replace("__DOS_KMESH__",    dos_mesh)
             .replace("__KPOINT_PATH__",  kpath))
    (dest / "INCAR").write_text(incar)

    kp = TPL_KPOINTS.read_text().replace("__MESH__", mesh)
    (dest / "KPOINTS").write_text(kp)

    run_sh = (TPL_RUNSH.read_text()
              .replace("__VASP_NCL__", DEFAULT_VASP_NCL)
              .replace("__W90__",      DEFAULT_W90)
              .replace("__PW90__",     DEFAULT_PW90)
              .replace("__MPI_PATH__", DEFAULT_MPI_PATH)
              .replace("__NPROCS__",   DEFAULT_NPROCS))
    (dest / "run.sh").write_text(run_sh)
    os.chmod(dest / "run.sh", 0o755)

    shutil.copy(pos,             dest / "POSCAR")
    shutil.copy(src / "POTCAR",  dest / "POTCAR")
    shutil.copy(src / "CHGCAR",  dest / "CHGCAR")

    print(col("\nFiles written:", "g"))
    for f in ("INCAR", "KPOINTS", "POSCAR", "POTCAR", "CHGCAR", "run.sh"):
        sz = (dest / f).stat().st_size
        print(f"  {f:<10s} {sz:>14,d} bytes")

    # Save Fermi level for the plotter
    (dest / ".efermi").write_text(f"{ef:.6f}\n")

    print(col(f"\nSetup complete in {dest}", "g"))
    print(col(f"To launch: cd {dest} && ./run.sh", "c"))
    return dest


def setup_pressure_sweep(cwd: Path):
    """Option 2 — iterate over P*/ subdirs."""
    banner("Pressure sweep — set up Wannier in each P*/ folder", "c")
    pressure_dirs = sorted([p for p in cwd.iterdir() if p.is_dir()
                            and re.match(r"^[Pp]\d+$", p.name)])
    if not pressure_dirs:
        print(col(f"No P*/ subdirectories under {cwd}", "y"))
        return
    print(f"Found: {[p.name for p in pressure_dirs]}")
    folder_name = ask("Output folder name in each pressure",
                      default=DEFAULT_FOLDER_NAME)
    for pdir in pressure_dirs:
        print(col(f"\n----- {pdir.name} -----", "m"))
        try:
            setup_wannier_folder(pdir, folder_name)
        except Exception as e:
            print(col(f"  skipped {pdir.name}: {e}", "y"))


def launch_chain(cwd: Path):
    """Option 3 — bash run.sh in the current dir."""
    banner("Launch 3-stage Wannier chain", "c")
    if not (cwd / "run.sh").is_file():
        print(col(f"No run.sh in {cwd}", "y"))
        return
    nprocs = ask("NPROCS", default=DEFAULT_NPROCS)
    env = os.environ.copy()
    env["NPROCS"]   = nprocs
    env["VASP_NCL"] = env.get("VASP_NCL", DEFAULT_VASP_NCL)
    env["W90"]      = env.get("W90",      DEFAULT_W90)
    env["PW90"]     = env.get("PW90",     DEFAULT_PW90)
    if ask_yn("Run detached with nohup (survives terminal close)?", default="y"):
        unit = unit_name_for(cwd)
        systemd_cmd = [
            "systemd-run", "--user",
            f"--unit={unit}",
            f"--working-directory={cwd}",
            f"--setenv=NPROCS={nprocs}",
            f"--setenv=DFT_NPROCS={env.get('DFT_NPROCS', nprocs)}",
            f"--setenv=DFT_OMP_NUM_THREADS={env.get('DFT_OMP_NUM_THREADS', env.get('OMP_NUM_THREADS', '2'))}",
            f"--setenv=OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', '2')}",
            f"--setenv=VASP_NCL={env['VASP_NCL']}",
            f"--setenv=W90={env['W90']}",
            f"--setenv=PW90={env['PW90']}",
            "bash", "run.sh",
        ]
        res = run(systemd_cmd, cwd=str(cwd), env=env)
        if res.returncode == 0:
            print(col(f"Started systemd user unit: {unit}", "g"))
        else:
            print(col("systemd-run failed; falling back to nohup background launch", "y"))
            cmd = "nohup bash run.sh > vasp.stdout 2>&1 &"
            run(["bash", "-lc", cmd], cwd=str(cwd), env=env)
        time.sleep(3)
        print(col("Launched in background.  Watch live with:", "g"))
        print(f"   tail -f {cwd}/vasp.out")
        print(f"   tail -f {cwd}/w90.out")
        print(f"   tail -f {cwd}/postw90.out")
    else:
        run(["bash", "run.sh"], cwd=str(cwd), env=env)
        if ask_yn("\nRun plotter now?", default="y"):
            plot_menu(cwd)


def restart_plot_mode(cwd: Path):
    """Option 5 — re-run wannier90.x in plot-only mode with new K-path."""
    banner("Wannier90 restart=plot — regenerate band/DOS without re-MLWF", "c")
    win = cwd / "wannier90.win"
    if not win.is_file():
        print(col(f"No wannier90.win in {cwd}", "y"))
        return
    bp = detect_band_soc(cwd)
    if bp is not None:
        if ask_yn(f"Replace Kpoint_Path with one from {bp / 'KPOINTS'}?",
                  default="y"):
            new_path = kpoint_path_from_vaspkit_kpoints(bp / "KPOINTS")
            txt = win.read_text()
            txt = re.sub(r"Begin Kpoint_Path.*?End Kpoint_Path",
                         f"Begin Kpoint_Path\n{new_path}\nEnd Kpoint_Path",
                         txt, flags=re.DOTALL)
            if "restart" not in txt:
                txt = "restart = plot\n" + txt
            win.write_text(txt)
            print(col("  wannier90.win updated with new path + restart=plot", "g"))
    print(col("Launching wannier90.x …", "g"))
    env = os.environ.copy()
    env["PATH"] = f"{DEFAULT_MPI_PATH}:{env.get('PATH', '')}"
    run([DEFAULT_W90, "wannier90"], cwd=str(cwd), env=env)


def edit_w90win(cwd: Path):
    """Option 6 — open wannier90.win in $EDITOR."""
    win = cwd / "wannier90.win"
    if not win.is_file():
        print(col(f"No wannier90.win in {cwd}", "y"))
        return
    editor = os.environ.get("EDITOR", "nano")
    run([editor, str(win)])


def plot_menu(cwd: Path):
    """Option 4 — run the plotter (separate script for cleanliness)."""
    banner("Wannier plot menu", "c")
    plot_script = HERE / "plot_wannier.py"
    if not plot_script.is_file():
        print(col(f"plot_wannier.py missing from {HERE}", "r"))
        return
    run([sys.executable, str(plot_script)], cwd=str(cwd))


# ---------------------------------------------------------------------------
# Top-level menu
# ---------------------------------------------------------------------------
def detect_state(cwd: Path):
    s = []
    pos = (cwd / "POSCAR").is_file()
    chg_src = detect_source(cwd)
    win = (cwd / "wannier90.win").is_file()
    band_dat = (cwd / "wannier90_band.dat").is_file()
    s.append(("POSCAR",            "✓" if pos     else "✗"))
    s.append(("source SCF found",  "✓" if chg_src else "✗"))
    s.append(("wannier90.win",     "✓" if win     else "✗"))
    s.append(("wannier90_band.dat","✓" if band_dat else "✗"))
    return s


def main():
    cwd = Path.cwd()
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    while True:
        banner("VASP → Wannier90 interactive workflow", "c")
        print(f"  cwd: {cwd}")
        for k, v in detect_state(cwd):
            mark = col(v, "g") if v == "✓" else col(v, "y")
            print(f"  {mark}  {k}")
        print("\n  1) Set up Wannier folder in current dir")
        print("  2) Pressure sweep — set up under each P*/")
        print("  3) Launch 3-stage chain here")
        print("  4) Plot Wannier outputs (DOS / band / fat-band / overlay)")
        print("  5) wannier90 restart=plot — regenerate band only")
        print("  6) Edit wannier90.win")
        print("  c) Change working directory")
        print("  q) Quit\n")
        c = ask("Choice", default="q",
                choices=["1", "2", "3", "4", "5", "6", "c", "q"])
        if c == "1": setup_wannier_folder(cwd)
        elif c == "2": setup_pressure_sweep(cwd)
        elif c == "3": launch_chain(cwd)
        elif c == "4": plot_menu(cwd)
        elif c == "5": restart_plot_mode(cwd)
        elif c == "6": edit_w90win(cwd)
        elif c == "c":
            new = ask("New directory", default=str(cwd))
            p = Path(new).expanduser().resolve()
            if p.is_dir():
                cwd = p
            else:
                print(col(f"Not a directory: {p}", "y"))
        elif c == "q":
            break


if __name__ == "__main__":
    main()
