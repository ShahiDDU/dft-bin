#!/usr/bin/env python3
"""VASP_Topology — generalised topology-analysis workflow for any VASP+SOC system.

A sibling of VASP_Wannier under the DFT launcher. Designed to be material-agnostic:
the user runs it from the case directory; it discovers the surrounding pipeline
(02_scf_soc/, 06_wann_pbe_soc/ produced by VASP_Wannier) and offers a menu of
post-processing steps. Each step has a skip option that defaults to "run".

Menu structure (preserves existing tooling; only adds new capabilities):

  1. Set up 07_topology_trim_soc/ — 6-TRIM static SOC NSCF from converged CHGCAR
  2. Run TRIM static SOC (vasp_ncl)
  3. Z2/symmetry indicators via IrRep (reads WAVECAR; produces a one-line summary)
  4. WannierTools wt.in -> Z2_3D + WilsonLoop  (reads wannier90_hr.dat from 06_wann_pbe_soc)
  5. WannierTools surface spectral function  (slab Green-function, optional cleavage plane)
  6. AHC / Berry curvature via postw90.x  (reads existing wannier90.win + amn/mmn)
  7. Plot/summarise existing topology results
  8. Quit

The DFT-script convention (modify-only, never delete steps; every step has skip):
each menu entry asks "Run this step now? [Y/n/skip]"; default Enter = run.
"""
from __future__ import annotations
import os, re, sys, shlex, subprocess, shutil
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
TEMPLATES = HERE / "templates"

DEFAULT_VASP_NCL = os.environ.get(
    "VASP_NCL", "/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_ncl"
)
DEFAULT_WTX = os.environ.get(
    "WTX", "/home/shahi/software/gnu/wanniertools/bin/wt.x"
)
DEFAULT_IRREP = os.environ.get(
    "IRREP",
    "PYTHONPATH=/home/shahi/codex/VASP/.topology_tools "
    "/home/shahi/codex/VASP/.topology_tools/bin/irrep",
)
DEFAULT_PW90 = os.environ.get(
    "PW90", "/home/shahi/software/gnu/wannier90-3.1.0-mpi/postw90.x"
)
DEFAULT_MPI_PATH = "/home/shahi/software/gnu/openmpi-5.0.6/bin"
DEFAULT_NPROCS = os.environ.get("DFT_NPROCS", "4")
DEFAULT_OMP    = os.environ.get("DFT_OMP_NUM_THREADS", "2")
# Set by dft_tools/core_affinity.sh -- used to pin MPI ranks and single-process
# wt.x runs to non-contending CPU sets. Fall back to defaults if absent.
DEFAULT_RANKFILE = os.environ.get(
    "DFT_RANKFILE",
    f"/tmp/dft_openmpi_ecore_rankfile_{os.environ.get('USER','user')}_4x2",
)
DEFAULT_CPUSET   = os.environ.get("DFT_CPUSET", "16,17,18,19,20,21,22,23")
# wt.x is mostly serial, but still follows the shared DFT core policy so all
# DFT subsections use the same low-heat CPU set unless explicitly overridden.
WTX_CPUSET = os.environ.get("WTX_CPUSET", DEFAULT_CPUSET)

def mpi_env():
    """Build an environment dict with MPI/OMP paths + thread limits."""
    env = os.environ.copy()
    env["PATH"] = DEFAULT_MPI_PATH + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = (
        DEFAULT_MPI_PATH.replace("/bin", "/lib") + ":"
        + "/home/shahi/software/gnu/elpa-release_2024_05_001/lib:"
        + env.get("LD_LIBRARY_PATH", "")
    )
    env["OMP_NUM_THREADS"]     = DEFAULT_OMP
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["GOTO_NUM_THREADS"]     = "1"
    env["MKL_NUM_THREADS"]      = "1"
    env["BLIS_NUM_THREADS"]     = "1"
    env["OMP_WAIT_POLICY"]      = "PASSIVE"
    env["OMP_PROC_BIND"]        = "spread"
    env["OMP_PLACES"]           = "cores"
    return env

def mpi_run(exe, args="", logfile=None, cwd=None):
    """Launch an MPI job using DFT rankfile if present, else --bind-to core --map-by slot."""
    if Path(DEFAULT_RANKFILE).is_file():
        cmd = (f"taskset -c {DEFAULT_CPUSET} mpirun -np {DEFAULT_NPROCS} "
               f"--map-by rankfile:file={DEFAULT_RANKFILE} {exe} {args}")
    else:
        cmd = (f"mpirun -np {DEFAULT_NPROCS} "
               f"--bind-to core --map-by slot:PE={DEFAULT_OMP} {exe} {args}")
    if logfile:
        cmd += f" > {logfile} 2>&1"
    return run(cmd, cwd=cwd, env=mpi_env())

def wtx_run(args="", logfile=None, cwd=None):
    """Launch wt.x in parallel.

    The wt.x in this build is MPI-enabled (linked against OpenMPI). All the
    expensive tasks (Z2_3D, Wilsonloop, BulkFS, SlabSS, SlabBand) parallelise
    over k-points, so we always launch under mpirun -np $DFT_NPROCS using the
    same E-core rankfile as postw90/vasp_ncl. Running wt.x as a single
    process wastes a ~4× speed-up on this machine.
    """
    if Path(DEFAULT_RANKFILE).is_file():
        cmd = (f"taskset -c {DEFAULT_CPUSET} mpirun -np {DEFAULT_NPROCS} "
               f"--map-by rankfile:file={DEFAULT_RANKFILE} {DEFAULT_WTX} {args}")
    else:
        cmd = (f"mpirun -np {DEFAULT_NPROCS} --bind-to core --map-by slot:PE=1 "
               f"{DEFAULT_WTX} {args}")
    if logfile:
        cmd += f" > {logfile} 2>&1"
    return run(cmd, cwd=cwd, env=mpi_env())

# Subdir names — match VASP_Wannier defaults so the pipeline is composable.
SCF_DIR     = "02_scf_soc"
WANN_DIR    = "06_wann_pbe_soc"
TRIM_DIR    = "07_topology_trim_soc"
WCC_DIR     = "08_topology_wcc"
SURF_DIR    = "09_topology_surface"
AHC_DIR     = "10_topology_ahc"

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def col(s, c):
    codes = {"r": 31, "g": 32, "y": 33, "b": 34, "m": 35, "c": 36, "w": 37}
    return f"\033[{codes.get(c, 37)}m{s}\033[0m"

def banner(msg, color="c"):
    bar = "=" * max(40, len(msg) + 4)
    print(col(bar, color))
    print(col("  " + msg, color))
    print(col(bar, color))

def ask(prompt, default=None, choices=None):
    suff = f" [{default}]" if default else ""
    while True:
        raw = input(f"{prompt}{suff}: ").strip()
        if not raw and default is not None:
            return default
        if choices and raw not in choices:
            print(f"  please pick one of {choices}")
            continue
        return raw

def ask_yn(prompt, default="y"):
    """Yes/no/skip prompt. Returns True (run), False (skip)."""
    while True:
        raw = ask(prompt + " [Y=run / n=skip / s=skip]", default=default,
                  choices=["y", "Y", "n", "N", "s", "S", ""])
        if raw in ("y", "Y", ""):
            return True
        return False

def env_bool(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")

def env_or_ask(name, prompt, default=None):
    val = os.environ.get(name)
    if val is not None and val != "":
        print(f"{prompt} [{default}]: {val}  (from ${name})")
        return val
    return ask(prompt, default=default)

def run(cmd, cwd=None, env=None):
    """Run a shell command, streaming output. Returns exit code."""
    print(col(f"+ {cmd}", "y"))
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=env or os.environ.copy())
    return p.returncode

# ---------------------------------------------------------------------------
# Case discovery
# ---------------------------------------------------------------------------
def discover_case(cwd: Path):
    """Walk cwd to find SCF_DIR / WANN_DIR / structure files. Returns dict of
    paths, or {} if no recognised case."""
    info = {"cwd": cwd}
    for sub, key in [(SCF_DIR, "scf"), (WANN_DIR, "wann"),
                     (TRIM_DIR, "trim"), (WCC_DIR, "wcc"),
                     (SURF_DIR, "surf"), (AHC_DIR, "ahc")]:
        p = cwd / sub
        if p.is_dir():
            info[key] = p
    # Find POSCAR/CONTCAR
    for candidate in [cwd / "01_relax" / "CONTCAR",
                      cwd / SCF_DIR / "CONTCAR",
                      cwd / SCF_DIR / "POSCAR"]:
        if candidate.is_file():
            info["poscar"] = candidate
            break
    return info

# ---------------------------------------------------------------------------
# Step 1: Set up TRIM-only NSCF folder
# ---------------------------------------------------------------------------
TRIM_KPOINTS_TEMPLATE = """{case} Cmcm TRIM points for IrRep/parity screening
{nk}
Reciprocal
{trim_lines}
"""

# Default TRIM set for centrosymmetric oC Brillouin zone (Cmcm). For other
# space groups, the user should override via templates/TRIM_<spacegroup>.txt
# or by editing the KPOINTS manually before running step 2.
DEFAULT_TRIM_OC = [
    ("GM", (0.0, 0.0, 0.0)),
    ("S",  (0.0, 0.5, 0.0)),
    ("R",  (0.0, 0.5, 0.5)),
    ("Z",  (0.0, 0.0, 0.5)),
    ("Y",  (0.5, 0.5, 0.0)),
    ("T",  (0.5, 0.5, 0.5)),
]

INCAR_TRIM_TEMPLATE = """SYSTEM = {case} TRIM static SOC for IrRep

# Read converged SOC charge density from 02_scf_soc
ISTART = 0
ICHARG = 11

# Accuracy MUST match the source SCF
ENCUT       = {encut}
PREC        = Accurate
LREAL       = .FALSE.
LASPH       = .TRUE.
GGA_COMPAT  = .FALSE.
LMAXMIX     = 4
ADDGRID     = .TRUE.

# Static, NSCF
IBRION = -1
NSW    = 0
ISMEAR = 0
SIGMA  = 0.05
ALGO   = Normal
NELM   = 60
NELMIN = 1
EDIFF  = 1E-6

# SOC
LSORBIT       = .TRUE.
LNONCOLLINEAR = .TRUE.
SAXIS         = 0 0 1
ISYM          = 0
MAGMOM        = {magmom}
VOSKOWN       = 1
NBANDS        = {nbands}
"""

def step1_setup_trim(info):
    cwd = info["cwd"]
    if "scf" not in info:
        print(col(f"  No {SCF_DIR}/ found in {cwd}. Run VASP_Wannier (or your SCF) first.", "r"))
        return
    out = cwd / TRIM_DIR
    if out.exists():
        if not ask_yn(f"  {TRIM_DIR}/ exists. Overwrite?", default="n"):
            return
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # Stage POTCAR + CHGCAR + INCAR + KPOINTS + POSCAR
    scf = info["scf"]
    for fn in ("POTCAR", "POSCAR", "CHGCAR"):
        src = scf / fn
        if not src.exists():
            print(col(f"  WARN: {src} missing", "y"))
            continue
        os.symlink(src, out / fn)
    case = ask("Case name", default=cwd.name)
    encut = ask("ENCUT (eV)", default="450")
    nbands = ask("NBANDS", default="112")
    magmom = ask("MAGMOM (e.g. 24*0 for 12-atom spinor cell)", default="24*0")
    incar = INCAR_TRIM_TEMPLATE.format(
        case=case, encut=encut, nbands=nbands, magmom=magmom
    )
    (out / "INCAR").write_text(incar)
    trim_lines = "\n".join(
        f"  {kx:.6f}  {ky:.6f}  {kz:.6f}  1.0  ! {name}"
        for name, (kx, ky, kz) in DEFAULT_TRIM_OC
    )
    (out / "KPOINTS").write_text(
        TRIM_KPOINTS_TEMPLATE.format(
            case=case, nk=len(DEFAULT_TRIM_OC), trim_lines=trim_lines
        )
    )
    # run.sh — minimal mpi launch
    (out / "run.sh").write_text(f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /home/shahi/bin/dft_tools/core_affinity.sh ]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
export PATH={DEFAULT_MPI_PATH}:$PATH
export LD_LIBRARY_PATH=/home/shahi/software/gnu/elpa-release_2024_05_001/lib:/home/shahi/software/gnu/openmpi-5.0.6/lib:${{LD_LIBRARY_PATH:-}}
NP=${{NPROCS:-{DEFAULT_NPROCS}}}
RANKFILE=${{DFT_RANKFILE:-}}
CPUSET=${{DFT_CPUSET:-}}
if [ -n "$RANKFILE" ] && [ -f "$RANKFILE" ]; then
  taskset -c "$CPUSET" mpirun -np $NP --map-by rankfile:file=$RANKFILE {DEFAULT_VASP_NCL} 2>&1 | tee vasp.out
else
  mpirun -np $NP --bind-to core --map-by slot:PE=${{OMP_NUM_THREADS:-2}} {DEFAULT_VASP_NCL} 2>&1 | tee vasp.out
fi
""")
    (out / "run.sh").chmod(0o755)
    print(col(f"  Wrote {out}/INCAR, KPOINTS, POSCAR, POTCAR (symlinked), CHGCAR, run.sh", "g"))
    print(col(f"  Next: launch with menu 2 (or `cd {out.relative_to(cwd)} && bash run.sh`).", "c"))

# ---------------------------------------------------------------------------
# Step 2: Run the TRIM static SOC
# ---------------------------------------------------------------------------
def step2_run_trim(info):
    if "trim" not in info:
        info["trim"] = info["cwd"] / TRIM_DIR
    out = info["trim"]
    if not (out / "run.sh").is_file():
        print(col("  No run.sh — run step 1 first.", "r"))
        return
    run("bash run.sh", cwd=out)

# ---------------------------------------------------------------------------
# Step 3: IrRep symmetry indicators
# ---------------------------------------------------------------------------
def step3_irrep(info):
    if "trim" not in info:
        print(col("  No 07_topology_trim_soc/ — run step 1+2 first.", "r"))
        return
    out = info["trim"]
    kpnames = ",".join(name for name, _ in DEFAULT_TRIM_OC)
    nk = len(DEFAULT_TRIM_OC)
    kpoints = ",".join(str(i+1) for i in range(nk))
    ibend = int(ask("IrRep -IBend (band index up to which irreps are computed)",
                    default="84"))
    ecut = ask("IrRep -Ecut (eV; usually 50)", default="50")
    cmd = (f"{DEFAULT_IRREP} -code=vasp -spinor -Ecut={ecut} -EF=auto "
           f"-IBend={ibend} -groupKramers -searchcell --time-reversal "
           f"--symmetry-indicators "
           f"-kpoints={kpoints} -kpnames={kpnames} "
           f"-fWAV=WAVECAR -fPOS=POSCAR")
    irrep_log = out / "irrep.log"
    run(f"{cmd} | tee {irrep_log}", cwd=out)
    # extract headline numbers
    txt = irrep_log.read_text() if irrep_log.exists() else ""
    indicators = re.findall(
        r"^\s*(z\w+)\s*=\s*([\-\d.]+)", txt, flags=re.MULTILINE
    )
    if indicators:
        print(col("  --- Symmetry indicators ---", "g"))
        for name, val in indicators:
            print(f"    {name} = {val}")

# ---------------------------------------------------------------------------
# Step 4: WannierTools Z2_3D + WilsonLoop
# ---------------------------------------------------------------------------
WT_IN_TEMPLATE = """&TB_FILE
Hrfile = 'wannier90_hr.dat'
Package = 'VASP'
/

LATTICE
Angstrom
{lattice_block}

ATOM_POSITIONS
{n_atoms}
Direct
{atom_block}

PROJECTORS
{projector_counts}
{projector_block}

SURFACE
{surface_block}

&CONTROL
Z2_3D_calc       = T
Wilsonloop_calc  = T
BulkBand_calc    = F
BulkFS_calc      = F
SlabBand_calc    = F
SlabSS_calc      = F
/

&SYSTEM
NSLAB        = {nslab}
NumOccupied  = {nocc}
SOC          = 1
E_FERMI      = {efermi}
/

&PARAMETERS
Eta_Arc      = 0.001
E_arc        = 0.0
OmegaNum     = 201
OmegaMin     = -1.0
OmegaMax     =  1.0
Nk1          = {nk}
Nk2          = {nk}
Nk3          = {nk}
NP           = 2
/

KCUBE_BULK
 0.00  0.00  0.00
 1.00  0.00  0.00
 0.00  1.00  0.00
 0.00  0.00  1.00
"""

def step4_wcc(info):
    if "wann" not in info:
        print(col(f"  No {WANN_DIR}/ — run VASP_Wannier first.", "r"))
        return
    wann = info["wann"]
    if not (wann / "wannier90_hr.dat").exists():
        print(col("  wannier90_hr.dat missing — Wannier run did not complete.", "r"))
        return
    cwd = info["cwd"]
    out = cwd / WCC_DIR
    out.mkdir(exist_ok=True)
    required = [out / f"wanniercenter3D_Z2_{i}.dat" for i in range(1, 7)]
    required.append(out / "WT.out")
    if all(p.exists() and p.stat().st_size > 0 for p in required) and not env_bool("DFT_WCC_FORCE"):
        print(col(f"  Existing complete WCC outputs found in {out}; skipping. Set DFT_WCC_FORCE=1 to rerun.", "g"))
        return
    # Symlink the hr.dat + structure file
    for fn in ("wannier90_hr.dat", "POSCAR", "wannier90_centres.xyz"):
        tgt = out / fn
        src = wann / fn
        if tgt.exists() or tgt.is_symlink():
            tgt.unlink()
        if src.exists():
            os.symlink(src, tgt)
    # Build wt.in from templates -- the user can override defaults
    # at the prompts. The lattice + atom block come from POSCAR.
    lattice_block, n_atoms, atom_block = _wt_lattice_from_poscar(out / "POSCAR")
    # Number of occupied bands and Fermi level: parse from VASP OUTCAR if SCF dir is known
    nocc = int(env_or_ask("DFT_WCC_NUM_OCC", "Number of occupied bands (half of NBANDS for SOC, e.g. 80)",
                          default="80"))
    efermi = env_or_ask("DFT_WCC_EFERMI", "Fermi level (eV; from SCF OUTCAR)", default="0.0")
    nk = env_or_ask("DFT_WCC_NK", "WCC mesh Nk1=Nk2=Nk3 (default 41 -> ~1 h)", default="41")
    nslab = env_or_ask("DFT_WCC_NSLAB", "Slab thickness (NSLAB; only used if slab calc enabled later)",
                       default="30")
    # Surface block: default for orthorhombic; user can override
    surface = env_or_ask(
        "DFT_WCC_SURFACE",
        "SURFACE matrix (in-plane R1', R2', out-of-plane R3'; "
        "primitive frac coords). Enter 'default' for "
        "(1,1,0)(0,0,1)(-1,1,0) [Cmcm (010) cleavage]",
        default="default",
    )
    if surface == "default":
        surface_block = " 1  1  0\n 0  0  1\n-1  1  0"
    else:
        surface_block = surface
    # Projector block — derived from POSCAR species + default oC choice
    projector_counts, projector_block = _wt_projectors_default(out / "POSCAR")
    wt = WT_IN_TEMPLATE.format(
        lattice_block=lattice_block,
        n_atoms=n_atoms,
        atom_block=atom_block,
        projector_counts=projector_counts,
        projector_block=projector_block,
        surface_block=surface_block,
        nslab=nslab, nocc=nocc, efermi=efermi, nk=nk,
    )
    (out / "wt.in").write_text(wt)
    print(col(f"  Wrote {out}/wt.in", "g"))
    launch_env = os.environ.get("DFT_WCC_LAUNCH")
    launch = env_bool("DFT_WCC_LAUNCH", default=False)
    if launch_env is None:
        launch = ask_yn("  Launch wt.x now?", default="y")
    if launch:
        wtx_run(logfile="WT.log", cwd=out)
        missing = [p.name for p in required if not (p.exists() and p.stat().st_size > 0)]
        if missing:
            print(col(f"  WCC run finished but required outputs are missing: {', '.join(missing)}", "r"))
            raise RuntimeError("Incomplete WCC outputs")
        print(col("  Outputs:", "g"))
        for f in sorted(out.glob("wanniercenter3D_Z2_*.dat")):
            print(f"    {f.name}")
    else:
        print(col("  Setup-only mode: wt.x was not launched.", "y"))

def _wt_lattice_from_poscar(poscar: Path):
    lines = poscar.read_text().splitlines()
    scale = float(lines[1].split()[0])
    vecs = [list(map(float, lines[i].split())) for i in (2, 3, 4)]
    block = "\n".join("  {:.10f} {:.10f} {:.10f}".format(*[v*scale for v in r])
                      for r in vecs)
    # atoms
    species = lines[5].split()
    counts = list(map(int, lines[6].split()))
    n_atoms = sum(counts)
    # Direct or Cartesian?
    direct = lines[7].lower().startswith("d")
    atom_lines = []
    idx = 8
    for sp, n in zip(species, counts):
        for _ in range(n):
            parts = lines[idx].split()
            x, y, z = map(float, parts[:3])
            atom_lines.append(f"{sp}    {x:.10f}   {y:.10f}   {z:.10f}")
            idx += 1
    return block, n_atoms, "\n".join(atom_lines)

def _wt_projectors_default(poscar: Path):
    lines = poscar.read_text().splitlines()
    species = lines[5].split()
    counts = list(map(int, lines[6].split()))
    # Default: Te-like -> 4 (s,pz,px,py); Zr-like -> 9 (s,p,d). Customise per element.
    per_atom_block = []
    per_atom_count = []
    for sp, n in zip(species, counts):
        if sp in ("Te", "Se", "S", "O", "N", "C"):
            block = f"{sp}  s pz px py"
            count = 4
        elif sp in ("Zr", "Hf", "Ti", "Y", "La", "Ce", "V", "Cr", "Mn", "Fe", "Co", "Ni"):
            block = f"{sp}  s pz px py dz2 dxz dyz dx2-y2 dxy"
            count = 9
        else:
            block = f"{sp}  s pz px py"
            count = 4
        for _ in range(n):
            per_atom_block.append(block)
            per_atom_count.append(count)
    return " ".join(map(str, per_atom_count)), "\n".join(per_atom_block)

# ---------------------------------------------------------------------------
# Step 5: surface spectral function via WannierTools slab
# ---------------------------------------------------------------------------
def step5_surface(info):
    if "wcc" not in info:
        print(col(f"  Run step 4 first to set up {WCC_DIR}/ + wt.in.", "r"))
        return
    src = info["wcc"]
    out = info["cwd"] / SURF_DIR
    out.mkdir(exist_ok=True)
    # Clone wt.in, enable SlabSS_calc and SlabBand_calc
    wt_in = src / "wt.in"
    if not wt_in.exists():
        print(col("  wt.in missing in WCC dir.", "r"))
        return
    txt = wt_in.read_text()
    txt = txt.replace("Z2_3D_calc       = T", "Z2_3D_calc       = F")
    txt = txt.replace("Wilsonloop_calc  = T", "Wilsonloop_calc  = F")
    txt = txt.replace("SlabBand_calc    = F", "SlabBand_calc    = T")
    txt = txt.replace("SlabSS_calc      = F", "SlabSS_calc      = T")
    (out / "wt.in").write_text(txt)
    for fn in ("wannier90_hr.dat", "POSCAR"):
        if (src / fn).exists():
            try: os.symlink(src / fn, out / fn)
            except FileExistsError: pass
    if ask_yn("  Launch wt.x for surface spectral function (this is heavy, ~hours)?",
              default="y"):
        wtx_run(logfile="WT_surf.log", cwd=out)

# ---------------------------------------------------------------------------
# Step 6: AHC via postw90.x
# ---------------------------------------------------------------------------
AHC_BLOCK = """
berry            = .true.
berry_task       = ahc
berry_kmesh      = {kx} {ky} {kz}
fermi_energy     = {ef}
"""

def step6_ahc(info):
    if "wann" not in info:
        print(col(f"  No {WANN_DIR}/ — run VASP_Wannier first.", "r"))
        return
    src = info["wann"]
    out = info["cwd"] / AHC_DIR
    out.mkdir(exist_ok=True)
    # Copy wannier90.* and add berry block to wannier90.win
    base = src / "wannier90.win"
    if not base.exists():
        print(col("  wannier90.win not found.", "r"))
        return
    win = base.read_text()
    ef = ask("Fermi level (eV)", default="0.0")
    kmesh = ask("AHC k-mesh (kx ky kz)", default="50 50 25")
    kx, ky, kz = kmesh.split()
    win += AHC_BLOCK.format(kx=kx, ky=ky, kz=kz, ef=ef)
    (out / "wannier90.win").write_text(win)
    for fn in ("wannier90_hr.dat", "wannier90.chk", "wannier90.amn",
               "wannier90.mmn", "wannier90.eig"):
        if (src / fn).exists():
            try: os.symlink(src / fn, out / fn)
            except FileExistsError: pass
    if ask_yn("  Launch postw90.x (AHC integration)?", default="y"):
        mpi_run(DEFAULT_PW90, args="wannier90", logfile="postw90_ahc.log", cwd=out)

# ---------------------------------------------------------------------------
# Steps 8-11: Wannier-based transport (boltzwann, kubo optic, shc, FS)
# ---------------------------------------------------------------------------
BOLTZ_DIR  = "11_topology_boltz"
KUBO_DIR   = "12_topology_optic"
SHC_DIR    = "13_topology_shc"
FS_DIR     = "14_topology_fs"
BTP2_DIR   = "15_btp2_pbe_soc"
DOS_DIR    = "03_dos_soc"          # source of dense-mesh vasprun.xml for BTP2

BOLTZ_BLOCK = """
boltzwann                = .true.
boltz_calc_also_dos      = .true.
boltz_2d_dir             = no
boltz_dos_energy_step    = 0.005
boltz_kmesh              = {kx} {ky} {kz}
boltz_tmin               = {tmin}
boltz_tmax               = {tmax}
boltz_tstep              = {tstep}
boltz_mu_min             = -0.5
boltz_mu_max             =  0.5
boltz_mu_step            = 0.01
boltz_relax_time         = {tau}
fermi_energy             = {ef}
"""

KUBO_BLOCK = """
berry            = .true.
berry_task       = kubo
berry_kmesh      = {kx} {ky} {kz}
kubo_freq_min    = {wmin}
kubo_freq_max    = {wmax}
kubo_freq_step   = {wstep}
kubo_smr_fixed_en_width = {smear}
fermi_energy     = {ef}
"""

SHC_BLOCK = """
berry            = .true.
berry_task       = shc
berry_kmesh      = {kx} {ky} {kz}
shc_freq_scan    = .false.
shc_alpha        = 1
shc_beta         = 2
shc_gamma        = 3
fermi_energy     = {ef}
"""

def _setup_postw90_block(info, sub_dir, block_template, prompts, default_ef="0.0"):
    """Common helper: stage existing 06_wann_pbe_soc inputs, append a task block to
    wannier90.win, and optionally run postw90 (always via mpi_run with ecore4x2)."""
    if "wann" not in info:
        print(col(f"  No {WANN_DIR}/ — run VASP_Wannier first.", "r"))
        return
    src = info["wann"]
    base = src / "wannier90.win"
    if not base.exists():
        print(col("  wannier90.win missing in 06_wann_pbe_soc.", "r"))
        return
    out = info["cwd"] / sub_dir
    out.mkdir(exist_ok=True)
    # Symlink Wannier inputs
    for fn in ("wannier90_hr.dat", "wannier90.chk", "wannier90.amn",
               "wannier90.mmn", "wannier90.eig", "wannier90_centres.xyz"):
        tgt = out / fn
        if tgt.is_symlink() or tgt.exists():
            tgt.unlink()
        if (src / fn).exists():
            os.symlink(src / fn, tgt)
    # Strip any pre-existing berry/boltzwann/fermi from the win, then append our block
    win = base.read_text()
    import re as _re
    for key in ("^berry\\s*=", "^berry_task\\s*=", "^berry_kmesh\\s*=",
                "^boltzwann\\s*=", "^boltz_\\w+\\s*=", "^kubo_\\w+\\s*=",
                "^shc_\\w+\\s*=", "^fermi_energy\\s*="):
        win = _re.sub(key+".*$", "", win, flags=_re.MULTILINE)
    answers = {}
    for var, prompt, default in prompts:
        answers[var] = ask(prompt, default=default)
    answers["ef"] = ask("Fermi level (eV; from SCF OUTCAR)", default=default_ef)
    win = win.rstrip() + "\n\n! ===== task block appended by VASP_Topology =====\n"
    win += block_template.format(**answers)
    (out / "wannier90.win").write_text(win)
    print(col(f"  Wrote {out}/wannier90.win", "g"))
    # Refuse to launch if another heavy job is alive (thermal rule).
    busy = subprocess.run("pgrep -x postw90.x vasp_ncl wt.x",
                          shell=True, capture_output=True).returncode == 0
    if busy:
        print(col("  Another heavy MPI job is running; refusing to start (thermal rule). "
                  "Re-invoke this step when the workstation is idle.", "y"))
        return
    if ask_yn("  Launch postw90.x now?", default="y"):
        mpi_run(DEFAULT_PW90, args="wannier90",
                logfile=f"postw90_{sub_dir.split('_',2)[-1]}.log", cwd=out)

def step8_boltz(info):
    """T1: Boltzmann transport via postw90.x boltzwann."""
    _setup_postw90_block(
        info, BOLTZ_DIR, BOLTZ_BLOCK,
        prompts=[
            ("kx", "boltz_kmesh kx", "80"),
            ("ky", "boltz_kmesh ky", "80"),
            ("kz", "boltz_kmesh kz", "40"),
            ("tmin", "T_min (K)", "50"),
            ("tmax", "T_max (K)", "400"),
            ("tstep", "T step (K)", "25"),
            ("tau", "Relaxation time (fs)", "10.0"),
        ],
    )

def step9_optic(info):
    """T2: Optical conductivity via postw90.x kubo."""
    _setup_postw90_block(
        info, KUBO_DIR, KUBO_BLOCK,
        prompts=[
            ("kx", "berry_kmesh kx", "40"),
            ("ky", "berry_kmesh ky", "40"),
            ("kz", "berry_kmesh kz", "20"),
            ("wmin", "kubo_freq_min (eV)", "0.0"),
            ("wmax", "kubo_freq_max (eV)", "4.0"),
            ("wstep", "kubo_freq_step (eV)", "0.01"),
            ("smear", "kubo_smr_fixed_en_width (eV)", "0.05"),
        ],
    )

def step10_shc(info):
    """T3: Spin Hall conductivity via postw90.x shc."""
    _setup_postw90_block(
        info, SHC_DIR, SHC_BLOCK,
        prompts=[
            ("kx", "berry_kmesh kx", "40"),
            ("ky", "berry_kmesh ky", "40"),
            ("kz", "berry_kmesh kz", "20"),
        ],
    )

def step12_btp2(info):
    """T4: BoltzTraP2 transport directly from VASP PBE+SOC bands.

    Uses the existing 03_dos_soc/vasprun.xml (dense uniform Monkhorst-Pack mesh),
    interpolates with multiplier 5, integrates σ(μ,T), S(μ,T), κ(μ,T) at
    T = 50..400 K in 50 K steps, and runs `btp2 dope` for p- and n-type
    doping at ±[10^18, 10^19, 10^20] cm^-3.

    Output goes to 15_btp2_pbe_soc/ and includes:
      interpolation.bt2          - cached interpolation
      interpolation.btj          - integrated transport (full μ-sweep)
      interpolation.condtens     - σ tensor (text)
      interpolation.trace        - trace + DOS (text)
      interpolation.dope.condtens / .trace - doping-dependent results

    Does NOT require Wannier — works straight from VASP.
    """
    cwd = info["cwd"]
    dos = cwd / DOS_DIR
    vx = dos / "vasprun.xml"
    if not vx.exists():
        print(col(f"  No {DOS_DIR}/vasprun.xml — run a dense-mesh non-SCF SOC calc first.", "r"))
        return
    out = cwd / BTP2_DIR
    out.mkdir(exist_ok=True)
    # link the source vasprun.xml into our work dir
    link = out / "vasprun.xml"
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(vx, link)

    btp2_bin = shutil.which("btp2") or os.path.expanduser("~/.local/bin/btp2")
    if not Path(btp2_bin).exists():
        print(col("  btp2 not found in PATH or ~/.local/bin — `pip install BoltzTraP2`.", "r"))
        return

    multiplier = ask("Fourier-interpolation multiplier", default="5")
    t_range    = ask("Temperature range [K] (min:max:delta or comma list)",
                     default="50:400:50")
    dop_list   = ask("Doping levels [1/cm^3] (comma-separated; negative = holes)",
                     default="-1e20,-1e19,-1e18,1e18,1e19,1e20")
    nworkers   = ask("BTP2 workers (parallel processes)", default="2")

    # 1) interpolate
    bt2_file = out / "interpolation.bt2"
    if bt2_file.exists():
        if not ask_yn("  .bt2 already exists — overwrite?", default="n"):
            print(col("  Reusing existing .bt2", "y"))
        else:
            bt2_file.unlink()

    if not bt2_file.exists():
        busy = subprocess.run("pgrep -x postw90.x vasp_ncl wt.x wannier90.x",
                              shell=True, capture_output=True).returncode == 0
        if busy and not ask_yn("  Another heavy job is running; continue anyway (BTP2 is light)?", default="n"):
            return
        print(col(f"  btp2 interpolate -m {multiplier} {out}", "c"))
        run([btp2_bin, "-n", nworkers, "interpolate", "-m", str(multiplier), str(out)],
            cwd=out)
        if not bt2_file.exists():
            print(col("  btp2 interpolate FAILED", "r"))
            return

    # 2) integrate (full μ-sweep)
    btj = out / "interpolation.btj"
    if not btj.exists() or ask_yn("  Re-run integrate (μ-sweep)?", default="n"):
        print(col(f"  btp2 integrate {bt2_file} {t_range}", "c"))
        run([btp2_bin, "-n", nworkers, "integrate", str(bt2_file), t_range], cwd=out)
        if not btj.exists():
            print(col("  btp2 integrate FAILED", "r"))
            return
        print(col("  ✓ integrate done", "g"))

    # 3) dope
    dope_trace = out / "interpolation.dope.trace"
    if not dope_trace.exists() or ask_yn("  Re-run dope sweep?", default="n"):
        print(col(f"  btp2 dope {bt2_file} {t_range} {dop_list}", "c"))
        run([btp2_bin, "-n", nworkers, "dope", str(bt2_file), t_range, dop_list], cwd=out)
        if not dope_trace.exists():
            print(col("  btp2 dope FAILED", "r"))
            return
        print(col("  ✓ dope done", "g"))

    # 4) quick summary at T=300, electroneutrality and ±1e20
    if (out / "interpolation.trace").exists():
        print(col("--- BTP2 at T=300 K, ambient μ (electroneutral) ---", "c"))
        try:
            import numpy as _np
            d = _np.loadtxt(out / "interpolation.trace", comments="#")
            T = d[:, 1]
            mask = (T == 300.0)
            if mask.any():
                Ef_Ry = d[mask, 0]; N = d[mask, 2]; S = d[mask, 4]
                sig = d[mask, 5]
                idx0 = int(_np.argmin(_np.abs(N)))
                print(f"  electroneutral row: S = {S[idx0]*1e6:.1f} μV/K, "
                      f"σ/τ = {sig[idx0]:.3e} 1/Ωms, τ=10 fs → σ = {sig[idx0]*1e-14:.3e} S/m")
        except Exception as _e:
            print(f"  (summary parse: {_e})")
    print(col(f"  Output in {out}/  (.bt2, .btj, .condtens, .trace, .dope.*)", "g"))
    print(col("  For pressure-series figures, see "
              "topology_pipeline/bin/run_btp2_all.sh and run_btp2_dope.sh.", "y"))

def step11_fs(info):
    """S1: Bulk Fermi surface via WannierTools BulkFS_calc."""
    if "wann" not in info:
        print(col(f"  No {WANN_DIR}/ — run VASP_Wannier first.", "r"))
        return
    out = info["cwd"] / FS_DIR
    out.mkdir(exist_ok=True)
    src_wcc = info["cwd"] / WCC_DIR
    template_wt = (src_wcc / "wt.in") if (src_wcc / "wt.in").exists() else None
    if template_wt is None:
        print(col("  No 08_topology_wcc/wt.in to use as template. Run step 4 first.", "r"))
        return
    import re as _re
    wt = template_wt.read_text()
    wt = _re.sub(r"Z2_3D_calc\s*=\s*T", "Z2_3D_calc               = F", wt)
    wt = _re.sub(r"Wilsonloop_calc\s*=\s*T", "Wilsonloop_calc          = F", wt)
    wt = _re.sub(r"BulkFS_calc\s*=\s*F", "BulkFS_calc              = T", wt)
    (out / "wt.in").write_text(wt)
    for fn in ("wannier90_hr.dat", "POSCAR", "wannier90_centres.xyz"):
        tgt = out / fn
        if tgt.is_symlink() or tgt.exists():
            tgt.unlink()
        src = info["wann"] / fn
        if src.exists():
            os.symlink(src, tgt)
    print(col(f"  Wrote {out}/wt.in (BulkFS_calc enabled)", "g"))
    busy = subprocess.run("pgrep -x postw90.x vasp_ncl wt.x",
                          shell=True, capture_output=True).returncode == 0
    if busy:
        print(col("  Another heavy job is running; refusing to start (thermal rule).", "y"))
        return
    if ask_yn("  Launch wt.x for Fermi surface now?", default="y"):
        wtx_run(logfile="WT_fs.log", cwd=out)

# ---------------------------------------------------------------------------
# Step 7: plot/summary
# ---------------------------------------------------------------------------
def step7_summary(info):
    cwd = info["cwd"]
    banner(f"Topology summary for {cwd}", "g")
    # IrRep result
    irrep_log = cwd / TRIM_DIR / "irrep.log"
    if irrep_log.exists():
        print(col("--- IrRep indicators ---", "c"))
        for line in irrep_log.read_text().splitlines():
            if "=" in line and any(line.lstrip().startswith(k)
                                   for k in ("z2w", "z4", "z2", "Stiefel")):
                print(f"  {line.strip()}")
    # WCC summary
    for dat in sorted((cwd / WCC_DIR).glob("wanniercenter3D_Z2_*.dat") if (cwd / WCC_DIR).is_dir() else []):
        print(f"  {dat.name}: {dat.stat().st_size} bytes")
    # AHC summary
    ahc_log = cwd / AHC_DIR / "postw90_ahc.log"
    if ahc_log.exists():
        print(col("--- postw90 AHC log tail ---", "c"))
        for line in ahc_log.read_text().splitlines()[-10:]:
            print(f"  {line}")

# ---------------------------------------------------------------------------
# Main menu
# ---------------------------------------------------------------------------
MENU = [
    ("Set up TRIM static SOC folder",                step1_setup_trim),
    ("Run TRIM static SOC (vasp_ncl)",               step2_run_trim),
    ("IrRep symmetry indicators (Z2 / z4)",          step3_irrep),
    ("WannierTools Z2_3D + WilsonLoop (WCC)",        step4_wcc),
    ("WannierTools surface spectral function",       step5_surface),
    ("postw90.x AHC / Berry curvature",              step6_ahc),
    ("Print topology summary for this case",         step7_summary),
    # --- new transport block (T1+T2+T3+S1) added 2026-05-23 ---
    ("Boltzmann transport (postw90 boltzwann; T1)",  step8_boltz),
    ("Optical conductivity σ(ω) (postw90 kubo; T2)", step9_optic),
    ("Spin Hall conductivity (postw90 shc; T3)",     step10_shc),
    ("Bulk Fermi surface (wt.x BulkFS_calc; S1)",    step11_fs),
    # --- BoltzTraP2 (no-Wannier, direct from VASP); added 2026-05-24 ---
    ("BoltzTraP2 transport from PBE+SOC (T4)",       step12_btp2),
]

def _cli_value(args, *names, default=None):
    for name in names:
        if name in args:
            i = args.index(name)
            if i + 1 >= len(args):
                raise SystemExit(f"{name} requires a value")
            return args[i + 1]
    return default

def _strip_cli_options(args):
    out = []
    skip_next = False
    value_opts = {
        "--cwd", "--case", "--nocc", "--num-occupied", "--efermi",
        "--nk", "--nslab", "--surface",
    }
    flag_opts = {"--wcc", "wcc", "--launch", "--setup-only", "--force"}
    for i, arg in enumerate(args):
        if skip_next:
            skip_next = False
            continue
        if arg in value_opts:
            skip_next = True
            continue
        if arg in flag_opts:
            continue
        out.append(arg)
    return out

def run_cli(args):
    if not args:
        return False
    wcc_mode = "--wcc" in args or "wcc" in args
    if not wcc_mode:
        return False
    cwd_arg = _cli_value(args, "--cwd", "--case")
    positionals = _strip_cli_options(args)
    if cwd_arg:
        cwd = Path(cwd_arg).resolve()
    elif positionals:
        cwd = Path(positionals[0]).resolve()
    else:
        cwd = Path.cwd()

    env_map = {
        "DFT_WCC_NUM_OCC": _cli_value(args, "--nocc", "--num-occupied"),
        "DFT_WCC_EFERMI": _cli_value(args, "--efermi"),
        "DFT_WCC_NK": _cli_value(args, "--nk"),
        "DFT_WCC_NSLAB": _cli_value(args, "--nslab"),
        "DFT_WCC_SURFACE": _cli_value(args, "--surface"),
    }
    for key, val in env_map.items():
        if val is not None:
            os.environ[key] = val
    if "--launch" in args:
        os.environ["DFT_WCC_LAUNCH"] = "1"
    if "--setup-only" in args:
        os.environ["DFT_WCC_LAUNCH"] = "0"
    if "--force" in args:
        os.environ["DFT_WCC_FORCE"] = "1"

    banner(f"DFT VASP_Topology WCC — {cwd}", "c")
    step4_wcc(discover_case(cwd))
    return True

def main():
    if run_cli(sys.argv[1:]):
        return
    cwd = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
    info = discover_case(cwd)
    while True:
        banner(f"DFT VASP_Topology — {cwd}", "c")
        for i, (label, _) in enumerate(MENU, start=1):
            print(f"  {i}. {label}")
        print("  q. Quit")
        choice = ask("Choose a step (1-7) or 'q'", default="q")
        if choice in ("q", "Q"):
            break
        try:
            idx = int(choice) - 1
            if not 0 <= idx < len(MENU): raise ValueError
        except ValueError:
            print("  invalid choice"); continue
        if ask_yn(f"  Run step {idx+1} ({MENU[idx][0]})?", default="y"):
            try:
                MENU[idx][1](info)
            except Exception as e:
                print(col(f"  Step {idx+1} failed: {e}", "r"))
            # refresh discovered case info after each step
            info = discover_case(cwd)

if __name__ == "__main__":
    main()
