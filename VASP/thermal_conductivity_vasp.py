#!/usr/bin/env python3
"""General VASP lattice-thermal-conductivity workflow helper.

The default backend is phono3py. The helper is deliberately staged:
setup -> launch -> collect -> kappa. The setup stage starts from creating the
thermal-conductivity workflow folder and then writes all required FC2/FC3 VASP
displacement inputs. This avoids accidentally starting a very large third-order
force-constant campaign.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
from pathlib import Path


PHONO3PY = "/home/shahi/anaconda3/envs/phono3py/bin/phono3py"
VASP_STD = "/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_std"
OPENMPI_BIN = "/home/shahi/software/gnu/openmpi-5.0.6/bin"
ELPA_LIB = "/home/shahi/software/gnu/elpa-release_2024_05_001/lib"
OPENMPI_LIB = "/home/shahi/software/gnu/openmpi-5.0.6/lib"
SHENGBTE = "/home/shahi/software/gnu/ShengBTE-v1.5.1-9e10333/ShengBTE/ShengBTE"
THIRDORDER = "/home/shahi/software/gnu/thirdorder-v1.1.3-5b1d904/thirdorder/thirdorder_vasp.py"


def pressure_label(folder: str) -> str:
    if folder == "P0":
        return "ambient pressure"
    match = re.fullmatch(r"P(\d+)(?:p(\d+))?", folder)
    if not match:
        return folder
    value = match.group(1)
    if match.group(2):
        value += "." + match.group(2)
    return f"{value} GPa"


def pressure_value_gpa(folder: str) -> float:
    if folder == "P0":
        return 0.0
    match = re.fullmatch(r"P(\d+)(?:p(\d+))?", folder)
    if not match:
        raise ValueError(f"Cannot parse pressure folder as GPa value: {folder}")
    value = match.group(1)
    if match.group(2):
        value += "." + match.group(2)
    return float(value)


def parse_triplet(values: list[str], name: str) -> tuple[int, int, int]:
    if len(values) != 3:
        raise SystemExit(f"{name} requires three integers")
    try:
        out = tuple(int(x) for x in values)
    except ValueError as exc:
        raise SystemExit(f"{name} requires three integers") from exc
    if any(x <= 0 for x in out):
        raise SystemExit(f"{name} values must be positive")
    return out  # type: ignore[return-value]


def is_complete(directory: Path) -> bool:
    outcar = directory / "OUTCAR"
    if not outcar.exists() or outcar.stat().st_size == 0:
        return False
    return "General timing and accounting" in outcar.read_text(errors="ignore")


def copy_first_existing(dest: Path, candidates: list[Path], label: str) -> Path:
    for src in candidates:
        if src.exists() and src.stat().st_size > 0:
            shutil.copy2(src, dest)
            return src
    raise FileNotFoundError(f"Could not find {label}: " + ", ".join(str(path) for path in candidates))


def write_kpoints(path: Path, mesh: tuple[int, int, int]) -> None:
    path.write_text(
        "Automatic mesh for thermal-conductivity force calculation\n"
        "0\n"
        "Gamma\n"
        f"{mesh[0]} {mesh[1]} {mesh[2]}\n"
        "0 0 0\n",
        encoding="ascii",
    )


def write_incar(path: Path, encut: int, ncore: int, lreal: str, pstress: float | None) -> None:
    lines = [
        "SYSTEM = VASP phono3py thermal-conductivity force",
        "PREC = Accurate",
        f"ENCUT = {encut}",
        "EDIFF = 1E-08",
        "IBRION = -1",
        "NSW = 0",
        "ISIF = 2",
        "ISMEAR = 0",
        "SIGMA = 0.05",
        "ISYM = 0",
        "LASPH = .TRUE.",
        "ADDGRID = .TRUE.",
        f"LREAL = {lreal}",
        "LWAVE = .FALSE.",
        "LCHARG = .FALSE.",
        "ALGO = Normal",
        f"NCORE = {ncore}",
        "KPAR = 1",
    ]
    if pstress is not None:
        lines.append(f"PSTRESS = {pstress:.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_run_sh(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "export DFT_CORE_POLICY=\"${VASP_THERMAL_CORE_POLICY:-ecore8}\"\n"
        "export DFT_NPROCS=\"${VASP_THERMAL_NPROCS:-8}\"\n"
        "export NPROCS=\"$DFT_NPROCS\"\n"
        "export DFT_OMP_NUM_THREADS=\"${VASP_THERMAL_OMP_NUM_THREADS:-1}\"\n"
        "export OMP_NUM_THREADS=\"$DFT_OMP_NUM_THREADS\"\n"
        "unset DFT_RANKFILE VASP_RANKFILE DFT_MPIRUN_EXTRA_ARGS DFT_VASP_LAUNCH\n"
        "source /home/shahi/bin/dft_tools/core_affinity.sh\n"
        "dft_configure_core_affinity\n"
        f"export PATH=\"{OPENMPI_BIN}:$PATH\"\n"
        f"export LD_LIBRARY_PATH=\"{ELPA_LIB}:{OPENMPI_LIB}:${{LD_LIBRARY_PATH:-}}\"\n"
        f"VASP_CMD=\"${{VASP_CMD:-{VASP_STD}}}\"\n"
        "if [[ -f OUTCAR ]] && grep -q 'General timing and accounting' OUTCAR; then\n"
        "  echo \"[skip] completed VASP force calculation in $PWD\"\n"
        "  exit 0\n"
        "fi\n"
        "echo \"[run] $VASP_CMD with $NPROCS MPI x $OMP_NUM_THREADS OMP on ${DFT_CPUSET:-unbound}\"\n"
        "taskset -c \"${DFT_CPUSET}\" $DFT_VASP_LAUNCH \"$VASP_CMD\" > vasp.out 2> vasp.err\n",
        encoding="ascii",
    )
    path.chmod(0o755)


def write_run_all(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cd \"$(dirname \"$0\")\"\n"
        "for group in fc2-disp-* fc3-disp-*; do\n"
        "  [[ -d \"$group\" ]] || continue\n"
        "  echo \"===== $group =====\"\n"
        "  (cd \"$group\" && bash run.sh)\n"
        "done\n",
        encoding="ascii",
    )
    path.chmod(0o755)


def write_collect_script(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cd \"$(dirname \"$0\")\"\n"
        "if compgen -G 'fc2-disp-*/vasprun.xml' >/dev/null; then\n"
        f"  {PHONO3PY} --cf2 fc2-disp-*/vasprun.xml\n"
        "fi\n"
        "if compgen -G 'fc3-disp-*/vasprun.xml' >/dev/null; then\n"
        f"  {PHONO3PY} --cf3 fc3-disp-*/vasprun.xml\n"
        "fi\n",
        encoding="ascii",
    )
    path.chmod(0o755)


def write_kappa_script(path: Path, args: argparse.Namespace) -> None:
    transport_mode = "--lbte" if args.lbte else "--br"
    cutoff = f" --cutoff-fc3 {args.cutoff_fc3}" if args.cutoff_fc3 is not None else ""
    if args.cutoff_pair is not None:
        path.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "cd \"$(dirname \"$0\")\"\n"
            "if [[ ! -s fc2.hdf5 || ! -s fc3.hdf5 ]]; then\n"
            f"  {PHONO3PY} --fc-symmetry --sym-fc2 --sym-fc3r\n"
            "fi\n"
            f"{PHONO3PY} --mesh {args.mesh[0]} {args.mesh[1]} {args.mesh[2]} \\\n"
            f"  --fc3 --fc2 {transport_mode} --fc-symmetry --sym-fc2 --sym-fc3r \\\n"
            f"  --tmin {args.tmin} --tmax {args.tmax} --tstep {args.tstep}{cutoff}\n",
            encoding="ascii",
        )
        path.chmod(0o755)
        return
    path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cd \"$(dirname \"$0\")\"\n"
        f"{PHONO3PY} --vasp -c POSCAR-unitcell \\\n"
        f"  --dim {args.dim[0]} {args.dim[1]} {args.dim[2]} \\\n"
        f"  --dim-fc2 {args.dim_fc2[0]} {args.dim_fc2[1]} {args.dim_fc2[2]} \\\n"
        f"  --mesh {args.mesh[0]} {args.mesh[1]} {args.mesh[2]} \\\n"
        f"  {transport_mode} --fc-symmetry --sym-fc2 --sym-fc3r \\\n"
        f"  --tmin {args.tmin} --tmax {args.tmax} --tstep {args.tstep}{cutoff}\n",
        encoding="ascii",
    )
    path.chmod(0o755)


def numeric_poscars(work: Path, prefix: str) -> list[Path]:
    pattern = re.compile(rf"^{re.escape(prefix)}-\d+$")
    return sorted(path for path in work.iterdir() if path.is_file() and pattern.match(path.name))


def create_disp_folders(work: Path, args: argparse.Namespace) -> tuple[int, int]:
    potcar = work / "POTCAR"
    fc2_poscars = numeric_poscars(work, "POSCAR_FC2")
    fc3_poscars = numeric_poscars(work, "POSCAR")
    if args.max_fc2_displacements > 0:
        fc2_poscars = fc2_poscars[: args.max_fc2_displacements]
    if args.max_fc3_displacements > 0:
        fc3_poscars = fc3_poscars[: args.max_fc3_displacements]

    for src in fc2_poscars:
        suffix = src.name.split("-")[-1]
        dest = work / f"fc2-disp-{suffix}"
        dest.mkdir(exist_ok=True)
        shutil.copy2(src, dest / "POSCAR")
        shutil.copy2(potcar, dest / "POTCAR")
        write_kpoints(dest / "KPOINTS", args.kmesh)
        write_incar(dest / "INCAR", args.encut, args.ncore, args.lreal, args.pstress)
        write_run_sh(dest / "run.sh")

    for src in fc3_poscars:
        suffix = src.name.split("-")[-1]
        dest = work / f"fc3-disp-{suffix}"
        dest.mkdir(exist_ok=True)
        shutil.copy2(src, dest / "POSCAR")
        shutil.copy2(potcar, dest / "POTCAR")
        write_kpoints(dest / "KPOINTS", args.kmesh)
        write_incar(dest / "INCAR", args.encut, args.ncore, args.lreal, args.pstress)
        write_run_sh(dest / "run.sh")

    return len(fc2_poscars), len(fc3_poscars)


def setup(work: Path, pressure_dir: Path, args: argparse.Namespace) -> None:
    created = not work.exists()
    work.mkdir(parents=True, exist_ok=True)
    source_poscar = copy_first_existing(
        work / "POSCAR-unitcell",
        [pressure_dir / "01_relax" / "CONTCAR", pressure_dir / "01_relax" / "POSCAR", pressure_dir / "POSCAR"],
        "relaxed POSCAR/CONTCAR",
    )
    potcar_src = copy_first_existing(
        work / "POTCAR",
        [pressure_dir / "POTCAR", pressure_dir / "01_relax" / "POTCAR", pressure_dir.parent / "POTCAR"],
        "POTCAR",
    )

    marker = work / ".phono3py_displacements_generated"
    if not marker.exists() or args.force:
        cmd = [
            PHONO3PY,
            "--vasp",
            "-d",
            "--dim",
            str(args.dim[0]),
            str(args.dim[1]),
            str(args.dim[2]),
            "--dim-fc2",
            str(args.dim_fc2[0]),
            str(args.dim_fc2[1]),
            str(args.dim_fc2[2]),
            "-c",
            "POSCAR-unitcell",
        ]
        if args.amplitude is not None:
            cmd += ["--amplitude", str(args.amplitude)]
        if args.cutoff_pair is not None:
            cmd += ["--cutoff-pair", str(args.cutoff_pair)]
        subprocess.run(cmd, cwd=work, check=True)
        marker.write_text("generated\n", encoding="ascii")

    nfc2, nfc3 = create_disp_folders(work, args)
    write_run_all(work / "run_all_displacements.sh")
    write_collect_script(work / "collect_forces.sh")
    write_kappa_script(work / "run_kappa_phono3py.sh", args)
    write_shengbte_note(work / "SHENGBTE_NOTE.md", args)
    write_report(work, pressure_dir, source_poscar, potcar_src, nfc2, nfc3, args)
    status = "created" if created else "updated"
    print(f"{pressure_dir.name}: {status} thermal-conductivity folder {work}")
    print(f"{pressure_dir.name}: setup {nfc2} fc2 and {nfc3} fc3 displacement folders in {work}")


def write_shengbte_note(path: Path, args: argparse.Namespace) -> None:
    path.write_text(
        "# ShengBTE Notes\n\n"
        "This workflow uses phono3py by default. ShengBTE is installed here:\n\n"
        f"`{SHENGBTE}`\n\n"
        "Thirdorder.py is installed here:\n\n"
        f"`{THIRDORDER}`\n\n"
        "Use ShengBTE only after harmonic stability is confirmed. A typical sequence is:\n\n"
        "```bash\n"
        f"python3 {THIRDORDER} sow {args.dim[0]} {args.dim[1]} {args.dim[2]} -3\n"
        "# run each generated VASP displacement folder\n"
        f"python3 {THIRDORDER} reap {args.dim[0]} {args.dim[1]} {args.dim[2]} -3\n"
        f"{SHENGBTE}\n"
        "```\n\n"
        "Prepare the `CONTROL` file carefully for the material, q-grid, temperature grid,\n"
        "and isotope/boundary-scattering assumptions before using ShengBTE results in a manuscript.\n",
        encoding="ascii",
    )


def write_report(
    work: Path,
    pressure_dir: Path,
    source_poscar: Path,
    potcar_src: Path,
    nfc2: int,
    nfc3: int,
    args: argparse.Namespace,
) -> None:
    cap_note = ""
    if args.max_fc2_displacements > 0 or args.max_fc3_displacements > 0:
        cap_note = "\nThis is a capped pilot setup. Remove the caps for production kappa_L.\n"
    text = f"""# VASP Thermal Conductivity Setup

Pressure folder: `{pressure_dir}`
Workflow folder: `{work}`
Source structure: `{source_poscar}`
POTCAR source: `{potcar_src}`

Backend: phono3py
FC3 supercell: {args.dim[0]} {args.dim[1]} {args.dim[2]}
FC2 supercell: {args.dim_fc2[0]} {args.dim_fc2[1]} {args.dim_fc2[2]}
Displacement folders: {nfc2} fc2, {nfc3} fc3
VASP k-mesh per displacement: {args.kmesh[0]} {args.kmesh[1]} {args.kmesh[2]}
Kappa q-mesh: {args.mesh[0]} {args.mesh[1]} {args.mesh[2]}
Temperature grid: {args.tmin}:{args.tmax}:{args.tstep} K
{cap_note}
Stage commands:

```bash
DFT Thermal_conductivity_phono3py --root {pressure_dir.parent} --pressures {pressure_dir.name} --stage setup
DFT Thermal_conductivity_phono3py --root {pressure_dir.parent} --pressures {pressure_dir.name} --stage launch
DFT Thermal_conductivity_phono3py --root {pressure_dir.parent} --pressures {pressure_dir.name} --stage collect
DFT Thermal_conductivity_phono3py --root {pressure_dir.parent} --pressures {pressure_dir.name} --stage kappa
DFT Thermal_conductivity_phono3py --root {pressure_dir.parent} --pressures {pressure_dir.name} --stage plot
DFT Thermal_conductivity_phono3py --root {pressure_dir.parent} --pressures {pressure_dir.name} --stage status

bash run_all_displacements.sh
bash collect_forces.sh
bash run_kappa_phono3py.sh
```

General setup sequence:

1. Create/update the thermal-conductivity folder.
2. Copy the relaxed structure as `POSCAR-unitcell`.
3. Copy `POTCAR`.
4. Generate phono3py displacement files with FC3 and FC2 supercells.
5. Create `fc3-disp-*` and `fc2-disp-*` VASP static-force folders.
6. Write `run_all_displacements.sh`, `collect_forces.sh`, `run_kappa_phono3py.sh`, and `SHENGBTE_NOTE.md`.
7. After kappa finishes, use `--stage plot` to write kappa_L(T) PDF/PNG/CSV files.

Decision rule: do not trust kappa_L until harmonic phonons are stable and all
fc2/fc3 displacement VASP calculations finish normally.
"""
    (work / "thermal_conductivity_setup_report.md").write_text(text, encoding="ascii")


def launch(work: Path) -> None:
    subprocess.run(["bash", "run_all_displacements.sh"], cwd=work, check=True)


def collect(work: Path) -> None:
    missing = []
    for directory in sorted(list(work.glob("fc2-disp-*")) + list(work.glob("fc3-disp-*"))):
        if directory.is_dir() and not is_complete(directory):
            missing.append(directory.name)
    if missing:
        raise SystemExit("Incomplete displacement folders: " + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
    subprocess.run(["bash", "collect_forces.sh"], cwd=work, check=True)


def kappa(work: Path, args: argparse.Namespace) -> None:
    required = [work / "FORCES_FC2", work / "FORCES_FC3"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit("Missing force files: " + ", ".join(missing))
    if args.refresh_kappa_script:
        write_kappa_script(work / "run_kappa_phono3py.sh", args)
    subprocess.run(["bash", "run_kappa_phono3py.sh"], cwd=work, check=True)


def read_kappa_hdf5(path: Path) -> list[dict[str, float]]:
    import h5py

    rows: list[dict[str, float]] = []
    with h5py.File(path, "r") as handle:
        temperatures = handle["temperature"][:]
        kappa_values = handle["kappa"][:]
    for temp, values in zip(temperatures, kappa_values):
        kxx, kyy, kzz, kyz, kxz, kxy = [float(value) for value in values[:6]]
        rows.append(
            {
                "T_K": float(temp),
                "kappa_xx_W_mK": kxx,
                "kappa_yy_W_mK": kyy,
                "kappa_zz_W_mK": kzz,
                "kappa_yz_W_mK": kyz,
                "kappa_xz_W_mK": kxz,
                "kappa_xy_W_mK": kxy,
                "kappa_inplane_avg_W_mK": 0.5 * (kxx + kyy),
                "kappa_iso_avg_W_mK": (kxx + kyy + kzz) / 3.0,
            }
        )
    return rows


def read_kappa_csv(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append({key: float(value) for key, value in row.items() if value not in {"", None}})
    return rows


def load_kappa_rows(work: Path, args: argparse.Namespace) -> tuple[list[dict[str, float]], Path]:
    if args.kappa_file:
        selected = Path(args.kappa_file).expanduser()
        if not selected.is_absolute():
            selected = work / selected
        if not selected.exists():
            raise SystemExit(f"Requested kappa file not found: {selected}")
        if selected.suffix == ".hdf5":
            return read_kappa_hdf5(selected), selected
        if selected.suffix == ".csv":
            return read_kappa_csv(selected), selected
        raise SystemExit(f"Unsupported kappa file extension: {selected}")

    hdf5_files = sorted(work.glob("kappa-m*.hdf5"), key=lambda path: path.stat().st_mtime)
    if hdf5_files:
        latest = hdf5_files[-1]
        return read_kappa_hdf5(latest), latest
    csv_files = sorted(work.glob("kappa_summary*.csv"), key=lambda path: path.stat().st_mtime)
    if csv_files:
        latest = csv_files[-1]
        return read_kappa_csv(latest), latest
    raise SystemExit(f"No kappa-m*.hdf5 or kappa_summary*.csv found in {work}")


def write_kappa_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        raise SystemExit("No kappa rows available for CSV output")
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def sanitize_suffix(value: str) -> str:
    if not value:
        return ""
    suffix = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    suffix = suffix.strip("_")
    if not suffix:
        return ""
    return suffix if suffix.startswith("_") else "_" + suffix


def apply_plot_style() -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-dft")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.5,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_kappa(work: Path, pressure_dir: Path, args: argparse.Namespace) -> None:
    rows, source = load_kappa_rows(work, args)
    rows = sorted(rows, key=lambda row: row["T_K"])
    plot_dir = work / "plots"
    plot_dir.mkdir(exist_ok=True)

    stem = f"{pressure_dir.name.lower()}_kappa_L_vs_T{sanitize_suffix(args.plot_suffix)}"
    csv_path = plot_dir / f"{stem}.csv"
    pdf_path = plot_dir / f"{stem}.pdf"
    png_path = plot_dir / f"{stem}.png"
    write_kappa_csv(csv_path, rows)

    apply_plot_style()
    import matplotlib.pyplot as plt

    temps = [row["T_K"] for row in rows]
    k_inplane = [row["kappa_inplane_avg_W_mK"] for row in rows]
    k_zz = [row["kappa_zz_W_mK"] for row in rows]
    k_iso = [row["kappa_iso_avg_W_mK"] for row in rows]

    fig, ax = plt.subplots(figsize=(3.35, 2.45), dpi=300)
    ax.plot(temps, k_inplane, marker="o", color="#0072B2", label=r"$\kappa_{L,\parallel}$")
    ax.plot(temps, k_zz, marker="s", color="#D55E00", label=r"$\kappa_{L,zz}$")
    ax.plot(temps, k_iso, marker="^", color="#009E73", label=r"$\kappa_{L,\mathrm{avg}}$")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"Lattice thermal conductivity (W m$^{-1}$ K$^{-1}$)")
    ax.set_title(f"BiTeBr, {pressure_label(pressure_dir.name)}")
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.5, alpha=0.8)
    ax.tick_params(direction="in", top=True, right=True, width=0.8, length=3)
    ax.legend(frameon=False, loc="upper right")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)

    print(f"Source: {source}")
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {pdf_path}")
    print(f"Wrote: {png_path}")


def parse_temperature_list(value: str) -> list[float]:
    out: list[float] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        out.append(float(item))
    if not out:
        raise SystemExit("--trend-temperatures must contain at least one temperature")
    return out


def interpolate_metric(rows: list[dict[str, float]], target_t: float, key: str) -> float | None:
    rows = sorted(rows, key=lambda row: row["T_K"])
    if not rows:
        return None
    for row in rows:
        if abs(row["T_K"] - target_t) < 1e-6:
            return row[key]
    if target_t < rows[0]["T_K"] or target_t > rows[-1]["T_K"]:
        return None
    for left, right in zip(rows, rows[1:]):
        if left["T_K"] <= target_t <= right["T_K"]:
            span = right["T_K"] - left["T_K"]
            if abs(span) < 1e-12:
                return left[key]
            weight = (target_t - left["T_K"]) / span
            return left[key] + weight * (right[key] - left[key])
    return None


def write_trend_csv(path: Path, pressure_rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "pressure_folder",
        "pressure_GPa",
        "source_file",
        "T_K",
        "kappa_xx_W_mK",
        "kappa_yy_W_mK",
        "kappa_zz_W_mK",
        "kappa_inplane_avg_W_mK",
        "kappa_iso_avg_W_mK",
    ]
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for dataset in pressure_rows:
            folder = str(dataset["folder"])
            pressure = float(dataset["pressure"])
            source = str(dataset["source"])
            for row in dataset["rows"]:  # type: ignore[union-attr]
                writer.writerow(
                    {
                        "pressure_folder": folder,
                        "pressure_GPa": pressure,
                        "source_file": source,
                        "T_K": row["T_K"],
                        "kappa_xx_W_mK": row["kappa_xx_W_mK"],
                        "kappa_yy_W_mK": row["kappa_yy_W_mK"],
                        "kappa_zz_W_mK": row["kappa_zz_W_mK"],
                        "kappa_inplane_avg_W_mK": row["kappa_inplane_avg_W_mK"],
                        "kappa_iso_avg_W_mK": row["kappa_iso_avg_W_mK"],
                    }
                )


def plot_pressure_trend(root: Path, pressure_folders: list[str], args: argparse.Namespace) -> None:
    datasets: list[dict[str, object]] = []
    for folder in pressure_folders:
        pressure_dir = root / folder
        work = pressure_dir / args.output
        if not pressure_dir.exists():
            print(f"[warn] skipping missing pressure folder: {pressure_dir}")
            continue
        try:
            pressure = pressure_value_gpa(folder)
            rows, source = load_kappa_rows(work, args)
        except (SystemExit, FileNotFoundError, ValueError) as exc:
            print(f"[warn] skipping {folder}: {exc}")
            continue
        rows = sorted(rows, key=lambda row: row["T_K"])
        if rows:
            datasets.append({"folder": folder, "pressure": pressure, "rows": rows, "source": source})

    if not datasets:
        raise SystemExit("No completed kappa data were found for pressure-trend plotting")

    datasets.sort(key=lambda item: float(item["pressure"]))
    trend_dir = root / "thermal_conductivity_pressure_trends" / args.output
    trend_dir.mkdir(parents=True, exist_ok=True)
    csv_path = trend_dir / f"kappa_L_pressure_trend{sanitize_suffix(args.plot_suffix)}.csv"
    overlay_pdf = trend_dir / f"kappa_L_vs_T_pressure_overlay{sanitize_suffix(args.plot_suffix)}.pdf"
    overlay_png = trend_dir / f"kappa_L_vs_T_pressure_overlay{sanitize_suffix(args.plot_suffix)}.png"
    pressure_pdf = trend_dir / f"kappa_L_vs_pressure_selected_T{sanitize_suffix(args.plot_suffix)}.pdf"
    pressure_png = trend_dir / f"kappa_L_vs_pressure_selected_T{sanitize_suffix(args.plot_suffix)}.png"
    write_trend_csv(csv_path, datasets)

    apply_plot_style()
    import matplotlib.pyplot as plt

    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
    components = [
        (r"$\kappa_{L,\parallel}$", "kappa_inplane_avg_W_mK"),
        (r"$\kappa_{L,zz}$", "kappa_zz_W_mK"),
        (r"$\kappa_{L,\mathrm{avg}}$", "kappa_iso_avg_W_mK"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.15), dpi=300, sharex=True)
    for ax, (ylabel, key) in zip(axes, components):
        for idx, dataset in enumerate(datasets):
            rows = dataset["rows"]  # type: ignore[assignment]
            label = pressure_label(str(dataset["folder"]))
            temps = [row["T_K"] for row in rows]
            values = [row[key] for row in rows]
            ax.plot(temps, values, marker="o", markersize=3.2, color=colors[idx % len(colors)], label=label)
        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel(ylabel + r" (W m$^{-1}$ K$^{-1}$)")
        ax.grid(True, which="major", color="#D9D9D9", linewidth=0.5, alpha=0.8)
        ax.tick_params(direction="in", top=True, right=True, width=0.8, length=3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
    axes[-1].legend(frameon=False, loc="best")
    fig.savefig(overlay_pdf)
    fig.savefig(overlay_png, dpi=600)
    plt.close(fig)

    selected_temps = parse_temperature_list(args.trend_temperatures)
    pressures = [float(dataset["pressure"]) for dataset in datasets]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.15), dpi=300, sharex=True)
    for ax, (ylabel, key) in zip(axes, components):
        for idx, temp in enumerate(selected_temps):
            values = [interpolate_metric(dataset["rows"], temp, key) for dataset in datasets]  # type: ignore[arg-type]
            clean = [(pressure, value) for pressure, value in zip(pressures, values) if value is not None]
            if not clean:
                continue
            xvals = [item[0] for item in clean]
            yvals = [item[1] for item in clean]
            label = f"{temp:g} K"
            ax.plot(xvals, yvals, marker="o", markersize=3.2, color=colors[idx % len(colors)], label=label)
        ax.set_xlabel("Pressure (GPa)")
        ax.set_ylabel(ylabel + r" (W m$^{-1}$ K$^{-1}$)")
        ax.grid(True, which="major", color="#D9D9D9", linewidth=0.5, alpha=0.8)
        ax.tick_params(direction="in", top=True, right=True, width=0.8, length=3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
    axes[-1].legend(frameon=False, loc="best")
    fig.savefig(pressure_pdf)
    fig.savefig(pressure_png, dpi=600)
    plt.close(fig)

    print(f"Wrote: {csv_path}")
    print(f"Wrote: {overlay_pdf}")
    print(f"Wrote: {overlay_png}")
    print(f"Wrote: {pressure_pdf}")
    print(f"Wrote: {pressure_png}")


def status(work: Path) -> None:
    fc2 = sorted(path for path in work.glob("fc2-disp-*") if path.is_dir())
    fc3 = sorted(path for path in work.glob("fc3-disp-*") if path.is_dir())
    fc2_done = sum(1 for path in fc2 if is_complete(path))
    fc3_done = sum(1 for path in fc3 if is_complete(path))
    print(f"Workflow: {work}")
    print(f"FC2 completed: {fc2_done}/{len(fc2)}")
    print(f"FC3 completed: {fc3_done}/{len(fc3)}")
    for name in ["FORCES_FC2", "FORCES_FC3", "fc2.hdf5", "fc3.hdf5", "kappa-m*.hdf5"]:
        matches = sorted(work.glob(name))
        if matches:
            print(f"{name}: " + ", ".join(path.name for path in matches))


def process_pressure(root: Path, folder: str, args: argparse.Namespace) -> None:
    pressure_dir = root / folder
    if not pressure_dir.exists():
        raise FileNotFoundError(pressure_dir)
    work = pressure_dir / args.output
    if args.stage in {"setup", "all"}:
        setup(work, pressure_dir, args)
    if args.stage in {"launch", "all"}:
        if not work.exists():
            setup(work, pressure_dir, args)
        launch(work)
    if args.stage in {"collect", "all"}:
        collect(work)
    if args.stage in {"kappa", "all"}:
        kappa(work, args)
    if args.stage == "plot":
        plot_kappa(work, pressure_dir, args)
    if args.stage == "status":
        status(work)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Pressure workflow root")
    parser.add_argument("--pressures", required=True, help="Comma-separated pressure folders")
    parser.add_argument("--stage", choices=["setup", "launch", "collect", "kappa", "plot", "trend", "status", "all"], default="setup")
    parser.add_argument("--output", default="07_thermal_conductivity_phono3py")
    parser.add_argument("--dim", nargs=3, default=["3", "3", "2"], help="FC3 supercell dimensions")
    parser.add_argument("--dim-fc2", nargs=3, default=None, help="FC2 supercell dimensions")
    parser.add_argument("--kmesh", nargs=3, default=["3", "3", "3"], help="VASP k-mesh for force supercells")
    parser.add_argument("--mesh", nargs=3, default=["16", "16", "10"], help="Phono3py q-mesh for kappa")
    parser.add_argument("--encut", type=int, default=520)
    parser.add_argument("--ncore", type=int, default=4)
    parser.add_argument("--lreal", default=".FALSE.", choices=[".FALSE.", "False", "false", "Auto", "auto"])
    parser.add_argument("--pstress", type=float, default=None)
    parser.add_argument("--amplitude", type=float, default=None)
    parser.add_argument("--cutoff-pair", type=float, default=None, help="Pair cutoff for generating FC3 displacements")
    parser.add_argument("--cutoff-fc3", type=float, default=None, help="Cutoff applied in phono3py kappa run")
    parser.add_argument("--tmin", type=float, default=300)
    parser.add_argument("--tmax", type=float, default=800)
    parser.add_argument("--tstep", type=float, default=100)
    parser.add_argument("--lbte", action="store_true", help="Use LBTE instead of RTA")
    parser.add_argument("--max-fc2-displacements", type=int, default=0, help="Pilot cap; 0 means all")
    parser.add_argument("--max-fc3-displacements", type=int, default=0, help="Pilot cap; 0 means all")
    parser.add_argument("--force", action="store_true", help="Regenerate phono3py displacement files")
    parser.add_argument("--refresh-kappa-script", action="store_true", help="Rewrite run_kappa_phono3py.sh from current mesh/temperature/cutoff options before --stage kappa")
    parser.add_argument("--kappa-file", default=None, help="Specific kappa HDF5/CSV to plot; relative paths are resolved inside the pressure output folder")
    parser.add_argument("--plot-suffix", default="", help="Suffix for plot filenames, e.g. lowT_10_300")
    parser.add_argument("--trend-temperatures", default="300", help="Comma-separated temperatures for kappa_L vs pressure plots")
    args = parser.parse_args()
    args.dim = parse_triplet(args.dim, "--dim")
    args.dim_fc2 = args.dim if args.dim_fc2 is None else parse_triplet(args.dim_fc2, "--dim-fc2")
    args.kmesh = parse_triplet(args.kmesh, "--kmesh")
    args.mesh = parse_triplet(args.mesh, "--mesh")
    if args.lreal.lower() == "auto":
        args.lreal = "Auto"
    elif args.lreal.lower() == "false":
        args.lreal = ".FALSE."

    root = Path(args.root).expanduser().resolve()
    pressure_folders = [item.strip() for item in args.pressures.split(",") if item.strip()]
    if args.stage == "trend":
        plot_pressure_trend(root, pressure_folders, args)
        return
    for folder in pressure_folders:
        process_pressure(root, folder, args)


if __name__ == "__main__":
    main()
