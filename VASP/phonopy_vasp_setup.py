#!/usr/bin/env python3
"""Set up skip-safe VASP harmonic phonopy displacement workflows."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


VASP_STD = "/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_std"
OPENMPI_BIN = "/home/shahi/software/gnu/openmpi-5.0.6/bin"
ELPA_LIB = "/home/shahi/software/gnu/elpa-release_2024_05_001/lib"
OPENMPI_LIB = "/home/shahi/software/gnu/openmpi-5.0.6/lib"

DEFAULT_BAND_PATH_CANDIDATES = (
    "04_band_pbe_soc/KPOINTS_OPT",
    "04_band_pbe/KPOINTS_OPT",
    "04_band_pbe_mbj_soc/KPOINTS_OPT",
    "KPATH.in",
)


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


def completed(outcar: Path) -> bool:
    if not outcar.exists() or outcar.stat().st_size == 0:
        return False
    return "General timing and accounting" in outcar.read_text(errors="ignore")


def parse_kpoints_path(path: Path) -> tuple[str, str]:
    points: list[tuple[str, str, str, str]] = []
    for raw in path.read_text(errors="ignore").splitlines():
        parts = raw.split()
        if len(parts) < 3:
            continue
        try:
            float(parts[0])
            float(parts[1])
            float(parts[2])
        except ValueError:
            continue
        label = parts[3] if len(parts) >= 4 else ""
        label = label.replace("GAMMA", "Gamma").replace("\\Gamma", "Gamma")
        points.append((parts[0], parts[1], parts[2], label))
    if len(points) < 2:
        raise RuntimeError(f"Could not parse line-mode reciprocal path from {path}")

    segments: list[str] = []
    labels: list[str] = []
    for idx in range(0, len(points) - 1, 2):
        a = points[idx]
        b = points[idx + 1]
        segments.append(" ".join(a[:3] + b[:3]))
        labels.extend([a[3] or f"q{idx}", b[3] or f"q{idx + 1}"])
    return ", ".join(segments), " ".join(labels)


def find_band_path_source(pdir: Path, explicit: str | None) -> Path:
    candidates = [Path(explicit).expanduser()] if explicit else []
    candidates.extend(pdir / item for item in DEFAULT_BAND_PATH_CANDIDATES)
    for candidate in candidates:
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    raise FileNotFoundError(
        "Could not find band path source. Tried: " + ", ".join(str(x) for x in candidates)
    )


def copy_first_existing(dest: Path, candidates: list[Path], label: str) -> Path:
    for src in candidates:
        if src.exists() and src.stat().st_size > 0:
            shutil.copy2(src, dest)
            return src
    raise FileNotFoundError(f"Could not find {label}: " + ", ".join(str(x) for x in candidates))


def write_kpoints(path: Path, mesh: tuple[int, int, int]) -> None:
    path.write_text(
        "Automatic mesh for phonopy force calculation\n"
        "0\n"
        "Gamma\n"
        f"{mesh[0]} {mesh[1]} {mesh[2]}\n"
        "0 0 0\n",
        encoding="ascii",
    )


def write_incar(path: Path, encut: int, ncore: int, pstress: float | None) -> None:
    lines = [
        "SYSTEM = BiTeBr phonopy harmonic force",
        "PREC = Accurate",
        f"ENCUT = {encut}",
        "EDIFF = 1E-08",
        "IBRION = -1",
        "NSW = 0",
        "ISIF = 2",
        "ISMEAR = 0",
        "SIGMA = 0.05",
        "LASPH = .TRUE.",
        "ADDGRID = .TRUE.",
        "LREAL = .FALSE.",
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
        "export DFT_CORE_POLICY=\"${VASP_PHONOPY_CORE_POLICY:-ecore8}\"\n"
        "export DFT_NPROCS=\"${VASP_PHONOPY_NPROCS:-8}\"\n"
        "export NPROCS=\"$DFT_NPROCS\"\n"
        "export DFT_OMP_NUM_THREADS=\"${VASP_PHONOPY_OMP_NUM_THREADS:-1}\"\n"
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


def write_run_all(path: Path, dim: tuple[int, int, int]) -> None:
    dim_text = f"{dim[0]} {dim[1]} {dim[2]}"
    path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cd \"$(dirname \"$0\")\"\n"
        "for d in disp-*; do\n"
        "  [[ -d \"$d\" ]] || continue\n"
        "  echo \"===== $d =====\"\n"
        "  (cd \"$d\" && bash run.sh)\n"
        "done\n"
        "if [[ ! -f FORCE_SETS ]]; then\n"
        "  echo \"[post] creating FORCE_SETS from disp-*/vasprun.xml\"\n"
        "  phonopy --vasp -f disp-*/vasprun.xml\n"
        "else\n"
        "  echo \"[skip] FORCE_SETS already exists\"\n"
        "fi\n"
        "cat > mesh.conf <<'EOF'\n"
        f"DIM = {dim_text}\n"
        "MP = 20 20 12\n"
        "DOS = .TRUE.\n"
        "TPROP = .TRUE.\n"
        "EOF\n"
        "echo \"[info] After FORCE_SETS exists, run: phonopy -p mesh.conf\"\n",
        encoding="ascii",
    )
    path.chmod(0o755)


def write_postprocess_confs(
    work: Path,
    pdir: Path,
    dim: tuple[int, int, int],
    mesh: tuple[int, int, int],
    band_points: int,
    band_kpath: str | None,
) -> tuple[Path, Path, Path]:
    dim_text = f"{dim[0]} {dim[1]} {dim[2]}"
    mesh_text = f"{mesh[0]} {mesh[1]} {mesh[2]}"
    band_source = find_band_path_source(pdir, band_kpath)
    band_text, labels = parse_kpoints_path(band_source)

    band_conf = work / "band.conf"
    band_conf.write_text(
        "\n".join(
            [
                f"DIM = {dim_text}",
                f"BAND = {band_text}",
                f"BAND_LABELS = {labels}",
                f"BAND_POINTS = {band_points}",
                "BAND_CONNECTION = .TRUE.",
                "BAND_FORMAT = YAML",
            ]
        )
        + "\n",
        encoding="ascii",
    )

    mesh_conf = work / "mesh.conf"
    mesh_conf.write_text(
        "\n".join(
            [
                f"DIM = {dim_text}",
                f"MP = {mesh_text}",
                "DOS = .TRUE.",
                "TPROP = .TRUE.",
                "MESH_FORMAT = YAML",
            ]
        )
        + "\n",
        encoding="ascii",
    )
    return band_conf, mesh_conf, band_source


def run_phonopy(work: Path, conf: Path, log_name: str, force: bool, expected: list[str]) -> None:
    missing = [name for name in expected if not (work / name).exists()]
    if not force and not missing:
        print(f"[skip] {work.name}/{conf.name}: expected outputs already exist")
        return
    cmd = ["phonopy", "--vasp", "-c", "POSCAR-unitcell", conf.name]
    print("[run] " + " ".join(cmd))
    with (work / log_name).open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, cwd=work, stdout=handle, stderr=subprocess.STDOUT, check=True)


def run_plot_command(work: Path, cmd: list[str], output_name: str, log_name: str, force: bool) -> bool:
    if not force and (work / output_name).exists() and (work / output_name).stat().st_size > 0:
        print(f"[skip] plot exists: {work / output_name}")
        return True
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    print("[plot] " + " ".join(cmd))
    with (work / log_name).open("w", encoding="utf-8") as handle:
        result = subprocess.run(cmd, cwd=work, stdout=handle, stderr=subprocess.STDOUT, env=env, check=False)
    if result.returncode != 0:
        print(f"[warn] plotting failed for {output_name}; see {work / log_name}")
        return False
    return True


def run_dos(work: Path, dim: tuple[int, int, int], mesh: tuple[int, int, int], force: bool) -> None:
    if not force and (work / "total_dos.dat").exists() and (work / "total_dos.dat").stat().st_size > 0:
        print(f"[skip] DOS exists: {work / 'total_dos.dat'}")
        return
    cmd = [
        "phonopy",
        "--vasp",
        "-c",
        "POSCAR-unitcell",
        f"--dim={dim[0]} {dim[1]} {dim[2]}",
        f"--mp={mesh[0]} {mesh[1]} {mesh[2]}",
        "--dos",
        "--mesh-format",
        "yaml",
    ]
    print("[run] " + " ".join(cmd))
    with (work / "phonopy_dos.log").open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, cwd=work, stdout=handle, stderr=subprocess.STDOUT, check=True)


def make_plots(work: Path, force: bool) -> list[str]:
    outputs: list[str] = []
    if (work / "band.yaml").exists() and (work / "total_dos.dat").exists():
        if run_plot_command(
            work,
            [
                "phonopy-bandplot",
                "--legacy",
                "--line",
                "--dos",
                "total_dos.dat",
                "-o",
                "phonon_band_dos.pdf",
                "band.yaml",
            ],
            "phonon_band_dos.pdf",
            "phonopy_bandplot.log",
            force,
        ):
            outputs.append("phonon_band_dos.pdf")
    elif (work / "band.yaml").exists():
        if run_plot_command(
            work,
            ["phonopy-bandplot", "--legacy", "--line", "-o", "phonon_band.pdf", "band.yaml"],
            "phonon_band.pdf",
            "phonopy_bandplot.log",
            force,
        ):
            outputs.append("phonon_band.pdf")
    if (work / "thermal_properties.yaml").exists():
        for flag, output, log_name in (
            ("--cv", "phonon_heat_capacity.pdf", "phonopy_cv_plot.log"),
            ("-s", "phonon_entropy.pdf", "phonopy_entropy_plot.log"),
            ("--fe", "phonon_free_energy.pdf", "phonopy_free_energy_plot.log"),
        ):
            if run_plot_command(
                work,
                ["phonopy-propplot", flag, "-o", output, "thermal_properties.yaml"],
                output,
                log_name,
                force,
            ):
                outputs.append(output)
    return outputs


def read_min_frequency_from_band_yaml(path: Path) -> tuple[float | None, int]:
    try:
        import yaml  # type: ignore
    except Exception:
        return None, 0
    data = yaml.safe_load(path.read_text(errors="ignore"))
    min_freq: float | None = None
    n_imag = 0
    for phonon in data.get("phonon", []) if isinstance(data, dict) else []:
        for band in phonon.get("band", []):
            freq = band.get("frequency")
            if freq is None:
                continue
            freq = float(freq)
            min_freq = freq if min_freq is None else min(min_freq, freq)
            if freq < -0.05:
                n_imag += 1
    return min_freq, n_imag


def postprocess_pressure(root: Path, folder: str, args: argparse.Namespace) -> None:
    pdir = root / folder
    work = pdir / args.output
    if not work.exists():
        raise FileNotFoundError(work)
    if not (work / "FORCE_SETS").exists():
        subprocess.run(["phonopy", "--vasp", "-f", *sorted(str(x) for x in work.glob("disp-*/vasprun.xml"))], cwd=work, check=True)
    if not (work / "FORCE_SETS").exists():
        raise RuntimeError(f"FORCE_SETS missing after collection in {work}")

    band_conf, mesh_conf, band_source = write_postprocess_confs(
        work, pdir, args.dim, args.mesh, args.band_points, args.band_kpath
    )
    run_phonopy(work, band_conf, "phonopy_band.log", args.force, ["band.yaml"])
    run_phonopy(work, mesh_conf, "phonopy_mesh.log", args.force, ["mesh.yaml", "thermal_properties.yaml"])
    run_dos(work, args.dim, args.mesh, args.force)
    plot_outputs = make_plots(work, args.force)

    min_freq, n_imag = read_min_frequency_from_band_yaml(work / "band.yaml")
    stability = "unknown"
    if min_freq is not None:
        stability = "stable_on_sampled_path" if n_imag == 0 else "imaginary_modes_on_sampled_path"
    report = [
        "# Phonopy Postprocess Report",
        "",
        f"Pressure folder: `{pdir}`",
        f"Workflow folder: `{work}`",
        f"Band path source: `{band_source}`",
        f"Supercell DIM: {args.dim[0]} {args.dim[1]} {args.dim[2]}",
        f"DOS/thermal mesh: {args.mesh[0]} {args.mesh[1]} {args.mesh[2]}",
        f"Band points per segment: {args.band_points}",
        f"Minimum sampled band frequency THz: {min_freq if min_freq is not None else 'not parsed'}",
        f"Imaginary sampled frequencies below -0.05 THz: {n_imag}",
        f"Stability flag: {stability}",
        "",
        "Generated files:",
        "- `band.conf`",
        "- `band.yaml`",
        "- `mesh.conf`",
        "- `mesh.yaml`",
        "- `thermal_properties.yaml`",
        "- `total_dos.dat`",
    ]
    if plot_outputs:
        report.extend(["", "Generated plots:"])
        report.extend(f"- `{name}`" for name in plot_outputs)
    (work / "phonopy_postprocess_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"{folder}: postprocessed; min_freq={min_freq}, imaginary_count={n_imag}, stability={stability}")


def setup_pressure(root: Path, folder: str, args: argparse.Namespace) -> None:
    pdir = root / folder
    if not pdir.exists():
        raise FileNotFoundError(pdir)
    work = pdir / args.output
    work.mkdir(parents=True, exist_ok=True)

    source_poscar = copy_first_existing(
        work / "POSCAR-unitcell",
        [pdir / "01_relax" / "CONTCAR", pdir / "01_relax" / "POSCAR", pdir / "POSCAR"],
        "relaxed POSCAR/CONTCAR",
    )
    potcar_src = copy_first_existing(
        work / "POTCAR",
        [pdir / "POTCAR", pdir / "01_relax" / "POTCAR", root / "POTCAR"],
        "POTCAR",
    )

    marker = work / ".phonopy_displacements_generated"
    if not marker.exists() or args.force:
        subprocess.run(
            ["phonopy", "--vasp", "-d", f"--dim={args.dim[0]} {args.dim[1]} {args.dim[2]}", "-c", "POSCAR-unitcell"],
            cwd=work,
            check=True,
        )
        marker.write_text("generated\n", encoding="ascii")

    poscars = sorted(work.glob("POSCAR-[0-9][0-9][0-9]"))
    if not poscars:
        raise RuntimeError(f"No POSCAR-### displacement files found in {work}")

    for poscar in poscars:
        disp = work / f"disp-{poscar.name.split('-')[-1]}"
        disp.mkdir(exist_ok=True)
        shutil.copy2(poscar, disp / "POSCAR")
        shutil.copy2(work / "POTCAR", disp / "POTCAR")
        write_kpoints(disp / "KPOINTS", args.kmesh)
        write_incar(disp / "INCAR", args.encut, args.ncore, args.pstress)
        write_run_sh(disp / "run.sh")

    write_run_all(work / "run_all_displacements.sh", args.dim)
    summary = [
        "# VASP Phonopy Harmonic Setup",
        "",
        f"Pressure folder: `{pdir}`",
        f"Workflow folder: `{work}`",
        f"Source structure: `{source_poscar}`",
        f"POTCAR source: `{potcar_src}`",
        f"Supercell: {args.dim[0]} {args.dim[1]} {args.dim[2]}",
        f"KPOINTS mesh per displaced supercell: {args.kmesh[0]} {args.kmesh[1]} {args.kmesh[2]}",
        f"Displacement folders: {len(poscars)}",
        "",
        "Run with:",
        "",
        "```bash",
        "bash run_all_displacements.sh",
        "```",
    ]
    (work / "phonopy_setup_report.md").write_text("\n".join(summary) + "\n", encoding="ascii")
    print(f"{folder}: prepared {len(poscars)} displacements in {work}")

    if args.launch:
        subprocess.run(["bash", "run_all_displacements.sh"], cwd=work, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Pressure workflow root")
    parser.add_argument("--pressures", required=True, help="Comma-separated pressure folders, e.g. P0,P3p2,P6")
    parser.add_argument("--output", default="06_phonopy_pbe_harmonic", help="Output folder inside each pressure folder")
    parser.add_argument("--dim", nargs=3, default=["3", "3", "2"], help="Phonopy supercell dimensions")
    parser.add_argument("--kmesh", nargs=3, default=["3", "3", "3"], help="KPOINTS mesh for displaced supercells")
    parser.add_argument("--encut", type=int, default=520)
    parser.add_argument("--ncore", type=int, default=4)
    parser.add_argument("--pstress", type=float, default=None, help="Optional PSTRESS in kB for force calculations")
    parser.add_argument("--force", action="store_true", help="Regenerate phonopy displacement POSCAR files")
    parser.add_argument("--launch", action="store_true", help="Run displacement force calculations after setup")
    parser.add_argument("--postprocess", action="store_true", help="Collect FORCE_SETS if needed and run phonopy band/DOS/thermal post-processing")
    parser.add_argument("--mesh", nargs=3, default=["20", "20", "12"], help="Phonopy mesh for DOS and thermal properties")
    parser.add_argument("--band-points", type=int, default=101, help="Band points per path segment")
    parser.add_argument("--band-kpath", default=None, help="Optional KPOINTS_OPT/KPATH.in source for phonon band path")
    args = parser.parse_args()
    args.dim = parse_triplet(args.dim, "--dim")
    args.kmesh = parse_triplet(args.kmesh, "--kmesh")
    args.mesh = parse_triplet(args.mesh, "--mesh")

    root = Path(args.root).expanduser().resolve()
    for folder in [x.strip() for x in args.pressures.split(",") if x.strip()]:
        if args.postprocess:
            postprocess_pressure(root, folder, args)
        else:
            setup_pressure(root, folder, args)


if __name__ == "__main__":
    main()
