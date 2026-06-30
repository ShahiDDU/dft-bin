#!/usr/bin/env python3
"""Save BoltzTraP2 native-style Onsager plots from an integrated .btj file.

BoltzTraP2's built-in command

    btp2 -vv plot -c '["xx"]' -T -s 2 case.btj S

opens matplotlib windows. This wrapper uses the same .btj data layout and
quantity/component semantics, but writes figures, CSV files, and a Markdown
report that records the equivalent command.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


def target_btp2_env() -> str:
    return os.environ.get("DFT_BTP2_ENV") or os.environ.get("BTP2_CONDA_ENV") or "btp2-src"


def ensure_btp2_conda_env() -> None:
    """Relaunch through conda when the script is run outside the target btp2 env."""
    target_env = target_btp2_env()
    if os.environ.get("CONDA_DEFAULT_ENV") == target_env:
        return
    if os.environ.get("BTP2_NATIVE_PLOT_NO_CONDA_REEXEC") == "1":
        return
    conda = shutil.which("conda")
    if not conda:
        return
    os.environ["BTP2_NATIVE_PLOT_NO_CONDA_REEXEC"] = "1"
    os.execvp(conda, [conda, "run", "-n", target_env, "python", __file__, *sys.argv[1:]])


ensure_btp2_conda_env()

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


QUANTITIES = ("cv", "n", "DOS", "sigma", "rho", "S", "kappae", "L", "PF", "RH", "Hallrho")
TENSORS = ("sigma", "rho", "S", "kappae", "L", "PF", "RH", "Hallrho")
RANK2_COMPONENTS = ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")
RANK3_COMPONENTS = tuple(a + b + c for a in "xyz" for b in "xyz" for c in "xyz")
DEFAULT_RANK2_COMPONENTS = ("xx", "yy", "zz")
DEFAULT_RH_COMPONENTS = ("xyz", "yzx", "zxy")


@dataclass(frozen=True)
class PlotRequest:
    btj_path: Path
    quantity: str
    components: tuple[str, ...]
    axis: str
    subsample: int
    max_curves: int
    formats: tuple[str, ...]
    run_name: str
    out_dir: Path
    dry_run: bool
    apply_crta: bool
    tau_s: float
    field_t: float


@dataclass
class PlotOutputs:
    figure_paths: list[Path]
    csv_paths: list[Path]
    curve_values: dict[str, list[float]]
    native_command: str


def prompt(default: str, text: str) -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{text}{suffix}: ").strip()
    return value if value else default


def print_help_text() -> None:
    print(
        """
BoltzTraP2 native .btj plot helper
==================================

This script is for the integrated BoltzTraP2 JSON file (*.btj), not the
interpolation file (*.bt2). If only *.bt2 exists, first run:
  btp2 -vv -n 8 integrate case.bt2 10:300:10

Native command examples:
  Temperature dependent Sxx, Syy, Szz:
    btp2 -vv plot -c '["xx","yy","zz"]' -T -s 2 case.btj S

  Chemical-potential dependent Sxx:
    btp2 -vv plot -c '["xx"]' -u -s 2 case.btj S

Input meanings:
  Quantity:
    S       Seebeck tensor [V/K]
    sigma   electrical conductivity tensor divided by tau or lambda
    kappae  electronic thermal conductivity tensor divided by tau or lambda
    L       Lorenz tensor
    PF      power factor tensor S*sigma*S
    RH      Hall tensor
    rho     inverse conductivity tensor; without CRTA this is rho*tau0
    Hallrho Hall resistivity tensor RH*B
    cv      heat capacity
    n       carrier/electron count
    DOS     density of states

  Components:
    xx              one tensor component, e.g. Sxx
    xx,yy,zz        common diagonal tensor components
    scalar          average diagonal component, e.g. (Sxx+Syy+Szz)/3
    xyz,yzx,zxy     common Hall tensor components
    blank/default   xx,yy,zz for rank-2 tensors; xyz,yzx,zxy for RH/Hallrho

  Axis:
    T   x-axis is temperature; each curve is one mu-Ef value
    u   x-axis is chemical potential mu-Ef; each curve is one temperature

  Subsample:
    1 uses every curve, 2 every second curve, 5 every fifth curve.

  Max curves:
    Limits the saved figure to a readable number of curves after subsampling.
    Use 0 to keep every curve selected by --subsample.

Saved output:
  Transpot/<run-name>/figures/*.png|pdf|svg
  Transpot/<run-name>/csv/*.csv
  Transpot/<run-name>/btp2_native_plot_report.md
"""
    )


def infer_btj_path(path_text: str) -> Path:
    path = Path(path_text or ".").expanduser().resolve()
    if path.is_dir():
        candidates = sorted(path.glob("*.btj"))
        if not candidates:
            bt2_candidates = sorted(path.glob("*.bt2"))
            if bt2_candidates:
                raise FileNotFoundError(
                    f"No .btj found in {path}. Found .bt2 instead: {bt2_candidates[0].name}. "
                    "Run btp2 integrate first; btp2 plot reads .btj files."
                )
            raise FileNotFoundError(f"No .btj file found in {path}")
        return candidates[0]
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".bt2":
        raise ValueError(
            f"{path.name} is a .bt2 interpolation file. btp2 plot needs the integrated .btj file."
        )
    if path.suffix != ".btj":
        raise ValueError(f"Expected a .btj file, got {path}")
    return path


def parse_quantity(value: str) -> str:
    mapping = {q.lower(): q for q in QUANTITIES}
    key = value.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unknown quantity '{value}'. Choices: {', '.join(QUANTITIES)}")
    return mapping[key]


def parse_axis(value: str) -> str:
    key = value.strip().lower()
    if key in {"t", "temp", "temperature", "-t"}:
        return "T"
    if key in {"u", "mu", "chemical", "chemical-potential", "-u"}:
        return "mu"
    if key in {"both", "all"}:
        return "both"
    raise ValueError("Axis must be T, u/mu, or both")


def split_csv_text(value: str) -> list[str]:
    stripped = value.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise ValueError("JSON component list must look like [\"xx\",\"yy\"]")
        return [item.strip() for item in parsed if item.strip()]
    return [item.strip() for item in stripped.split(",") if item.strip()]


def parse_components(value: str, quantity: str) -> tuple[str, ...]:
    items = split_csv_text(value)
    if quantity not in TENSORS:
        return ("scalar",)
    if not items or value.strip().lower() in {"default", "auto"}:
        items = list(DEFAULT_RH_COMPONENTS if quantity in {"RH", "Hallrho"} else DEFAULT_RANK2_COMPONENTS)
    if len(items) == 1 and items[0].lower() == "all":
        items = list(RANK3_COMPONENTS if quantity in {"RH", "Hallrho"} else RANK2_COMPONENTS)

    valid = set(RANK3_COMPONENTS if quantity in {"RH", "Hallrho"} else RANK2_COMPONENTS) | {"scalar"}
    result: list[str] = []
    for item in items:
        item = item.lower()
        if item not in valid:
            raise ValueError(
                f"Component '{item}' is invalid for {quantity}. "
                f"Examples: {'xyz,yzx,zxy' if quantity in {'RH', 'Hallrho'} else 'xx,yy,zz'} or scalar"
            )
        if item not in result:
            result.append(item)
    return tuple(result)


def parse_formats(value: str) -> tuple[str, ...]:
    allowed = {"png", "pdf", "svg"}
    formats: list[str] = []
    for item in value.split(","):
        fmt = item.strip().lower().lstrip(".")
        if not fmt:
            continue
        if fmt not in allowed:
            raise ValueError(f"Unsupported format '{fmt}'. Use png,pdf,svg.")
        if fmt not in formats:
            formats.append(fmt)
    return tuple(formats or ("png", "pdf", "svg"))


def make_request(args: argparse.Namespace) -> PlotRequest:
    if args.interactive:
        print_help_text()
        args.btj = prompt(args.btj, "BTJ file or folder")
        args.quantity = prompt(args.quantity, "Quantity")
        args.components = prompt(args.components, "Components")
        args.axis = prompt(args.axis, "Axis (T, u, or both)")
        args.subsample = int(prompt(str(args.subsample), "Subsample"))
        args.max_curves = int(prompt(str(args.max_curves), "Maximum curves in each saved figure (0 = no limit)"))
        args.formats = prompt(args.formats, "Output formats")
        args.apply_crta = prompt("y" if args.apply_crta else "n", "Apply CRTA tau for absolute rho/sigma? (y/n)").lower() in {"y", "yes"}
        args.tau_s = float(prompt(str(args.tau_s), "Constant relaxation time tau [s]"))
        args.field_t = float(prompt(str(args.field_t), "Magnetic field B [T] for Hallrho=RH*B"))
        args.run_name = prompt(args.run_name, "Run/output folder name")

    btj_path = infer_btj_path(args.btj)
    quantity = parse_quantity(args.quantity)
    axis = parse_axis(args.axis)
    components = parse_components(args.components, quantity)
    formats = parse_formats(args.formats)
    if args.subsample < 1:
        raise ValueError("--subsample must be >= 1")
    if args.max_curves < 0:
        raise ValueError("--max-curves must be >= 0")
    run_name = args.run_name or f"btp2_native_plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_root = Path(args.out_root).expanduser().resolve() if args.out_root else btj_path.parent / "Transpot"
    out_dir = out_root / run_name
    return PlotRequest(
        btj_path=btj_path,
        quantity=quantity,
        components=components,
        axis=axis,
        subsample=args.subsample,
        max_curves=args.max_curves,
        formats=formats,
        run_name=run_name,
        out_dir=out_dir,
        dry_run=args.dry_run,
        apply_crta=bool(args.apply_crta),
        tau_s=float(args.tau_s),
        field_t=float(args.field_t),
    )


def import_boltztrap2():
    try:
        import scipy as sp
        import scipy.linalg as la
        import BoltzTraP2.serialization as serialization
        try:
            from BoltzTraP2.units import AVOGADRO
        except Exception:
            AVOGADRO = sp.constants.Avogadro
    except Exception as exc:
        raise RuntimeError(
            "Could not import BoltzTraP2/scipy. Run this through the btp2 conda environment, "
            "for example: DFT wien2k_btp2_btj_plot"
        ) from exc
    return sp, la, serialization, AVOGADRO


def load_quantity(request: PlotRequest):
    sp, la, serialization, AVOGADRO = import_boltztrap2()
    (
        data,
        fermi,
        Tr,
        _mu0,
        mur,
        N,
        sdos,
        cv,
        cond,
        seebeck,
        kappa,
        hall,
        metadata,
    ) = serialization.load_results(str(request.btj_path))
    metadata = dict(metadata)
    metadata["_plot_apply_crta"] = request.apply_crta

    conductivity_factor = 1.0
    if metadata.get("scattering_model") == "uniform_lambda":
        conductivity_factor = 1.0 / (sp.constants.alpha * sp.constants.c)
    sigma_for_rho = cond * conductivity_factor
    if request.apply_crta and metadata.get("scattering_model") == "uniform_tau":
        sigma_for_rho = sigma_for_rho * request.tau_s

    if request.quantity == "cv":
        nformulas = data.get_formula_count()
        y = cv * AVOGADRO / nformulas
    elif request.quantity == "n":
        y = N + data.nelect
    elif request.quantity == "DOS":
        y = sdos
    elif request.quantity == "sigma":
        y = cond * conductivity_factor
        if request.apply_crta and metadata.get("scattering_model") == "uniform_tau":
            y = y * request.tau_s
    elif request.quantity == "rho":
        y = np.empty_like(sigma_for_rho, dtype=float)
        for index in np.ndindex(sigma_for_rho.shape[:-2]):
            try:
                y[index] = np.linalg.inv(sigma_for_rho[index])
            except np.linalg.LinAlgError:
                y[index] = np.linalg.pinv(sigma_for_rho[index])
    elif request.quantity == "S":
        y = seebeck
    elif request.quantity == "kappae":
        y = kappa * conductivity_factor
        if request.apply_crta and metadata.get("scattering_model") == "uniform_tau":
            y = y * request.tau_s
    elif request.quantity == "L":
        y = np.empty_like(cond)
        for iT in range(y.shape[0]):
            for imu in range(y.shape[1]):
                try:
                    y[iT, imu] = la.solve(cond[iT, imu].T, kappa[iT, imu].T).T / Tr[iT]
                except Exception:
                    y[iT, imu] = (np.linalg.pinv(cond[iT, imu]) @ kappa[iT, imu]) / Tr[iT]
    elif request.quantity == "PF":
        y = np.empty_like(cond)
        for iT in range(y.shape[0]):
            for imu in range(y.shape[1]):
                y[iT, imu] = cond[iT, imu] @ seebeck[iT, imu] @ seebeck[iT, imu]
        y *= conductivity_factor
        if request.apply_crta and metadata.get("scattering_model") == "uniform_tau":
            y = y * request.tau_s
    elif request.quantity == "RH":
        y = hall
    elif request.quantity == "Hallrho":
        y = hall * request.field_t
    else:
        raise ValueError(request.quantity)

    return data, float(fermi), np.asarray(Tr), np.asarray(mur), y, metadata


def component_tuple(component: str) -> tuple[int, ...] | None:
    if component == "scalar":
        return None
    axes = {"x": 0, "y": 1, "z": 2}
    return tuple(axes[c] for c in component)


def component_series(y: np.ndarray, quantity: str, component: str, base_indices: list[object], x: np.ndarray) -> np.ndarray:
    c = component_tuple(component)
    if c is not None:
        return y[tuple(base_indices + list(c))]
    thisy = np.zeros_like(x, dtype=float)
    if quantity in {"RH", "Hallrho"}:
        complements = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    else:
        complements = ((0, 0), (1, 1), (2, 2))
    for item in complements:
        thisy += y[tuple(base_indices + list(item))]
    return thisy / float(len(complements))


def quantity_ylabel(quantity: str, component: str, metadata: dict) -> str:
    desc = component
    if quantity == "cv":
        return "cv [J mol$^{-1}$ K$^{-1}$]"
    if quantity == "n":
        return "n [|e| uc$^{-1}$]"
    if quantity == "DOS":
        return "DOS [uc$^{-1}$]"
    if quantity == "S":
        return f"S({desc}) [V K$^{{-1}}$]"
    if quantity == "RH":
        return f"RH({desc}) [m$^3$ C$^{{-1}}$]"
    if quantity == "Hallrho":
        return f"Hall rho({desc}) [Ohm m]"
    if quantity == "rho":
        if metadata.get("scattering_model") == "uniform_tau":
            return f"rho({desc}) [Ohm m]" if metadata.get("_plot_apply_crta") else f"rho({desc})*tau0 [Ohm m s]"
        if metadata.get("scattering_model") == "uniform_lambda":
            return f"rho({desc})*lambda0 [Ohm m$^2$]"
        return f"rho({desc}) [Ohm m]"
    if quantity == "L":
        return f"L({desc}) [W Ohm K$^{{-2}}$]"
    scattering = metadata.get("scattering_model", "")
    denom = "lambda0" if scattering == "uniform_lambda" else "tau0"
    if quantity == "sigma":
        if metadata.get("_plot_apply_crta") and scattering == "uniform_tau":
            return f"sigma({desc}) [Ohm$^{{-1}}$ m$^{{-1}}$]"
        return f"sigma({desc})/{denom}"
    if quantity == "kappae":
        if metadata.get("_plot_apply_crta") and scattering == "uniform_tau":
            return f"kappae({desc}) [W m$^{{-1}}$ K$^{{-1}}$]"
        return f"kappae({desc})/{denom}"
    if quantity == "PF":
        if metadata.get("_plot_apply_crta") and scattering == "uniform_tau":
            return f"PF({desc}) [W m$^{{-1}}$ K$^{{-2}}$]"
        return f"PF({desc})/{denom}"
    return quantity


def native_command(request: PlotRequest, axis: str) -> str:
    if request.quantity in {"rho", "Hallrho"}:
        return f"# {request.quantity} is derived by this wrapper from BTJ tensors; no native btp2 plot quantity exists"
    axis_flag = "-T" if axis == "T" else "-u"
    cmd = ["btp2", "-vv", "plot"]
    if request.quantity in TENSORS:
        cmd.extend(["-c", json.dumps(list(request.components))])
    cmd.extend([axis_flag, "-s", str(request.subsample), str(request.btj_path), request.quantity])
    return " ".join(shlex.quote(part) for part in cmd)


def plot_one_axis(request: PlotRequest, axis: str) -> PlotOutputs:
    _data, fermi, Tr, mur, y_full, metadata = load_quantity(request)
    figures_dir = request.out_dir / "figures"
    csv_dir = request.out_dir / "csv"
    figures_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    if axis == "T":
        x = Tr
        z = mur[:: request.subsample] - fermi
        y = y_full[:, :: request.subsample]
        x_label = "Temperature T [K]"
        curve_label = "mu_minus_Ef_Ha"
        curve_display = "mu-Ef"
        curve_unit = "Ha"
        filename_axis = "vs_T"
    else:
        x = mur - fermi
        z = Tr[:: request.subsample]
        y = y_full[:: request.subsample, :]
        x_label = "mu - Ef [Ha]"
        curve_label = "temperature_K"
        curve_display = "T"
        curve_unit = "K"
        filename_axis = "vs_mu"

    original_curve_count = len(z)
    if request.max_curves and len(z) > request.max_curves:
        chosen = np.unique(np.rint(np.linspace(0, len(z) - 1, request.max_curves)).astype(int))
        z = z[chosen]
        y = y[:, chosen] if axis == "T" else y[chosen, :]

    figure_paths: list[Path] = []
    csv_paths: list[Path] = []
    curve_values: dict[str, list[float]] = {}

    for component in request.components:
        stem = f"{request.quantity}_{component}_{filename_axis}"
        curve_values[stem] = [float(v) for v in z]
        csv_path = csv_dir / f"{stem}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([x_label, curve_label, f"{request.quantity}_{component}"])
            for iz, zv in enumerate(z):
                base_indices: list[object] = [slice(None), iz] if axis == "T" else [iz, slice(None)]
                thisy = component_series(y, request.quantity, component, base_indices, x)
                for xv, yv in zip(x, thisy):
                    writer.writerow([float(xv), float(zv), float(yv)])
        csv_paths.append(csv_path)

        fig, ax = plt.subplots(figsize=(11.0, 6.5))
        for iz, zv in enumerate(z):
            base_indices = [slice(None), iz] if axis == "T" else [iz, slice(None)]
            thisy = component_series(y, request.quantity, component, base_indices, x)
            label = f"{curve_display}={zv:.6g} {curve_unit}"
            ax.plot(x, thisy, label=label, linewidth=1.4)
        if axis == "mu":
            ax.axvline(0.0, color="0.15", linewidth=1.0)
        if request.quantity == "L":
            ax.axhline(2.44e-8, color="0.15", linewidth=1.0, linestyle="--", label="L0=2.44e-8")
        ax.set_xlabel(x_label)
        ax.set_ylabel(quantity_ylabel(request.quantity, component, metadata))
        ax.set_title(f"{request.quantity} {component} {filename_axis}")
        preview = ", ".join(f"{v:.5g}" for v in z[:8])
        if len(z) > 8:
            preview += f", ... ({len(z)} curves)"
        ax.text(
            0.01,
            0.99,
            f"Curves: {curve_display} [{curve_unit}] = {preview}\n"
            f"Shown {len(z)} of {original_curve_count} after subsample={request.subsample}; full list in CSV/report",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            ha="left",
            bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.8},
        )
        legend_cols = 1 if len(z) <= 12 else 2 if len(z) <= 28 else 3
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            fontsize=5.5 if len(z) > 20 else 6.5,
            ncol=legend_cols,
            frameon=True,
        )
        fig.subplots_adjust(
            left=0.10,
            right=0.70 if legend_cols == 1 else 0.58 if legend_cols == 2 else 0.50,
            bottom=0.15,
            top=0.90,
        )
        for fmt in request.formats:
            out_path = figures_dir / f"{stem}.{fmt}"
            fig.savefig(out_path, dpi=300 if fmt == "png" else None)
            figure_paths.append(out_path)
        plt.close(fig)

    return PlotOutputs(figure_paths, csv_paths, curve_values, native_command(request, axis))


def write_report(request: PlotRequest, outputs: list[PlotOutputs]) -> Path:
    request.out_dir.mkdir(parents=True, exist_ok=True)
    report = request.out_dir / "btp2_native_plot_report.md"
    lines = [
        "# BoltzTraP2 Native BTJ Plot Report",
        "",
        f"- Created: {datetime.now().isoformat(timespec='seconds')}",
        f"- Working directory: `{Path.cwd()}`",
        f"- BTJ file: `{request.btj_path}`",
        f"- Output directory: `{request.out_dir}`",
        f"- Quantity: `{request.quantity}`",
        f"- Components: `{', '.join(request.components)}`",
        f"- Axis selection: `{request.axis}`",
        f"- Subsample: `{request.subsample}`",
        f"- Max curves per figure: `{request.max_curves}`",
        f"- Formats: `{', '.join(request.formats)}`",
        f"- Apply CRTA tau: `{request.apply_crta}`",
        f"- Tau [s]: `{request.tau_s:g}`",
        f"- Magnetic field for Hallrho [T]: `{request.field_t:g}`",
        "",
        "## Equivalent Native Commands",
        "",
    ]
    for output in outputs:
        lines.append(f"```bash\n{output.native_command}\n```")
    lines.extend(["", "## Curve Values Used", ""])
    for output in outputs:
        for stem, values in output.curve_values.items():
            label = "mu-Ef [Ha]" if stem.endswith("vs_T") else "Temperature [K]"
            values_text = ", ".join(f"{v:.10g}" for v in values)
            lines.append(f"- `{stem}` curves by {label}: {values_text}")
    lines.extend(["", "## Figures", ""])
    for output in outputs:
        for path in output.figure_paths:
            lines.append(f"- `{path}`")
    lines.extend(["", "## CSV Files", ""])
    for output in outputs:
        for path in output.csv_paths:
            lines.append(f"- `{path}`")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This script saves the same type of quantity/component/axis selection used by `btp2 plot`.",
            "- `rho` is derived by inverting the full conductivity tensor. Without CRTA it is `rho*tau0`; with CRTA it is absolute `rho`.",
            "- `Hallrho` is derived as `RH*B` from the Hall tensor and the magnetic field above.",
            "- `btp2 plot` reads `.btj` integration output. It does not read `.bt2` interpolation files directly.",
            "- Use `DFT wien2k_btp2_calculate` or `btp2 integrate` first if the `.btj` file is missing.",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive native-style BoltzTraP2 plots from integrated .btj files."
    )
    parser.add_argument("--btj", default=".", help="BTJ file or folder containing one .btj file.")
    parser.add_argument("--quantity", default="S", help=f"Quantity: {', '.join(QUANTITIES)}")
    parser.add_argument(
        "--components",
        default="xx,yy,zz",
        help='Components, e.g. xx or xx,yy,zz or \'["xx","yy"]\' or scalar.',
    )
    parser.add_argument("--axis", default="T", help="T, u/mu, or both.")
    parser.add_argument("--subsample", type=int, default=2, help="Use every Nth curve.")
    parser.add_argument(
        "--max-curves",
        type=int,
        default=40,
        help="Maximum curves saved per figure after subsampling; 0 = no limit.",
    )
    parser.add_argument("--formats", default="png,pdf,svg", help="Comma list: png,pdf,svg.")
    parser.add_argument("--apply-crta", action="store_true", help="Apply constant tau to sigma/kappae/PF and convert rho*tau to rho.")
    parser.add_argument("--tau-s", type=float, default=1e-14, help="Constant relaxation time in seconds for --apply-crta.")
    parser.add_argument("--field-t", type=float, default=1.0, help="Magnetic field in tesla for Hallrho=RH*B.")
    parser.add_argument("--run-name", default="", help="Output folder under Transpot/.")
    parser.add_argument("--out-root", default="", help="Output root; default is <btj-folder>/Transpot.")
    parser.add_argument("--interactive", action="store_true", help="Ask for options with examples.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and write report without loading .btj.")
    parser.add_argument("--show-help-examples", action="store_true", help="Print detailed input examples and exit.")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.show_help_examples:
        print_help_text()
        return 0
    if sys.stdin.isatty() and not any(arg.startswith("--") for arg in sys.argv[1:]):
        args.interactive = True

    try:
        request = make_request(args)
    except Exception as exc:
        parser.error(str(exc))

    axes = ("T", "mu") if request.axis == "both" else (request.axis,)
    if request.dry_run:
        request.out_dir.mkdir(parents=True, exist_ok=True)
        outputs = [
            PlotOutputs([], [], {f"{request.quantity}_{'_'.join(request.components)}_{axis}": []}, native_command(request, axis))
            for axis in axes
        ]
        report = write_report(request, outputs)
        for output in outputs:
            print(output.native_command)
        print(f"Dry-run report: {report}")
        return 0

    all_outputs: list[PlotOutputs] = []
    for axis in axes:
        print(f"Loading {request.btj_path} and plotting {request.quantity} on axis {axis} ...", flush=True)
        all_outputs.append(plot_one_axis(request, axis))
    report = write_report(request, all_outputs)
    print(f"Saved output: {request.out_dir}")
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
