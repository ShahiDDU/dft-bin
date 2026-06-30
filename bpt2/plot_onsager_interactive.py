#!/usr/bin/env python3
"""Interactive plotting helper for BoltzTraP2 non-doping .trace outputs.

This script is intentionally plotting-only. It reads an existing .trace file
and, when present, the matching .condtens and .halltens files for tensor
components. It does not run btp2 or WIEN2k.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np


AXES = ("T", "Ef")
COORDS = "xyz"
RANK2_COMPONENTS = tuple(a + b for a in COORDS for b in COORDS)
RANK2_FILE_COMPONENTS = tuple(a + b for b in COORDS for a in COORDS)
RANK3_COMPONENTS = tuple(a + b + c for a in COORDS for b in COORDS for c in COORDS)
RANK3_FILE_COMPONENTS = tuple(a + b + c for c in COORDS for b in COORDS for a in COORDS)
TRACE_COLUMN_NAMES = ("Ef", "T", "n", "DOS", "S", "sigma", "RH", "kappae", "cv", "chi")
TRACE_LABELS = {
    "Ef": "Ef [Ry]",
    "T": "Temperature [K]",
    "n": "N [e/uc]",
    "DOS": "DOS(Ef) [1/(Ha uc)]",
    "S": "Seebeck coefficient S [V/K]",
    "sigma": "Electrical conductivity sigma/tau [1/(ohm m s)]",
    "RH": "Hall coefficient RH [m^3/C]",
    "rho": "Electrical resistivity from inverse sigma",
    "Hallrho": "Hall resistivity RH*B [ohm m]",
    "kappae": "Electronic thermal conductivity kappae/tau [W/(m K s)]",
    "cv": "Heat capacity cv [J/(mol K)]",
    "chi": "Magnetic susceptibility chi [m^3/mol]",
    "PF": "Power factor S^2 sigma/tau [W/(m K^2 s)]",
    "L": "Lorenz tensor L [W ohm / K^2]",
}
ALL_QUANTITIES = ("cv", "n", "DOS", "sigma", "rho", "S", "kappae", "L", "PF", "RH", "Hallrho", "chi")
DEFAULT_QUANTITIES = ("cv", "n", "DOS", "sigma", "S", "kappae", "PF", "RH", "chi")
DEFAULT_TENSOR_COMPONENTS = ("scalar", "xx", "yy", "zz")
DEFAULT_HALL_COMPONENTS = ("scalar", "xyz", "yzx", "zxy")
CRTA_QUANTITIES = {"sigma", "kappae", "PF"}


@dataclass
class QuantityData:
    name: str
    rank: int
    values: np.ndarray
    label: str


@dataclass
class TraceData:
    trace_path: Path
    condtens_path: Path | None
    halltens_path: Path | None
    temperatures: np.ndarray
    ef_values: np.ndarray
    quantities: dict[str, QuantityData]
    n_rows: int


def unique_preserve(values: np.ndarray, *, decimals: int = 12) -> np.ndarray:
    seen: set[float] = set()
    unique: list[float] = []
    for value in values:
        key = round(float(value), decimals)
        if key not in seen:
            seen.add(key)
            unique.append(float(value))
    return np.asarray(unique, dtype=float)


def read_numeric_table(path: Path, min_cols: int) -> np.ndarray:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < min_cols:
                continue
            rows.append([float(part) for part in parts[:min_cols]])
    if not rows:
        raise ValueError(f"No numeric rows found in {path}")
    return np.asarray(rows, dtype=float)


def infer_trace_path(path_text: str) -> Path:
    path = Path(path_text).expanduser().resolve()
    if path.is_dir():
        candidates = sorted(p for p in path.glob("*.trace") if not p.name.endswith(".dope.trace"))
        if not candidates:
            raise FileNotFoundError(f"No non-doping .trace file found in {path}")
        return candidates[0]
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.name.endswith(".trace"):
        raise ValueError(f"Expected a .trace file, got {path}")
    if path.name.endswith(".dope.trace"):
        raise ValueError(
            f"{path.name} is a doping trace file. Use plot_doping_only_interactive.py for .dope.trace."
        )
    return path


def related_path(trace_path: Path, suffix: str) -> Path:
    return trace_path.with_name(trace_path.name[: -len(".trace")] + suffix)


def parse_quantity_list(text: str | None) -> list[str]:
    if text is None or text.strip().lower() in {"", "default"}:
        return list(DEFAULT_QUANTITIES)
    lowered = text.strip().lower()
    if lowered == "all":
        return list(ALL_QUANTITIES)
    mapping = {name.lower(): name for name in ALL_QUANTITIES}
    chosen: list[str] = []
    for item in text.split(","):
        key = item.strip().lower()
        if not key:
            continue
        if key not in mapping:
            raise ValueError(f"Unknown quantity '{item}'. Choices: default, all, {', '.join(ALL_QUANTITIES)}")
        chosen.append(mapping[key])
    if not chosen:
        raise ValueError("No quantities selected")
    return chosen


def parse_float_selection(text: str | None) -> list[float] | str | None:
    if text is None:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    if stripped.lower() == "all":
        return "all"
    return [float(part.strip()) for part in stripped.split(",") if part.strip()]


def load_reshaped(path: Path, min_cols: int, n_ef: int, n_t: int, ef_values: np.ndarray, t_values: np.ndarray) -> np.ndarray:
    raw = read_numeric_table(path, min_cols)
    expected = n_ef * n_t
    if raw.shape[0] != expected:
        raise ValueError(f"{path} row count {raw.shape[0]} does not match trace grid {expected}")
    block = raw.reshape(n_ef, n_t, raw.shape[1])
    if not np.allclose(block[:, 0, 0], ef_values, rtol=0.0, atol=1e-10):
        raise ValueError(f"{path} Ef grid does not match .trace file")
    if not np.allclose(block[0, :, 1], t_values, rtol=0.0, atol=1e-8):
        raise ValueError(f"{path} temperature grid does not match .trace file")
    return block.transpose(1, 0, 2)


def rank2_tensor_from_condtens(cond: np.ndarray, start_col: int) -> np.ndarray:
    values = cond[:, :, start_col : start_col + 9]
    return values.reshape(cond.shape[0], cond.shape[1], 3, 3, order="F")


def rank3_tensor_from_halltens(hall: np.ndarray) -> np.ndarray:
    values = hall[:, :, 3:30]
    return values.reshape(hall.shape[0], hall.shape[1], 3, 3, 3, order="F")


def invert_rank2_tensor(tensor: np.ndarray) -> np.ndarray:
    out = np.empty_like(tensor, dtype=float)
    for index in np.ndindex(tensor.shape[:-2]):
        try:
            out[index] = np.linalg.inv(tensor[index])
        except np.linalg.LinAlgError:
            out[index] = np.linalg.pinv(tensor[index])
    return out


def compute_lorenz(sigma: np.ndarray, kappae: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    out = np.empty_like(kappae, dtype=float)
    for it, temp in enumerate(temperatures):
        for ie in range(sigma.shape[1]):
            sig = sigma[it, ie]
            kap = kappae[it, ie]
            try:
                out[it, ie] = np.linalg.solve(sig.T, kap.T).T / temp
            except np.linalg.LinAlgError:
                out[it, ie] = kap @ np.linalg.pinv(sig) / temp
    return out


def load_trace_data(trace_path: Path, requested: Iterable[str], *, apply_crta: bool, tau_s: float, field_t: float) -> TraceData:
    raw = read_numeric_table(trace_path, len(TRACE_COLUMN_NAMES))
    t_values = unique_preserve(raw[:, 1])
    ef_values = unique_preserve(raw[:, 0])
    n_t = len(t_values)
    n_ef = len(ef_values)
    expected = n_t * n_ef
    if raw.shape[0] != expected:
        raise ValueError(
            f"Trace grid is not rectangular: {raw.shape[0]} rows, {n_t} temperatures, {n_ef} Ef values"
        )
    block = raw.reshape(n_ef, n_t, raw.shape[1]).transpose(1, 0, 2)
    quantities: dict[str, QuantityData] = {}
    requested_set = set(requested)

    for col, name in enumerate(TRACE_COLUMN_NAMES):
        if name in requested_set and name not in {"Ef", "T", "S", "sigma", "RH", "kappae"}:
            quantities[name] = QuantityData(name, 0, block[:, :, col], TRACE_LABELS[name])

    cond_path = related_path(trace_path, ".condtens")
    hall_path = related_path(trace_path, ".halltens")
    cond = load_reshaped(cond_path, 30, n_ef, n_t, ef_values, t_values) if cond_path.exists() else None
    hall = load_reshaped(hall_path, 30, n_ef, n_t, ef_values, t_values) if hall_path.exists() else None

    sigma_tensor: np.ndarray | None = None
    seebeck_tensor: np.ndarray | None = None
    kappae_tensor: np.ndarray | None = None

    if cond is not None:
        sigma_tensor = rank2_tensor_from_condtens(cond, 3)
        seebeck_tensor = rank2_tensor_from_condtens(cond, 12)
        kappae_tensor = rank2_tensor_from_condtens(cond, 21)
        if apply_crta:
            sigma_tensor = sigma_tensor * tau_s
            kappae_tensor = kappae_tensor * tau_s
    if "sigma" in requested_set:
        if sigma_tensor is not None:
            quantities["sigma"] = QuantityData("sigma", 2, sigma_tensor, crta_label(TRACE_LABELS["sigma"], apply_crta, tau_s))
        else:
            values = block[:, :, 5] * (tau_s if apply_crta else 1.0)
            quantities["sigma"] = QuantityData("sigma", 0, values, crta_label(TRACE_LABELS["sigma"], apply_crta, tau_s))
    if "rho" in requested_set:
        if sigma_tensor is None:
            raise ValueError("Quantity rho requires a matching .condtens file")
        label = "rho [ohm m]" if apply_crta else "rho*tau [ohm m s]"
        quantities["rho"] = QuantityData("rho", 2, invert_rank2_tensor(sigma_tensor), label)
    if "S" in requested_set:
        if seebeck_tensor is not None:
            quantities["S"] = QuantityData("S", 2, seebeck_tensor, TRACE_LABELS["S"])
        else:
            quantities["S"] = QuantityData("S", 0, block[:, :, 4], TRACE_LABELS["S"])
    if "kappae" in requested_set:
        if kappae_tensor is not None:
            quantities["kappae"] = QuantityData(
                "kappae", 2, kappae_tensor, crta_label(TRACE_LABELS["kappae"], apply_crta, tau_s)
            )
        else:
            values = block[:, :, 7] * (tau_s if apply_crta else 1.0)
            quantities["kappae"] = QuantityData("kappae", 0, values, crta_label(TRACE_LABELS["kappae"], apply_crta, tau_s))
    if "RH" in requested_set:
        if hall is not None:
            quantities["RH"] = QuantityData("RH", 3, rank3_tensor_from_halltens(hall), TRACE_LABELS["RH"])
        else:
            quantities["RH"] = QuantityData("RH", 0, block[:, :, 6], TRACE_LABELS["RH"])
    if "Hallrho" in requested_set:
        if hall is None:
            raise ValueError("Quantity Hallrho requires a matching .halltens file")
        quantities["Hallrho"] = QuantityData(
            "Hallrho",
            3,
            rank3_tensor_from_halltens(hall) * field_t,
            f"Hall resistivity RH*B [ohm m], B={field_t:g} T",
        )
    if "PF" in requested_set:
        if sigma_tensor is not None and seebeck_tensor is not None:
            pf = np.einsum("...ij,...jk,...kl->...il", seebeck_tensor, sigma_tensor, seebeck_tensor)
            if apply_crta:
                pf = pf * tau_s if cond is None else pf
            quantities["PF"] = QuantityData("PF", 2, pf, crta_label(TRACE_LABELS["PF"], apply_crta, tau_s))
        else:
            scale = tau_s if apply_crta else 1.0
            quantities["PF"] = QuantityData("PF", 0, (block[:, :, 4] ** 2) * block[:, :, 5] * scale, crta_label(TRACE_LABELS["PF"], apply_crta, tau_s))
    if "L" in requested_set:
        if sigma_tensor is None or kappae_tensor is None:
            raise ValueError("Quantity L requires a matching .condtens file")
        quantities["L"] = QuantityData("L", 2, compute_lorenz(sigma_tensor, kappae_tensor, t_values), TRACE_LABELS["L"])

    missing = [name for name in requested if name not in quantities]
    if missing:
        raise ValueError(f"Could not prepare requested quantities: {', '.join(missing)}")

    return TraceData(
        trace_path=trace_path,
        condtens_path=cond_path if cond_path.exists() else None,
        halltens_path=hall_path if hall_path.exists() else None,
        temperatures=t_values,
        ef_values=ef_values,
        quantities=quantities,
        n_rows=raw.shape[0],
    )


def crta_label(label: str, apply_crta: bool, tau_s: float) -> str:
    if not apply_crta:
        return label
    return f"{label} multiplied by tau={tau_s:g} s"


def parse_axes(text: str) -> list[str]:
    lowered = text.strip().lower()
    if lowered in {"both", "all"}:
        return list(AXES)
    mapping = {"t": "T", "temperature": "T", "ef": "Ef", "mu": "Ef", "chemical": "Ef"}
    axes: list[str] = []
    for item in text.split(","):
        key = item.strip().lower()
        if key in mapping:
            axes.append(mapping[key])
        else:
            raise ValueError("Axes must be T, Ef, or both")
    return axes


def parse_components(text: str, rank: int) -> list[str]:
    lowered = text.strip().lower()
    if rank == 0:
        return ["scalar"]
    if lowered in {"", "default"}:
        return list(DEFAULT_HALL_COMPONENTS if rank == 3 else DEFAULT_TENSOR_COMPONENTS)
    if lowered == "all":
        return ["scalar", *(RANK3_COMPONENTS if rank == 3 else RANK2_COMPONENTS)]
    allowed = {"scalar", *(RANK3_COMPONENTS if rank == 3 else RANK2_COMPONENTS)}
    other_rank = set(RANK2_COMPONENTS if rank == 3 else RANK3_COMPONENTS)
    components = [item.strip().lower() for item in text.split(",") if item.strip()]
    compatible = [item for item in components if item in allowed]
    bad = [item for item in components if item not in allowed and item not in other_rank]
    if bad:
        raise ValueError(f"Invalid components {bad}. Use default, all, scalar, or tensor labels.")
    if compatible:
        return compatible
    raise ValueError(
        f"No rank-{rank} components found in {components}. "
        f"Examples: {'xyz,yzx,zxy' if rank == 3 else 'xx,yy,zz'}."
    )


def select_indices(values: np.ndarray, selection: list[float] | str | None, subsample: int, max_curves: int) -> list[int]:
    if selection == "all":
        indices = list(range(len(values)))
        if max_curves > 0 and len(indices) > max_curves:
            return np.unique(np.rint(np.linspace(0, len(values) - 1, max_curves)).astype(int)).tolist()
        return indices
    if isinstance(selection, list):
        indices: list[int] = []
        for selected in selection:
            idx = int(np.argmin(np.abs(values - selected)))
            if idx not in indices:
                indices.append(idx)
        return indices
    step = max(1, subsample)
    indices = list(range(0, len(values), step))
    if max_curves > 0 and len(indices) > max_curves:
        step = max(step, math.ceil(len(values) / max_curves))
        indices = list(range(0, len(values), step))
    return indices


def component_values(quantity: QuantityData, component: str) -> np.ndarray:
    values = quantity.values
    if quantity.rank == 0:
        return values
    if quantity.rank == 2:
        if component == "scalar":
            return np.trace(values, axis1=2, axis2=3) / 3.0
        i, j = "xyz".index(component[0]), "xyz".index(component[1])
        return values[:, :, i, j]
    if component == "scalar":
        return (values[:, :, 0, 1, 2] + values[:, :, 1, 2, 0] + values[:, :, 2, 0, 1]) / 3.0
    i, j, k = "xyz".index(component[0]), "xyz".index(component[1]), "xyz".index(component[2])
    return values[:, :, i, j, k]


def safe_name(text: str) -> str:
    return text.replace("/", "_").replace(" ", "_").replace("*", "x")


def save_curve_csv(path: Path, x_label: str, curves: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([x_label, "curve_label", "value"])
        for label, x_vals, y_vals in curves:
            for x, y in zip(x_vals, y_vals):
                writer.writerow([f"{float(x):.12g}", label, f"{float(y):.12g}"])


def curve_note(curves: list[tuple[str, np.ndarray, np.ndarray]], max_labels: int = 8) -> str:
    labels = [label for label, _, _ in curves]
    if len(labels) <= max_labels:
        return "Curves: " + ", ".join(labels)
    shown = ", ".join(labels[:max_labels])
    return f"Curves ({len(labels)}): {shown}, ...; full list in report/CSV"


def plot_curves(path_base: Path, x_label: str, y_label: str, title: str, curves: list[tuple[str, np.ndarray, np.ndarray]], formats: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 7,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "lines.linewidth": 1.25,
        }
    )
    path_base.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    for label, x_vals, y_vals in curves:
        ax.plot(x_vals, y_vals, label=label)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    note = curve_note(curves)
    ax.text(
        0.01,
        0.01,
        note,
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=6.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "0.75", "alpha": 0.82},
    )
    if len(curves) <= 20:
        ax.legend(loc="best", frameon=False)
    else:
        ax.text(0.01, 0.99, f"{len(curves)} curves", transform=ax.transAxes, va="top", ha="left")
    fig.tight_layout()
    for fmt in formats:
        fig.savefig(path_base.with_suffix(f".{fmt}"))
    plt.close(fig)


def build_curves(
    data: TraceData,
    quantity: QuantityData,
    component: str,
    axis: str,
    selection: list[float] | str | None,
    subsample: int,
    max_curves: int,
) -> tuple[str, str, list[tuple[str, np.ndarray, np.ndarray]]]:
    vals = component_values(quantity, component)
    if axis == "T":
        x_vals = data.temperatures
        indices = select_indices(data.ef_values, selection, subsample, max_curves)
        curves = [(f"Ef={data.ef_values[idx]:.6g} Ry", x_vals, vals[:, idx]) for idx in indices]
        return "temperature_K", TRACE_LABELS["T"], curves
    x_vals = data.ef_values
    indices = select_indices(data.temperatures, selection, subsample, max_curves)
    curves = [(f"T={data.temperatures[idx]:.6g} K", x_vals, vals[idx, :]) for idx in indices]
    return "Ef_Ry", TRACE_LABELS["Ef"], curves


def prompt_if_needed(args: argparse.Namespace, *, force: bool = False) -> None:
    if not (args.interactive or force):
        return
    print("\nBoltzTraP2 .trace Onsager plotting helper")
    print("Quantities:")
    print("  default = cv,n,DOS,sigma,S,kappae,PF,RH,chi")
    print("  all     = default plus rho,L,Hallrho")
    print("  manual  = comma list, for example S,sigma,rho,PF,Hallrho or L")
    print("  to plot Sxx: choose quantity S and component xx")
    print("  to plot Sxy: choose quantity S and component xy")
    print("Components:")
    print("  default rank-2 = scalar,xx,yy,zz; RH/Hallrho = scalar,xyz,yzx,zxy")
    print("  all = every tensor component; manual = scalar,xx,yy or xyz,yzx")
    print("Axes:")
    print("  T plots quantity vs temperature with selected Ef curves")
    print("  Ef plots quantity vs Ef with selected temperature curves")
    print("Curve values:")
    print("  blank = automatic subsampling; all = full grid candidates limited by Max curves; comma list = exact requested Ef or T values")
    print("  Set Max curves to 0 only when you really want every possible curve.")
    print("Custom formulas:")
    print("  Examples: Savg_xy=(Sxx+Syy)/2 or S_mix=(Sxx+Sxy)/2")
    print("  You may also enter only the expression, e.g. (Sxx+Sxy)/2; it will be named custom_1.")
    print("  Include the source quantity in --quantities; for these examples choose quantity S.")
    print("\nInput examples:")
    print("  Plot Sxx vs Ef at T=100 K:")
    print("    Quantities = S")
    print("    Components = xx")
    print("    Axes = Ef")
    print("    Curve values = 100")
    print("  Plot Sxx vs T for selected Ef values:")
    print("    Quantities = S")
    print("    Components = xx")
    print("    Axes = T")
    print("    Curve values = 0.0143564,0.02")
    print("  Plot custom (Sxx+Sxy)/2:")
    print("    Quantities = S")
    print("    Components = scalar")
    print("    Custom formula = S_mix=(Sxx+Sxy)/2")
    print("    Plot only custom = yes")
    print("  Plot several tensor components together:")
    print("    Quantities = S")
    print("    Components = xx,yy,zz")
    print("    Axes = both")
    print("  Plot resistivity rhoxx and rhoxy vs T:")
    print("    Quantities = rho")
    print("    Components = xx,xy")
    print("    Axes = T")
    print("  Plot Hall resistivity rho_xy = RHxyz*Bz vs T:")
    print("    Quantities = Hallrho")
    print("    Components = xyz")
    print("    Axes = T")
    print("\nLeave blank to keep the value in square brackets.")
    quantities = input(
        f"Quantities [{args.quantities}] (examples: S | sigma | rho | Hallrho | PF | RH | all): "
    ).strip()
    components = input(
        f"Components [{args.components}] (examples: scalar | xx | xy | xx,yy,zz | xyz for RH | all): "
    ).strip()
    axes = input(
        f"Axes [{args.axes}] (T = x-axis temperature, Ef = x-axis Fermi level, both): "
    ).strip()
    curve_values = input(
        "Curve values [automatic] (if Axes=Ef enter temperatures e.g. 100,300; if Axes=T enter Ef values e.g. 0.0143564,0.02; use all for grid candidates, limited by max-curves): "
    ).strip()
    custom = input(
        "Custom formula(s) [none] (examples: S_mix=(Sxx+Sxy)/2 or just (Sxx+Sxy)/2): "
    ).strip()
    only_custom = False
    if custom:
        only_custom = input(
            "Plot only custom formula output? [y/N] (yes = only S_mix; no = source quantity plus custom): "
        ).strip().lower() in {"y", "yes"}
    crta = input(
        f"Apply CRTA tau scaling? [y/N] (yes gives absolute sigma/kappae/PF/rho using tau={args.tau_s:g} s): "
    ).strip().lower()
    field = input(
        f"Magnetic field B [T] for Hallrho=RH*B [{args.field_t:g}]: "
    ).strip()
    if quantities:
        args.quantities = quantities
    if components:
        args.components = components
    if axes:
        args.axes = axes
    if curve_values:
        args.curve_values = curve_values
    if custom:
        new_custom = [item.strip() for item in custom.split(";") if item.strip()]
        args.custom = [*(args.custom or []), *new_custom]
    if only_custom:
        args.only_custom = True
    if crta in {"y", "yes"}:
        args.apply_crta = True
    if field:
        args.field_t = float(field)


def write_report(
    path: Path,
    data: TraceData,
    args: argparse.Namespace,
    outputs: list[Path],
    quantities: list[str],
    plot_curve_records: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# BoltzTraP2 .trace Onsager Plot Report\n\n")
        handle.write(f"- Generated: {datetime.now().isoformat(timespec='seconds')}\n")
        handle.write(f"- Working directory: `{Path.cwd()}`\n")
        handle.write(f"- Command: `{' '.join(sys.argv)}`\n")
        handle.write(f"- Trace file: `{data.trace_path}`\n")
        handle.write(f"- Output directory: `{path.parent}`\n")
        handle.write(f"- Condtens file: `{data.condtens_path}`\n")
        handle.write(f"- Halltens file: `{data.halltens_path}`\n")
        handle.write(f"- Rows: {data.n_rows}\n")
        handle.write(f"- Temperatures: {len(data.temperatures)} values, {data.temperatures[0]:g} to {data.temperatures[-1]:g} K\n")
        handle.write(f"- Ef grid: {len(data.ef_values)} values, {data.ef_values[0]:g} to {data.ef_values[-1]:g} Ry\n")
        handle.write(f"- Quantities: {', '.join(quantities)}\n")
        handle.write(f"- Components option: `{args.components}`\n")
        handle.write(f"- Axes: `{args.axes}`\n")
        handle.write(f"- Curve values: `{args.curve_values or 'automatic'}`\n")
        handle.write(f"- CRTA scaling: `{args.apply_crta}` with tau={args.tau_s:g} s\n")
        handle.write(f"- Magnetic field for Hallrho: `{args.field_t:g}` T\n")
        handle.write("- `rho` is computed by inverting the full sigma tensor. Without CRTA it is `rho*tau`; with CRTA it is absolute `rho`.\n")
        handle.write("- `Hallrho` is computed as `RH*B` from the Hall tensor and the magnetic field above.\n")
        handle.write(f"- Output files: {len(outputs)}\n\n")
        handle.write("## How To Choose Values\n\n")
        handle.write("- Use `--quantities default`, `--quantities all`, or a comma list such as `S,sigma,rho,PF,RH,Hallrho`.\n")
        handle.write("- Use `--components default`, `--components all`, or a comma list such as `scalar,xx,yy,zz`.\n")
        handle.write("- Use `--axes T`, `--axes Ef`, or `--axes both`.\n")
        handle.write("- With `--axes T`, `--curve-values` means Ef values in Ry; with `--axes Ef`, it means temperatures in K.\n")
        handle.write("- `--curve-values all` uses the full grid as candidates but still respects `--max-curves`; set `--max-curves 0` only if you really want every curve.\n")
        handle.write("- Use `--apply-crta --tau-s 1e-14` when you want absolute sigma/kappae/PF/rho from a constant relaxation time.\n")
        handle.write("- Use `--custom 'Savg_xy=(Sxx+Syy)/2'` for a manual derived scalar from tensor components.\n")
        handle.write("\n## Curve Values Used In Each Plot\n\n")
        if not plot_curve_records:
            handle.write("- none\n")
        for record in plot_curve_records:
            handle.write(
                f"### {record['quantity']} {record['component']} vs {record['axis_label']}\n\n"
            )
            handle.write(f"- CSV: `{record['csv_path']}`\n")
            handle.write(f"- Curve variable: `{record['curve_variable']}`\n")
            handle.write(f"- Number of curves: `{len(record['curve_values'])}`\n")
            values = ", ".join(record["curve_values"])
            handle.write(f"- Curve values: `{values}`\n\n")


def safe_formula_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip())
    if not cleaned:
        raise ValueError("Custom formula name is empty")
    if cleaned[0].isdigit():
        cleaned = "q_" + cleaned
    return cleaned


def formula_namespace(data: TraceData, tau_s: float) -> dict[str, np.ndarray | float]:
    namespace: dict[str, np.ndarray | float] = {
        "tau": tau_s,
        "T": data.temperatures[:, None],
        "Ef": data.ef_values[None, :],
        "np": np,
    }
    for quantity in data.quantities.values():
        if quantity.rank == 0:
            namespace[quantity.name] = quantity.values
            continue
        if quantity.rank == 2:
            namespace[f"{quantity.name}scalar"] = component_values(quantity, "scalar")
            for component in RANK2_COMPONENTS:
                values = component_values(quantity, component)
                namespace[f"{quantity.name}{component}"] = values
                namespace[f"{quantity.name}_{component}"] = values
        elif quantity.rank == 3:
            namespace[f"{quantity.name}scalar"] = component_values(quantity, "scalar")
            for component in RANK3_COMPONENTS:
                values = component_values(quantity, component)
                namespace[f"{quantity.name}{component}"] = values
                namespace[f"{quantity.name}_{component}"] = values
    return namespace


def add_custom_quantities(data: TraceData, expressions: list[str] | None, tau_s: float) -> list[str]:
    if not expressions:
        return []
    added: list[str] = []
    allowed_builtins: dict[str, object] = {"abs": abs, "min": min, "max": max}
    for idx, expression in enumerate(expressions, 1):
        if "=" in expression:
            raw_name, raw_expr = expression.split("=", 1)
        else:
            raw_name, raw_expr = f"custom_{idx}", expression
        name = safe_formula_name(raw_name)
        namespace = formula_namespace(data, tau_s)
        expr = raw_expr.replace("{", "(").replace("}", ")")
        try:
            result = eval(expr, {"__builtins__": allowed_builtins}, namespace)
        except NameError as exc:
            raise ValueError(
                f"Custom expression '{expression}' references an unavailable variable. "
                "Include the source quantity in --quantities, for example --quantities S."
            ) from exc
        values = np.asarray(result, dtype=float)
        if values.shape != (len(data.temperatures), len(data.ef_values)):
            try:
                values = np.broadcast_to(values, (len(data.temperatures), len(data.ef_values))).astype(float)
            except ValueError as exc:
                raise ValueError(
                    f"Custom expression '{expression}' produced shape {values.shape}, expected "
                    f"{(len(data.temperatures), len(data.ef_values))}"
                ) from exc
        data.quantities[name] = QuantityData(name, 0, values, f"Custom formula: {raw_expr.strip()}")
        added.append(name)
    return added


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot BoltzTraP2 Onsager/transport quantities from an existing non-doping .trace file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 scripts/plot_onsager_interactive.py --trace /path/case.trace\n"
            "  python3 scripts/plot_onsager_interactive.py --trace /path/case.trace --interactive\n"
            "  python3 scripts/plot_onsager_interactive.py --trace /path/case.trace --quantities S,sigma,rho --components scalar,xx,xy --axes T --curve-values 0.0143564,0.02\n"
            "  python3 scripts/plot_onsager_interactive.py --trace /path/case.trace --quantities S --components scalar --custom 'Savg_xy=(Sxx+Syy)/2'\n"
            "  python3 scripts/plot_onsager_interactive.py --trace /path/case.trace --quantities Hallrho --components xyz --field-t 1\n"
            "  python3 scripts/plot_onsager_interactive.py --trace /path/case.trace --apply-crta --tau-s 1e-14\n"
        ),
    )
    parser.add_argument(
        "--trace",
        default=".",
        help="Path to a non-doping .trace file, or a folder containing one. Default: current directory.",
    )
    parser.add_argument("--run-name", default="onsager_trace_plots", help="Subfolder name inside Transpot/.")
    parser.add_argument("--out-root", default=None, help="Output root. Default: <trace-folder>/Transpot/<run-name>.")
    parser.add_argument("--quantities", default="default", help="default, all, or comma list: cv,n,DOS,sigma,rho,S,kappae,L,PF,RH,Hallrho,chi.")
    parser.add_argument("--components", default="default", help="default, all, or comma list such as scalar,xx,yy,zz.")
    parser.add_argument("--axes", default="both", help="T, Ef, or both.")
    parser.add_argument("--curve-values", default=None, help="Comma values. For --axes T these are Ef[Ry]; for --axes Ef these are T[K]. Use all for full-grid candidates; --max-curves still limits unless 0.")
    parser.add_argument("--subsample", type=int, default=2, help="Curve subsampling step when --curve-values is blank.")
    parser.add_argument("--max-curves", type=int, default=40, help="Maximum curves per combined plot. Use 0 for no limit.")
    parser.add_argument("--formats", default="pdf,png,svg", help="Comma-separated figure formats.")
    parser.add_argument("--apply-crta", action="store_true", help="Apply constant tau to sigma/kappae/PF and convert rho*tau to rho.")
    parser.add_argument("--tau-s", type=float, default=1e-14, help="Constant relaxation time in seconds for CRTA scaling.")
    parser.add_argument("--field-t", type=float, default=1.0, help="Magnetic field in tesla for Hallrho=RH*B.")
    parser.add_argument("--interactive", action="store_true", help="Prompt for quantities/components/axes/CRTA choices.")
    parser.add_argument(
        "--custom",
        action="append",
        default=None,
        help="Manual derived scalar, repeatable. Example: --custom 'Savg_xy=(Sxx+Syy)/2'.",
    )
    parser.add_argument(
        "--only-custom",
        action="store_true",
        help="After loading source quantities, write plots only for --custom formula outputs.",
    )
    parser.add_argument("--custom-note", default=None, help="Optional text copied into the report for manual derived quantities.")
    return parser.parse_args()


def main() -> int:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
    args = parse_args()
    prompt_if_needed(args, force=len(sys.argv) == 1)
    trace_path = infer_trace_path(args.trace)
    quantities = parse_quantity_list(args.quantities)
    axes = parse_axes(args.axes)
    selection = parse_float_selection(args.curve_values)
    formats = [fmt.strip().lower() for fmt in args.formats.split(",") if fmt.strip()]
    if args.max_curves < 0:
        raise ValueError("--max-curves must be >= 0")
    out_root = Path(args.out_root).expanduser().resolve() if args.out_root else trace_path.parent / "Transpot" / args.run_name
    out_root.mkdir(parents=True, exist_ok=True)

    data = load_trace_data(trace_path, quantities, apply_crta=args.apply_crta, tau_s=args.tau_s, field_t=args.field_t)
    custom_quantities = add_custom_quantities(data, args.custom, args.tau_s)
    quantities = custom_quantities if args.only_custom and custom_quantities else [*quantities, *custom_quantities]
    outputs: list[Path] = []
    plot_curve_records: list[dict[str, object]] = []
    for quantity_name in quantities:
        quantity = data.quantities[quantity_name]
        components = parse_components(args.components, quantity.rank)
        for component in components:
            values = component_values(quantity, component)
            if not np.isfinite(values).any():
                continue
            for axis in axes:
                csv_x_name, x_label, curves = build_curves(
                    data,
                    quantity,
                    component,
                    axis,
                    selection,
                    args.subsample,
                    args.max_curves,
                )
                if not curves:
                    continue
                stem = f"{quantity.name}_{component}_vs_{axis}"
                csv_path = out_root / "csv" / f"{safe_name(stem)}.csv"
                save_curve_csv(csv_path, csv_x_name, curves)
                outputs.append(csv_path)
                plot_curve_records.append(
                    {
                        "quantity": quantity.name,
                        "component": component,
                        "axis": axis,
                        "axis_label": "Temperature" if axis == "T" else "Ef",
                        "curve_variable": "Ef_Ry" if axis == "T" else "temperature_K",
                        "curve_values": [label for label, _, _ in curves],
                        "csv_path": str(csv_path.relative_to(out_root)),
                    }
                )
                fig_base = out_root / "by_quantity" / quantity.name / component / f"vs_{axis}" / safe_name(stem)
                title = f"{quantity.name} {component} vs {'Temperature' if axis == 'T' else 'Ef'}"
                plot_curves(fig_base, x_label, quantity.label, title, curves, formats)
                outputs.extend(fig_base.with_suffix(f".{fmt}") for fmt in formats)

    report_path = out_root / "onsager_plot_report.md"
    write_report(report_path, data, args, outputs, quantities, plot_curve_records)
    if args.custom_note:
        with report_path.open("a", encoding="utf-8") as handle:
            handle.write("\n## Custom Note\n\n")
            handle.write(args.custom_note.strip() + "\n")
    print(f"Trace: {trace_path}")
    print(f"Output: {out_root}")
    print(f"Quantities: {', '.join(quantities)}")
    print(f"Files written: {len(outputs) + 1}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
