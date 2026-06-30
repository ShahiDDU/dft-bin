#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import csv
import math
import operator
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

DEFAULT_FORMATS = ("pdf", "png", "svg")
DEFAULT_OUTPUT_ROOT_NAME = "Transpot"
TRACE_COLUMNS = ("Ef_Ry", "T_K", "N_e_uc", "DOS", "S", "sigma", "RH", "kappae", "cv", "chi")
AXES = "xyz"
TENSOR_COMPONENTS_2 = tuple(a + b for b in AXES for a in AXES)
DISPLAY_COMPONENTS_2 = tuple(a + b for a in AXES for b in AXES)
TENSOR_COMPONENTS_3 = tuple(a + b + c for c in AXES for b in AXES for a in AXES)
DEFAULT_QUANTITIES = ("DOS", "S", "sigma", "RH", "kappae", "PF", "cv", "chi")
DEFAULT_SIGNED_DOPING_GRIDS = {
    2: "-1e18,1e18",
    4: "-1e17,-1e18,1e17,1e18",
    6: "-1e16,-1e17,-1e18,1e16,1e17,1e18",
    8: "-1e18,-1e17,-1e16,-1e15,1e15,1e16,1e17,1e18",
    10: "-1e20,-1e19,-1e18,-1e17,-1e16,1e16,1e17,1e18,1e19,1e20",
}


@dataclass(frozen=True)
class QuantitySpec:
    name: str
    label: str
    scale: float
    evaluator: Callable[[dict[str, float]], float]
    expression: str = ""


def parse_numeric_table(path: Path, min_columns: int) -> list[list[float]]:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cols = stripped.split()
            if len(cols) < min_columns:
                continue
            rows.append([float(item) for item in cols])
    return rows


def infer_related_path(trace_path: Path, suffix: str) -> Path:
    name = trace_path.name
    if name.endswith(".dope.trace"):
        return trace_path.with_name(name[: -len(".dope.trace")] + suffix)
    if name.endswith(".trace"):
        return trace_path.with_name(name[: -len(".trace")] + suffix)
    return trace_path.with_suffix(suffix)


def parse_trace(trace_path: Path) -> list[dict[str, float]]:
    rows = []
    for values in parse_numeric_table(trace_path, len(TRACE_COLUMNS)):
        rows.append({key: values[index] for index, key in enumerate(TRACE_COLUMNS)})
    if not rows:
        raise ValueError(f"no numeric rows found in {trace_path}")
    return rows


def attach_condtens(rows: list[dict[str, float]], condtens_path: Path | None) -> None:
    if condtens_path is None or not condtens_path.is_file():
        return
    tensor_rows = parse_numeric_table(condtens_path, 30)
    if len(tensor_rows) != len(rows):
        raise ValueError(
            f"{condtens_path} contains {len(tensor_rows)} rows, but trace contains {len(rows)} rows"
        )
    for row, values in zip(rows, tensor_rows):
        offset = 3
        for prefix in ("sigma", "S", "kappae"):
            for component in TENSOR_COMPONENTS_2:
                row[f"{prefix}{component}"] = values[offset]
                offset += 1


def attach_halltens(rows: list[dict[str, float]], halltens_path: Path | None) -> None:
    if halltens_path is None or not halltens_path.is_file():
        return
    tensor_rows = parse_numeric_table(halltens_path, 30)
    if len(tensor_rows) != len(rows):
        raise ValueError(
            f"{halltens_path} contains {len(tensor_rows)} rows, but trace contains {len(rows)} rows"
        )
    for row, values in zip(rows, tensor_rows):
        for component, value in zip(TENSOR_COMPONENTS_3, values[3:30]):
            row[f"RH{component}"] = value


def attach_tau(rows: list[dict[str, float]], tau_s: float) -> None:
    for row in rows:
        row["tau"] = tau_s


def attach_field(rows: list[dict[str, float]], field_t: float) -> None:
    for row in rows:
        row["B"] = field_t
        row["field_T"] = field_t


def attach_resistivity(rows: list[dict[str, float]]) -> None:
    required = [f"sigma{component}" for component in DISPLAY_COMPONENTS_2]
    if not all(key in rows[0] for key in required):
        return
    for row in rows:
        sigma = np.array(
            [[row[f"sigma{a}{b}"] for b in AXES] for a in AXES],
            dtype=float,
        )
        try:
            rho_tau = np.linalg.inv(sigma)
        except np.linalg.LinAlgError:
            rho_tau = np.linalg.pinv(sigma)
        for i, a in enumerate(AXES):
            for j, b in enumerate(AXES):
                row[f"rho{a}{b}_tau"] = float(rho_tau[i, j])
        row["rhoavg_tau"] = float(np.trace(rho_tau) / 3.0)


def attach_hall_resistivity(rows: list[dict[str, float]]) -> None:
    if "field_T" not in rows[0]:
        return
    for row in rows:
        field_t = row["field_T"]
        for component in TENSOR_COMPONENTS_3:
            key = f"RH{component}"
            if key in row:
                row[f"hallrho{component}"] = row[key] * field_t
        if "RHxyz" in row:
            row["hallrhoxy"] = row["RHxyz"] * field_t
        if "RHyzx" in row:
            row["hallrhoyz"] = row["RHyzx"] * field_t
        if "RHzxy" in row:
            row["hallrhozx"] = row["RHzxy"] * field_t
        if all(f"RH{comp}" in row for comp in ("xyz", "yzx", "zxy")):
            row["hallrhoavg"] = (
                row["RHxyz"] + row["RHyzx"] + row["RHzxy"]
            ) * field_t / 3.0


def block_count(rows: list[dict[str, float]]) -> tuple[int, int]:
    temperatures = sorted({row["T_K"] for row in rows})
    if not temperatures:
        raise ValueError("no temperature values found")
    ntemps = len(temperatures)
    if len(rows) % ntemps != 0:
        raise ValueError(
            f"row count {len(rows)} is not divisible by number of temperatures {ntemps}"
        )
    return len(rows) // ntemps, ntemps


def expand_numeric_grid(text: str) -> list[float]:
    values: list[float] = []
    for item in re.split(r"[\s,]+", text.strip()):
        if not item:
            continue
        values.append(float(item))
    if not values:
        raise ValueError("doping label grid is empty")
    return values


def close_float(left: float, right: float) -> bool:
    scale = max(1.0, abs(left), abs(right))
    return abs(left - right) <= 1e-8 * scale


def choose_matching_dopings(labels: list[float], selection: str) -> list[float]:
    text = selection.strip()
    if not text or text.lower() == "all":
        return list(labels)
    requested = expand_numeric_grid(text)
    if any(value < 0 for value in requested):
        chosen = [
            label
            for label in labels
            if any(close_float(label, value) for value in requested)
        ]
    else:
        chosen = [
            label
            for label in labels
            if any(close_float(abs(label), abs(value)) for value in requested)
        ]
    if not chosen:
        raise ValueError(
            f"combined doping selection `{selection}` did not match any labels from "
            f"`{','.join(f'{value:.6g}' for value in labels)}`"
        )
    return chosen


def assign_doping_blocks(rows: list[dict[str, float]], doping_labels_cm3: list[float]) -> None:
    nblocks, ntemps = block_count(rows)
    if len(doping_labels_cm3) != nblocks:
        raise ValueError(
            f"trace has {nblocks} doping blocks, but {len(doping_labels_cm3)} labels were provided"
        )
    index = 0
    for doping in doping_labels_cm3:
        block = rows[index : index + ntemps]
        index += ntemps
        branch = "hole" if doping > 0 else "electron"
        for row in block:
            row["requested_doping_cm3"] = doping
            row["abs_doping_cm3"] = abs(doping)
            row["branch_sign"] = 1.0 if doping > 0 else -1.0
            row["branch"] = branch


def available_quantity_names(rows: list[dict[str, float]]) -> list[str]:
    keys = rows[0].keys()
    names = list(DEFAULT_QUANTITIES)
    names.extend(["N", "absN"])
    names.extend(key for key in keys if re.match(r"^(S|sigma|kappae)(xx|xy|xz|yx|yy|yz|zx|zy|zz)$", key))
    names.extend(key for key in keys if re.match(r"^RH[xyz]{3}$", key))
    names.extend(f"rho{component}" for component in DISPLAY_COMPONENTS_2 if f"rho{component}_tau" in keys)
    names.extend(key for key in keys if re.match(r"^hallrho[xyz]{3}$", key))
    for prefix in ("S", "sigma", "kappae"):
        if all(f"{prefix}{comp}" in keys for comp in ("xx", "yy", "zz")):
            names.append(f"{prefix}avg")
    if "rhoavg_tau" in keys:
        names.append("rhoavg")
    if all(f"RH{comp}" in keys for comp in ("xyz", "yzx", "zxy")):
        names.append("RHavg")
    for alias in ("hallrhoxy", "hallrhoyz", "hallrhozx", "hallrhoavg"):
        if alias in keys:
            names.append(alias)
    if all(key in keys for key in ("sigmaxx", "sigmayy", "sigmazz", "Sxx", "Syy", "Szz")):
        names.extend(("PFxx", "PFyy", "PFzz", "PFavg"))
    return sorted(dict.fromkeys(names))


def quantity_spec(name: str, *, apply_crta: bool = False, tau_s: float = 1.0) -> QuantitySpec:
    if name == "N":
        return QuantitySpec("N", "carrier count [e/uc]", 1.0, lambda row: row["N_e_uc"])
    if name == "absN":
        return QuantitySpec("absN", "|carrier count| [e/uc]", 1.0, lambda row: abs(row["N_e_uc"]))
    tau_scale = tau_s if apply_crta else 1.0
    labels = {
        "DOS": ("DOS [1/(Ha*uc)]", 1.0),
        "S": ("S [uV/K]", 1e6),
        "sigma": (
            "sigma [1/(ohm*m)]" if apply_crta else "sigma/tau [1/(ohm*m*s)]",
            tau_scale,
        ),
        "RH": ("RH [m^3/C]", 1.0),
        "kappae": (
            "kappae [W/(m*K)]" if apply_crta else "kappae/tau [W/(m*K*s)]",
            tau_scale,
        ),
        "PF": (
            "PF [W/(m*K^2)]" if apply_crta else "PF/tau [W/(m*K^2*s)]",
            tau_scale,
        ),
        "cv": ("cv [J/(mol*K)]", 1.0),
        "chi": ("chi [m^3/mol]", 1.0),
    }
    if name in labels:
        label, scale = labels[name]
        if name == "PF":
            return QuantitySpec(name, label, scale, lambda row: row["sigma"] * row["S"] ** 2)
        return QuantitySpec(name, label, scale, lambda row, key=name: row[key])
    match = re.match(r"^(S|sigma|kappae)(avg)$", name)
    if match:
        prefix = match.group(1)
        base = quantity_spec(prefix, apply_crta=apply_crta, tau_s=tau_s)
        return QuantitySpec(
            name,
            base.label.replace(prefix, f"{prefix} avg"),
            base.scale,
            lambda row, p=prefix: (row[f"{p}xx"] + row[f"{p}yy"] + row[f"{p}zz"]) / 3.0,
        )
    if name == "PFavg":
        base = quantity_spec("PF", apply_crta=apply_crta, tau_s=tau_s)
        return QuantitySpec(
            name,
            base.label.replace("PF", "PF avg"),
            base.scale,
            lambda row: (
                row["sigmaxx"] * row["Sxx"] ** 2
                + row["sigmayy"] * row["Syy"] ** 2
                + row["sigmazz"] * row["Szz"] ** 2
            )
            / 3.0,
        )
    if name == "RHavg":
        return QuantitySpec(
            name,
            "RH avg [m^3/C]",
            1.0,
            lambda row: (row["RHxyz"] + row["RHyzx"] + row["RHzxy"]) / 3.0,
        )
    rho_scale = (1.0 / tau_s) if apply_crta else 1.0
    rho_unit = "[ohm*m]" if apply_crta else "*tau [ohm*m*s]"
    if name == "rhoavg":
        return QuantitySpec(
            name,
            f"rho avg {rho_unit}",
            rho_scale,
            lambda row: row["rhoavg_tau"],
        )
    if re.match(r"^rho(xx|xy|xz|yx|yy|yz|zx|zy|zz)$", name):
        component = name[len("rho") :]
        return QuantitySpec(
            name,
            f"rho {component} {rho_unit}",
            rho_scale,
            lambda row, key=f"{name}_tau": row[key],
        )
    if name == "hallrhoavg":
        return QuantitySpec(
            name,
            "Hall rho avg [ohm*m]",
            1.0,
            lambda row: row["hallrhoavg"],
        )
    if name in {"hallrhoxy", "hallrhoyz", "hallrhozx"}:
        component = name[len("hallrho") :]
        return QuantitySpec(
            name,
            f"Hall rho {component} [ohm*m]",
            1.0,
            lambda row, key=name: row[key],
        )
    if re.match(r"^hallrho[xyz]{3}$", name):
        component = name[len("hallrho") :]
        return QuantitySpec(
            name,
            f"Hall rho {component[:2]} for B_{component[2]} [ohm*m]",
            1.0,
            lambda row, key=name: row[key],
        )
    if re.match(r"^(S|sigma|kappae)(xx|xy|xz|yx|yy|yz|zx|zy|zz)$", name):
        prefix = re.match(r"^(S|sigma|kappae)", name).group(1)  # type: ignore[union-attr]
        base = quantity_spec(prefix, apply_crta=apply_crta, tau_s=tau_s)
        component = name[len(prefix) :]
        return QuantitySpec(
            name,
            base.label.replace(prefix, f"{prefix} {component}"),
            base.scale,
            lambda row, key=name: row[key],
        )
    if re.match(r"^PF(xx|yy|zz)$", name):
        component = name[len("PF") :]
        base = quantity_spec("PF", apply_crta=apply_crta, tau_s=tau_s)
        return QuantitySpec(
            name,
            base.label.replace("PF", f"PF {component}"),
            base.scale,
            lambda row, c=component: row[f"sigma{c}"] * row[f"S{c}"] ** 2,
        )
    if re.match(r"^RH[xyz]{3}$", name):
        return QuantitySpec(name, f"{name} [m^3/C]", 1.0, lambda row, key=name: row[key])
    raise ValueError(f"unknown quantity: {name}")


SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
SAFE_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
SAFE_FUNCS = {
    "abs": abs,
    "sqrt": math.sqrt,
    "log10": math.log10,
    "log": math.log,
    "exp": math.exp,
}


def eval_ast(node: ast.AST, row: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return eval_ast(node.body, row)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in row:
            raise ValueError(f"unknown variable in formula: {node.id}")
        return float(row[node.id])
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_BINOPS:
        return SAFE_BINOPS[type(node.op)](eval_ast(node.left, row), eval_ast(node.right, row))
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_UNARYOPS:
        return SAFE_UNARYOPS[type(node.op)](eval_ast(node.operand, row))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCS:
        args = [eval_ast(arg, row) for arg in node.args]
        return float(SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"unsupported formula syntax: {ast.dump(node)}")


def sanitize_name(text: str) -> str:
    text = text.strip().replace("{", "(").replace("}", ")")
    text = re.sub(r"[^A-Za-z0-9_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:80] or "custom"


def custom_quantity_spec(raw: str, index: int) -> QuantitySpec:
    if "=" in raw:
        name, expr = raw.split("=", 1)
        name = sanitize_name(name)
    else:
        expr = raw
        name = f"custom_{index}_{sanitize_name(expr)}"
    expr = expr.strip().replace("{", "(").replace("}", ")")
    tree = ast.parse(expr, mode="eval")
    return QuantitySpec(
        name=name,
        label=f"{name} [{expr}]",
        scale=1.0,
        evaluator=lambda row, parsed=tree: eval_ast(parsed, row),
        expression=expr,
    )


def prompt(text: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{text}{suffix}: ").strip()
    return value or default


def default_run_name(trace_path: Path) -> str:
    stem = trace_path.name
    for suffix in (".dope.trace", ".trace"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stem}_doping_plots_{stamp}"


def discover_trace_files(base: Path) -> list[Path]:
    if base.is_file():
        return [base]
    return sorted(base.glob("*.dope.trace")) + sorted(base.glob("*.trace"))


def choose_trace_interactive(default_dir: Path) -> Path:
    traces = discover_trace_files(default_dir)
    if traces:
        print("Available trace files:")
        for index, path in enumerate(traces, start=1):
            print(f"  {index}. {path}")
        selection = prompt("Select trace number or enter path", "1")
        if selection.isdigit() and 1 <= int(selection) <= len(traces):
            return traces[int(selection) - 1].resolve()
        return Path(selection).expanduser().resolve()
    return Path(prompt("Path to .dope.trace file")).expanduser().resolve()


def select_quantities_interactive(rows: list[dict[str, float]]) -> tuple[list[str], list[QuantitySpec]]:
    names = available_quantity_names(rows)
    print("Available quantities/components:")
    for index in range(0, len(names), 8):
        print("  " + ", ".join(names[index : index + 8]))
    default = ",".join(DEFAULT_QUANTITIES)
    selected_text = prompt("Quantities to plot (`all` or comma-separated)", default)
    if selected_text.strip().lower() == "all":
        selected = names
    else:
        selected = [item.strip() for item in selected_text.split(",") if item.strip()]
    custom_text = prompt(
        "Custom formulas, comma-separated `name=expr` entries; `tau` is available; blank for none",
        "",
    )
    custom_specs: list[QuantitySpec] = []
    if custom_text:
        for index, item in enumerate(split_custom_formulas(custom_text), start=1):
            custom_specs.append(custom_quantity_spec(item, index))
    return selected, custom_specs


def split_custom_formulas(text: str) -> list[str]:
    # Formula lists are comma-separated, but parentheses may contain commas in functions.
    parts: list[str] = []
    depth = 0
    start = 0
    normalized = text.replace("{", "(").replace("}", ")")
    for index, char in enumerate(normalized):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(normalized[start:index].strip())
            start = index + 1
    parts.append(normalized[start:].strip())
    return [part for part in parts if part]


def make_quantity_specs(
    selected: list[str],
    custom_specs: list[QuantitySpec],
    *,
    apply_crta: bool,
    tau_s: float,
) -> list[QuantitySpec]:
    specs = [quantity_spec(name, apply_crta=apply_crta, tau_s=tau_s) for name in selected]
    specs.extend(custom_specs)
    seen: set[str] = set()
    unique: list[QuantitySpec] = []
    for spec in specs:
        if spec.name in seen:
            continue
        seen.add(spec.name)
        unique.append(spec)
    return unique


def export_quantity_csv(rows: list[dict[str, float]], spec: QuantitySpec, output_dir: Path) -> Path:
    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / f"{spec.name}_vs_T.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "branch",
                "requested_doping_cm3",
                "temperature_K",
                "carrier_count_e_per_uc",
                f"{spec.name}_raw",
                f"{spec.name}_plotted",
            ]
        )
        for row in rows:
            raw_value = spec.evaluator(row)
            writer.writerow(
                [
                    row["branch"],
                    row["requested_doping_cm3"],
                    row["T_K"],
                    row["N_e_uc"],
                    raw_value,
                    raw_value * spec.scale,
                ]
            )
    return csv_path


def grouped_rows(rows: list[dict[str, float]], *, branch: str | None = None) -> dict[float, list[dict[str, float]]]:
    grouped: dict[float, list[dict[str, float]]] = {}
    for row in rows:
        if branch is not None and row["branch"] != branch:
            continue
        grouped.setdefault(row["requested_doping_cm3"], []).append(row)
    for key in grouped:
        grouped[key].sort(key=lambda item: item["T_K"])
    return dict(sorted(grouped.items(), key=lambda item: (item[0] > 0, abs(item[0]))))


def filter_rows_by_doping(rows: list[dict[str, float]], selected_dopings: list[float]) -> list[dict[str, float]]:
    return [
        row
        for row in rows
        if any(close_float(row["requested_doping_cm3"], doping) for doping in selected_dopings)
    ]


def plot_group(
    *,
    rows_by_doping: dict[float, list[dict[str, float]]],
    spec: QuantitySpec,
    output_dir: Path,
    family: str,
    formats: tuple[str, ...],
    title_suffix: str,
) -> list[Path]:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    family_dir = output_dir / "by_quantity" / spec.name / family
    family_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    if not rows_by_doping:
        return saved
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for doping, block in rows_by_doping.items():
        branch = "hole" if doping > 0 else "electron"
        linestyle = "-" if branch == "hole" else "--"
        ax.plot(
            [row["T_K"] for row in block],
            [spec.evaluator(row) * spec.scale for row in block],
            linewidth=1.6,
            linestyle=linestyle,
            label=f"{branch} {abs(doping):.1e} cm^-3",
        )
    ax.set_xlabel("Temperature [K]")
    ax.set_ylabel(spec.label)
    ax.set_title(f"{spec.name} vs temperature ({title_suffix})")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    stem = family_dir / f"{spec.name}_vs_T_{family}"
    for ext in formats:
        target = stem.with_suffix(f".{ext}")
        fig.savefig(target, dpi=300)
        saved.append(target)
    plt.close(fig)
    return saved


def doping_slug(doping: float) -> str:
    value = f"{abs(doping):.1e}".replace(".0e", "e").replace("+", "")
    return value.replace("-", "m")


def plot_individuals(
    *,
    rows_by_doping: dict[float, list[dict[str, float]]],
    spec: QuantitySpec,
    output_dir: Path,
    formats: tuple[str, ...],
) -> list[Path]:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    family_dir = output_dir / "by_quantity" / spec.name / "individual"
    family_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for doping, block in rows_by_doping.items():
        branch = "hole" if doping > 0 else "electron"
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        ax.plot(
            [row["T_K"] for row in block],
            [spec.evaluator(row) * spec.scale for row in block],
            linewidth=1.8,
        )
        ax.set_xlabel("Temperature [K]")
        ax.set_ylabel(spec.label)
        ax.set_title(f"{spec.name} vs temperature ({branch}, {abs(doping):.1e} cm^-3)")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        stem = family_dir / f"{spec.name}_vs_T_{branch}_{doping_slug(doping)}"
        for ext in formats:
            target = stem.with_suffix(f".{ext}")
            fig.savefig(target, dpi=300)
            saved.append(target)
        plt.close(fig)
    return saved


def write_report(
    *,
    output_dir: Path,
    trace_path: Path,
    condtens_path: Path | None,
    halltens_path: Path | None,
    doping_labels: list[float],
    specs: list[QuantitySpec],
    saved_paths: list[Path],
    ntemps: int,
    apply_crta: bool,
    tau_s: float,
    field_t: float,
    combined_dopings: list[float],
) -> Path:
    report = output_dir / "doping_plot_report.md"
    lines = [
        "# Doping-Only Plot Report",
        "",
        f"- created: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- working directory: `{Path.cwd()}`",
        f"- command: `{' '.join(sys.argv)}`",
        f"- trace file: `{trace_path}`",
        f"- output directory: `{output_dir}`",
        f"- condtens file: `{condtens_path if condtens_path and condtens_path.exists() else 'not used'}`",
        f"- halltens file: `{halltens_path if halltens_path and halltens_path.exists() else 'not used'}`",
        f"- temperature points per doping block: `{ntemps}`",
        f"- signed doping labels [cm^-3]: `{','.join(f'{value:.6g}' for value in doping_labels)}`",
        f"- quantities: `{','.join(spec.name for spec in specs)}`",
        f"- combined-plot doping labels [cm^-3]: `{','.join(f'{value:.6g}' for value in combined_dopings)}`",
        f"- CRTA scaling applied to built-in tau-dependent quantities: `{'yes' if apply_crta else 'no'}`",
        f"- constant relaxation time tau [s]: `{tau_s:.12g}`",
        f"- magnetic field for Hall resistivity B [T]: `{field_t:.12g}`",
        "- `rho*` quantities are computed from the inverse of the full conductivity tensor. Without CRTA they are `rho*tau`; with CRTA they are absolute resistivity.",
        "- `hallrho*` quantities are computed as `RH*B` using the Hall tensor and the field above.",
        "",
        "No WIEN2k or BoltzTraP2 calculation was run; this script only parsed existing doping output files.",
        "",
        "## Custom Formulas",
        "",
    ]
    custom = [spec for spec in specs if spec.expression]
    if custom:
        for spec in custom:
            lines.append(f"- `{spec.name}` = `{spec.expression}`")
    else:
        lines.append("- none")
    lines.extend(["", "## Figure Files", ""])
    for path in sorted(saved_paths):
        lines.append(f"- `{path.relative_to(output_dir)}`")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive plotting-only tool for BoltzTraP2 .dope.trace outputs.",
        epilog=(
            "Selection examples:\n"
            "  --quantities all\n"
            "  --quantities S,sigma,PF,Sxx,Syy,Savg,RHxyz,rhoxx,rhoxy,hallrhoxy\n"
            "  --custom 'Sxy_avg=(Sxx+Syy)/2'\n"
            "  --custom 'rho_aniso=rhoxx_tau/rhoyy_tau'\n"
            "  --combined-dopings all\n"
            "  --combined-dopings 1e17,1e18      (matches both electron and hole +/- values)\n"
            "  --combined-dopings -1e18,1e18     (exact signed labels only)\n"
            "  --apply-crta --tau-s 1e-14\n"
            "Default output path is <trace-folder>/Transpot/<run-name>/ unless --output-dir is supplied."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--trace", help="Path to an existing .dope.trace file")
    parser.add_argument("--condtens", default="", help="Optional .dope.condtens path")
    parser.add_argument("--halltens", default="", help="Optional .dope.halltens path")
    parser.add_argument(
        "--output-root",
        default="",
        help="Parent folder for generated run subfolders. Defaults to <trace-folder>/Transpot.",
    )
    parser.add_argument(
        "--run-name",
        default="",
        help="Subfolder name under --output-root. Defaults to <case>_doping_plots_YYYYMMDD_HHMMSS.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Exact output directory override. If set, --output-root and --run-name are ignored.",
    )
    parser.add_argument("--doping-labels", default="", help="Signed labels in cm^-3, comma-separated")
    parser.add_argument(
        "--combined-dopings",
        default="all",
        help=(
            "Doping labels to include in combined plots. Use `all`, unsigned values "
            "like `1e17,1e18` to include both signs, or signed values like `-1e18,1e18`."
        ),
    )
    parser.add_argument("--quantities", default="", help="Comma-separated quantities or `all`")
    parser.add_argument(
        "--custom",
        action="append",
        default=[],
        help="Custom formula, e.g. 'Sxy_avg=(Sxx+Syy)/2' or 'sigma_xy_crta=tau*(sigmaxx+sigmayy)/2'. Can be repeated.",
    )
    parser.add_argument(
        "--apply-crta",
        action="store_true",
        help="Multiply built-in tau-dependent quantities by constant relaxation time tau.",
    )
    parser.add_argument(
        "--tau-s",
        type=float,
        default=1e-14,
        help="Constant relaxation time in seconds for --apply-crta and absolute rho; also available as formula variable `tau`.",
    )
    parser.add_argument(
        "--field-t",
        type=float,
        default=1.0,
        help="Magnetic field in tesla for Hall resistivity hallrho=RH*B.",
    )
    parser.add_argument("--formats", default=",".join(DEFAULT_FORMATS), help="Figure formats")
    parser.add_argument("--interactive", action="store_true", help="Force interactive prompts")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    interactive = args.interactive or not args.trace
    trace_path = Path(args.trace).expanduser().resolve() if args.trace else choose_trace_interactive(Path.cwd())
    if not trace_path.is_file():
        raise SystemExit(f"trace file not found: {trace_path}")

    rows = parse_trace(trace_path)
    nblocks, ntemps = block_count(rows)

    default_condtens = infer_related_path(trace_path, ".dope.condtens")
    default_halltens = infer_related_path(trace_path, ".dope.halltens")
    if interactive:
        condtens_text = prompt("Path to .dope.condtens for tensor components; blank to auto/skip", str(default_condtens) if default_condtens.exists() else "")
        halltens_text = prompt("Path to .dope.halltens for Hall tensor components; blank to auto/skip", str(default_halltens) if default_halltens.exists() else "")
    else:
        condtens_text = args.condtens or (str(default_condtens) if default_condtens.exists() else "")
        halltens_text = args.halltens or (str(default_halltens) if default_halltens.exists() else "")
    condtens_path = Path(condtens_text).expanduser().resolve() if condtens_text else None
    halltens_path = Path(halltens_text).expanduser().resolve() if halltens_text else None
    attach_condtens(rows, condtens_path)
    attach_halltens(rows, halltens_path)

    default_grid = DEFAULT_SIGNED_DOPING_GRIDS.get(nblocks, "")
    if interactive:
        print(f"Detected {len(rows)} rows = {nblocks} doping blocks x {ntemps} temperatures.")
        labels_text = prompt("Signed doping labels in cm^-3, in file block order", default_grid)
    else:
        labels_text = args.doping_labels or default_grid
    if not labels_text:
        raise SystemExit(
            f"could not infer labels for {nblocks} doping blocks; pass --doping-labels"
        )
    doping_labels = expand_numeric_grid(labels_text)
    assign_doping_blocks(rows, doping_labels)

    if interactive:
        print(
            "Combined plots can include all doping labels, an unsigned subset "
            "(example `1e17,1e18` means both electron and hole), or exact signed "
            "labels (example `-1e18,1e18`)."
        )
        combined_text = prompt("Doping labels to include in combined plots", args.combined_dopings)
    else:
        combined_text = args.combined_dopings
    combined_dopings = choose_matching_dopings(doping_labels, combined_text)
    combined_rows = filter_rows_by_doping(rows, combined_dopings)

    if interactive:
        apply_text = prompt(
            "Apply CRTA tau scaling to built-in sigma/kappae/PF quantities? (y/n)",
            "n",
        ).lower()
        apply_crta = apply_text in {"y", "yes", "true", "1"}
        tau_text = prompt("Constant relaxation time tau [s]", f"{args.tau_s:.6g}")
        tau_s = float(tau_text)
        field_text = prompt("Magnetic field B [T] for Hall resistivity hallrho=RH*B", f"{args.field_t:.6g}")
        field_t = float(field_text)
    else:
        apply_crta = bool(args.apply_crta)
        tau_s = float(args.tau_s)
        field_t = float(args.field_t)
    attach_tau(rows, tau_s)
    attach_field(rows, field_t)
    attach_resistivity(rows)
    attach_hall_resistivity(rows)

    if interactive:
        selected, custom_specs = select_quantities_interactive(rows)
    else:
        available = available_quantity_names(rows)
        if args.quantities.strip().lower() == "all":
            selected = available
        else:
            selected = [item.strip() for item in (args.quantities or ",".join(DEFAULT_QUANTITIES)).split(",") if item.strip()]
        custom_specs = []
        for index, formula in enumerate(args.custom, start=1):
            custom_specs.append(custom_quantity_spec(formula, index))
    unknown = [name for name in selected if name not in available_quantity_names(rows)]
    if unknown:
        raise SystemExit(
            "unknown quantity/component(s): "
            + ", ".join(unknown)
            + "\nUse --quantities all or choose from available names shown in interactive mode."
        )
    specs = make_quantity_specs(
        selected,
        custom_specs,
        apply_crta=apply_crta,
        tau_s=tau_s,
    )

    formats = tuple(item.strip().lower() for item in args.formats.split(",") if item.strip())
    if interactive:
        default_root = trace_path.parent / DEFAULT_OUTPUT_ROOT_NAME
        output_override = prompt("Exact output directory override; blank uses Transpot/run-name", "")
        if output_override:
            output_text = output_override
        else:
            root_text = prompt("Output root folder", str(default_root))
            run_text = prompt("Run subfolder name", args.run_name or default_run_name(trace_path))
            output_text = str(Path(root_text).expanduser() / run_text)
    else:
        if args.output_dir:
            output_text = args.output_dir
        else:
            output_root = Path(args.output_root).expanduser() if args.output_root else trace_path.parent / DEFAULT_OUTPUT_ROOT_NAME
            output_text = str(output_root / (args.run_name or default_run_name(trace_path)))
    output_dir = Path(output_text).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for spec in specs:
        # Validate formulas and missing variables before making a partial plot set.
        for row in rows[:1]:
            spec.evaluator(row)
        export_quantity_csv(rows, spec, output_dir)
        all_groups = grouped_rows(rows)
        combined_groups = grouped_rows(combined_rows)
        saved.extend(
            plot_group(
                rows_by_doping=grouped_rows(combined_rows, branch="hole"),
                spec=spec,
                output_dir=output_dir,
                family="hole_combined",
                formats=formats,
                title_suffix="hole doping",
            )
        )
        saved.extend(
            plot_group(
                rows_by_doping=grouped_rows(combined_rows, branch="electron"),
                spec=spec,
                output_dir=output_dir,
                family="electron_combined",
                formats=formats,
                title_suffix="electron doping",
            )
        )
        saved.extend(
            plot_group(
                rows_by_doping=combined_groups,
                spec=spec,
                output_dir=output_dir,
                family="electron_hole_combined",
                formats=formats,
                title_suffix="electron and hole doping",
            )
        )
        saved.extend(
            plot_individuals(
                rows_by_doping=all_groups,
                spec=spec,
                output_dir=output_dir,
                formats=formats,
            )
        )

    report = write_report(
        output_dir=output_dir,
        trace_path=trace_path,
        condtens_path=condtens_path,
        halltens_path=halltens_path,
        doping_labels=doping_labels,
        specs=specs,
        saved_paths=saved,
        ntemps=ntemps,
        apply_crta=apply_crta,
        tau_s=tau_s,
        field_t=field_t,
        combined_dopings=combined_dopings,
    )
    print(f"Doping-only plots written to {output_dir}")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
