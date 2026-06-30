#!/usr/bin/env python3
"""Dashboard and snapshot plots for VASP relaxation cell evolution."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


COMMON_STEP_DIRS = {
    "relax": "01_relax",
    "relax_full": "01_relax_full",
    "vc_relax": "vc-relax",
}
STRESS_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "zx")
CELL_LENGTH_PANELS = (("a", "a length"), ("b", "b length"), ("c", "c length"))
CELL_ANGLE_PANELS = (("alpha", "alpha angle"), ("beta", "beta angle"), ("gamma", "gamma angle"))
ELEMENT_COLORS = {
    "Te": "#2477b3",
    "Zr": "#c23b22",
    "O": "#d62728",
    "S": "#ffbf00",
    "Se": "#2ca02c",
    "H": "#bdbdbd",
    "C": "#444444",
    "N": "#3f51b5",
}


@dataclass
class PoscarData:
    comment: str
    elements: list[str]
    counts: list[int]
    lattice: np.ndarray
    frac_positions: np.ndarray

    @property
    def symbols(self) -> list[str]:
        symbols: list[str] = []
        for element, count in zip(self.elements, self.counts):
            symbols.extend([element] * count)
        return symbols

    @property
    def cart_positions(self) -> np.ndarray:
        return self.frac_positions @ self.lattice


@dataclass
class CellRecord:
    step_name: str
    loop: int
    a: float
    b: float
    c: float
    alpha: float
    beta: float
    gamma: float
    volume: float
    energy: float | None
    max_force: float | None
    rms_force: float | None
    stress_kb: dict[str, float | None]


@dataclass
class ParsedStep:
    step_name: str
    folder: Path
    records: list[CellRecord]
    latest_lattice: np.ndarray | None
    latest_positions: np.ndarray | None
    latest_symbols: list[str]
    running: bool
    finished: bool
    status_text: str


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VASP relaxation cell dashboard")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Calculation or workflow root")
    parser.add_argument(
        "--folder",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Folder to parse. Repeatable. Use NAME=PATH or PATH. Paths are relative to --root unless absolute.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for CSV and PNG snapshots")
    parser.add_argument("--refresh", type=int, default=30, help="Dashboard refresh interval in seconds")
    parser.add_argument("--snapshot", action="store_true", help="Write CSV/PNG snapshots and exit")
    return parser.parse_args(argv)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def parse_poscar(path: Path) -> PoscarData | None:
    text = read_text(path)
    if not text.strip():
        return None

    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if len(lines) < 8:
        return None

    try:
        comment = lines[0]
        scale = float(lines[1].split()[0])
        lattice = np.array([[float(x) for x in lines[i].split()[:3]] for i in range(2, 5)], dtype=float)
    except (ValueError, IndexError):
        return None

    lattice *= scale
    idx = 5
    first_species_line = lines[idx].split()
    if all(re.fullmatch(r"\d+", token) for token in first_species_line):
        elements = [f"X{i + 1}" for i in range(len(first_species_line))]
        counts = [int(x) for x in first_species_line]
        idx += 1
    else:
        elements = first_species_line
        try:
            counts = [int(x) for x in lines[idx + 1].split()]
        except (ValueError, IndexError):
            return None
        idx += 2

    if idx < len(lines) and lines[idx].lower().startswith("s"):
        idx += 1
    if idx >= len(lines):
        return None
    coord_mode = lines[idx].strip().lower()
    idx += 1

    natoms = sum(counts)
    coords: list[list[float]] = []
    for line in lines[idx : idx + natoms]:
        parts = line.split()
        if len(parts) < 3:
            return None
        try:
            coords.append([float(x) for x in parts[:3]])
        except ValueError:
            return None
    if len(coords) != natoms:
        return None

    arr = np.array(coords, dtype=float)
    if coord_mode.startswith("c") or coord_mode.startswith("k"):
        frac = arr @ np.linalg.inv(lattice)
    else:
        frac = arr
    return PoscarData(comment=comment, elements=elements, counts=counts, lattice=lattice, frac_positions=frac % 1.0)


def lattice_parameters(lattice: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
    a_vec, b_vec, c_vec = lattice
    a = float(np.linalg.norm(a_vec))
    b = float(np.linalg.norm(b_vec))
    c = float(np.linalg.norm(c_vec))

    def angle(u: np.ndarray, v: np.ndarray) -> float:
        denom = float(np.linalg.norm(u) * np.linalg.norm(v))
        if denom == 0:
            return float("nan")
        val = float(np.dot(u, v) / denom)
        return math.degrees(math.acos(max(-1.0, min(1.0, val))))

    alpha = angle(b_vec, c_vec)
    beta = angle(a_vec, c_vec)
    gamma = angle(a_vec, b_vec)
    volume = float(abs(np.linalg.det(lattice)))
    return a, b, c, alpha, beta, gamma, volume


def parse_lattice_after(lines: list[str], idx: int) -> np.ndarray | None:
    rows: list[list[float]] = []
    for offset in range(1, 4):
        if idx + offset >= len(lines):
            return None
        parts = lines[idx + offset].split()
        if len(parts) < 3:
            return None
        try:
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
        except ValueError:
            return None
    return np.array(rows, dtype=float)


def parse_positions_after(lines: list[str], idx: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    positions: list[list[float]] = []
    forces: list[list[float]] = []
    started = False
    for line in lines[idx + 1 :]:
        stripped = line.strip()
        if not stripped:
            if started:
                break
            continue
        if stripped.startswith("-"):
            if started:
                break
            continue
        parts = stripped.split()
        if len(parts) < 6:
            if started:
                break
            continue
        try:
            vals = [float(x) for x in parts[:6]]
        except ValueError:
            if started:
                break
            continue
        started = True
        positions.append(vals[:3])
        forces.append(vals[3:6])
    if not positions:
        return None, None
    return np.array(positions, dtype=float), np.array(forces, dtype=float)


def parse_stress_kb_line(line: str) -> dict[str, float] | None:
    parts = line.split()
    if len(parts) < 8 or parts[0] != "in" or parts[1] != "kB":
        return None
    try:
        values = [float(value) for value in parts[2:8]]
    except ValueError:
        return None
    return dict(zip(STRESS_COMPONENTS, values))


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        pass
    ps = subprocess.run(["ps", "-p", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return ps.returncode == 0


def background_pid(folder: Path) -> int | None:
    text = read_text(folder / ".dft_background_pid").strip()
    if not text:
        return None
    try:
        pid = int(text.split()[0])
    except (ValueError, IndexError):
        return None
    return pid if process_alive(pid) else None


def parse_step(step_name: str, folder: Path) -> ParsedStep:
    poscar = parse_poscar(folder / "POSCAR") or parse_poscar(folder / "CONTCAR")
    outcar_text = read_text(folder / "OUTCAR")
    lines = outcar_text.splitlines()

    records: list[CellRecord] = []
    latest_lattice = poscar.lattice.copy() if poscar else None
    latest_positions = poscar.cart_positions.copy() if poscar else None
    latest_symbols = poscar.symbols if poscar else []
    pending_lattice = latest_lattice.copy() if latest_lattice is not None else None
    pending_positions: np.ndarray | None = latest_positions.copy() if latest_positions is not None else None
    pending_forces: np.ndarray | None = None
    pending_stress_kb: dict[str, float | None] = {component: None for component in STRESS_COMPONENTS}

    for idx, line in enumerate(lines):
        if "direct lattice vectors" in line:
            parsed = parse_lattice_after(lines, idx)
            if parsed is not None:
                pending_lattice = parsed
                latest_lattice = parsed
        elif "POSITION" in line and "TOTAL-FORCE" in line:
            positions, forces = parse_positions_after(lines, idx)
            if positions is not None:
                pending_positions = positions
                pending_forces = forces
                latest_positions = positions
        elif line.strip().startswith("in kB"):
            parsed_stress = parse_stress_kb_line(line.strip())
            if parsed_stress is not None:
                pending_stress_kb = {component: parsed_stress.get(component) for component in STRESS_COMPONENTS}
        elif "free  energy   TOTEN" in line:
            match = re.search(r"TOTEN\s*=\s*([-+0-9.Ee]+)", line)
            if not match or pending_lattice is None:
                continue
            energy = float(match.group(1))
            a, b, c, alpha, beta, gamma, volume = lattice_parameters(pending_lattice)
            max_force = None
            rms_force = None
            if pending_forces is not None and len(pending_forces):
                norms = np.linalg.norm(pending_forces, axis=1)
                max_force = float(np.max(norms))
                rms_force = float(np.sqrt(np.mean(norms**2)))
            records.append(
                CellRecord(
                    step_name=step_name,
                    loop=len(records) + 1,
                    a=a,
                    b=b,
                    c=c,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                    volume=volume,
                    energy=energy,
                    max_force=max_force,
                    rms_force=rms_force,
                    stress_kb=pending_stress_kb.copy(),
                )
            )

    if latest_lattice is None and (folder / "CONTCAR").exists():
        contcar = parse_poscar(folder / "CONTCAR")
        if contcar:
            latest_lattice = contcar.lattice
            latest_positions = contcar.cart_positions
            latest_symbols = contcar.symbols

    finished = "Voluntary context switches" in outcar_text
    pid = background_pid(folder)
    recently_updated = False
    try:
        recently_updated = (time.time() - (folder / "OUTCAR").stat().st_mtime) < 600
    except OSError:
        recently_updated = False

    if pid:
        status = f"running PID {pid}"
    elif recently_updated and not finished:
        status = "active output"
    elif finished:
        status = "finished"
    elif outcar_text:
        status = "started/not running"
    else:
        status = "not started"

    return ParsedStep(
        step_name=step_name,
        folder=folder,
        records=records,
        latest_lattice=latest_lattice,
        latest_positions=latest_positions,
        latest_symbols=latest_symbols,
        running=pid is not None or (recently_updated and not finished),
        finished=finished,
        status_text=status,
    )


def parse_folder_spec(root: Path, spec: str) -> tuple[str, Path]:
    if "=" in spec:
        name, path_text = spec.split("=", 1)
        name = name.strip()
        path = Path(path_text.strip())
    else:
        path = Path(spec.strip())
        name = path.name or "calculation"
    if not path.is_absolute():
        path = root / path
    return name, path


def detect_steps(root: Path, specs: list[str]) -> list[tuple[str, Path]]:
    if specs:
        return [parse_folder_spec(root, spec) for spec in specs]

    if (root / "OUTCAR").exists() or (root / "POSCAR").exists() or (root / "CONTCAR").exists():
        return [(root.name or "calculation", root)]

    found: list[tuple[str, Path]] = []
    for name, dirname in COMMON_STEP_DIRS.items():
        folder = root / dirname
        if folder.exists() and folder.is_dir():
            found.append((name, folder))
    if found:
        return found

    return [("calculation", root)]


def output_dir(root: Path, requested: Path | None) -> Path:
    out_dir = requested if requested is not None else root / "relax_dashboard"
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def write_csv(out_dir: Path, parsed_steps: Iterable[ParsedStep]) -> Path:
    csv_path = out_dir / "relax_cell_evolution.csv"
    fieldnames = [
        "step",
        "folder",
        "loop",
        "a_A",
        "b_A",
        "c_A",
        "alpha_deg",
        "beta_deg",
        "gamma_deg",
        "volume_A3",
        "energy_eV",
        "max_force_eV_A",
        "rms_force_eV_A",
        *[f"stress_{component}_kB" for component in STRESS_COMPONENTS],
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for parsed in parsed_steps:
            for rec in parsed.records:
                writer.writerow(
                    {
                        "step": rec.step_name,
                        "folder": str(parsed.folder),
                        "loop": rec.loop,
                        "a_A": rec.a,
                        "b_A": rec.b,
                        "c_A": rec.c,
                        "alpha_deg": rec.alpha,
                        "beta_deg": rec.beta,
                        "gamma_deg": rec.gamma,
                        "volume_A3": rec.volume,
                        "energy_eV": "" if rec.energy is None else rec.energy,
                        "max_force_eV_A": "" if rec.max_force is None else rec.max_force,
                        "rms_force_eV_A": "" if rec.rms_force is None else rec.rms_force,
                        **{
                            f"stress_{component}_kB": "" if rec.stress_kb.get(component) is None else rec.stress_kb[component]
                            for component in STRESS_COMPONENTS
                        },
                    }
                )
    return csv_path


def padded_axis_range(values: Iterable[object]) -> list[float] | None:
    clean: list[float] = []
    for value in values:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            clean.append(number)
    if not clean:
        return None

    low = min(clean)
    high = max(clean)
    span = high - low
    center = 0.5 * (low + high)
    if span == 0:
        pad = max(abs(center) * 1e-4, 1e-4)
    else:
        pad = max(span * 0.15, abs(center) * 1e-6, 1e-6)
    return [low - pad, high + pad]


def write_static_png(root: Path, out_dir: Path, parsed_steps: Iterable[ParsedStep]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    png_path = out_dir / "relax_cell_evolution.png"
    parsed_list = list(parsed_steps)
    fig, axes = plt.subplots(4, 3, figsize=(16, 13), constrained_layout=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])

    for idx, parsed in enumerate(parsed_list):
        if not parsed.records:
            continue
        x = [rec.loop for rec in parsed.records]
        color = colors[idx % len(colors)] if colors else None

        for col, (label, title) in enumerate(CELL_LENGTH_PANELS):
            axes[0, col].plot(x, [getattr(rec, label) for rec in parsed.records], marker="o", label=parsed.step_name, color=color)
            axes[0, col].set_title(title)
            axes[0, col].set_ylabel("Length (Angstrom)")
        for col, (label, title) in enumerate(CELL_ANGLE_PANELS):
            axes[1, col].plot(x, [getattr(rec, label) for rec in parsed.records], marker="o", label=parsed.step_name, color=color)
            axes[1, col].set_title(title)
            axes[1, col].set_ylabel("Angle (degree)")

        axes[2, 0].plot(x, [rec.volume for rec in parsed.records], marker="o", label=parsed.step_name, color=color)
        axes[2, 1].plot(x, [rec.energy for rec in parsed.records], marker="o", label=parsed.step_name, color=color)
        axes[2, 2].plot(x, [rec.max_force for rec in parsed.records], marker="o", label=f"{parsed.step_name} max", color=color)
        axes[2, 2].plot(x, [rec.rms_force for rec in parsed.records], marker="s", label=f"{parsed.step_name} RMS", color=color, alpha=0.75)
        for component, marker in zip(("xx", "yy", "zz"), ("o", "s", "^")):
            values = [rec.stress_kb.get(component) for rec in parsed.records]
            if any(value is not None for value in values):
                axes[3, 0].plot(x, values, marker=marker, label=f"{parsed.step_name} {component}", color=color, alpha=0.9)
        for component, marker in zip(("xy", "yz", "zx"), ("o", "s", "^")):
            values = [rec.stress_kb.get(component) for rec in parsed.records]
            if any(value is not None for value in values):
                axes[3, 1].plot(x, values, marker=marker, label=f"{parsed.step_name} {component}", color=color, alpha=0.9)

    axes[2, 0].set_title("volume")
    axes[2, 0].set_ylabel("Volume (Angstrom^3)")
    axes[2, 1].set_title("energy")
    axes[2, 1].set_ylabel("TOTEN (eV)")
    axes[2, 2].set_title("force")
    axes[2, 2].set_ylabel("Force (eV/Angstrom)")
    axes[3, 0].set_title("normal stress")
    axes[3, 0].set_ylabel("Normal stress (kB)")
    axes[3, 1].set_title("shear stress")
    axes[3, 1].set_ylabel("Shear stress (kB)")
    axes[3, 2].axis("off")

    for ax in axes.flat:
        if not ax.axison:
            continue
        ax.set_xlabel("Ionic loop")
        ax.grid(True, alpha=0.3)
        lines = ax.get_lines()
        if lines:
            y_range = padded_axis_range(value for line in lines for value in line.get_ydata())
            if y_range is not None:
                ax.set_ylim(y_range)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.legend(fontsize=8)
    fig.suptitle(f"VASP relaxation cell evolution: {root.name}")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return png_path


def collect(steps: list[tuple[str, Path]]) -> list[ParsedStep]:
    return [parse_step(name, folder) for name, folder in steps]


def cell_edges(lattice: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    origin = np.array([0.0, 0.0, 0.0])
    a_vec, b_vec, c_vec = lattice
    points = [origin, a_vec, b_vec, c_vec, a_vec + b_vec, a_vec + c_vec, b_vec + c_vec, a_vec + b_vec + c_vec]
    edge_pairs = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7)]
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for i, j in edge_pairs:
        xs.extend([points[i][0], points[j][0], None])
        ys.extend([points[i][1], points[j][1], None])
        zs.extend([points[i][2], points[j][2], None])
    return xs, ys, zs


def run_streamlit(args: argparse.Namespace) -> None:
    import pandas as pd
    import plotly.graph_objects as go
    import streamlit as st

    root = args.root.resolve()
    steps = detect_steps(root, args.folder)
    out_dir = output_dir(root, args.output_dir)

    st.set_page_config(page_title="VASP Relax Dashboard", layout="wide")
    st.title("VASP Relaxation Cell Dashboard")
    st.caption(str(root))

    parsed_steps = collect(steps)
    csv_path = write_csv(out_dir, parsed_steps)
    png_path = write_static_png(root, out_dir, parsed_steps)

    columns = st.columns(max(1, len(parsed_steps)))
    for col, parsed in zip(columns, parsed_steps):
        with col:
            st.metric(parsed.step_name, parsed.status_text, f"{len(parsed.records)} loops")
            st.caption(str(parsed.folder))

    rows = []
    for parsed in parsed_steps:
        for rec in parsed.records:
            rows.append(
                {
                    "step": rec.step_name,
                    "loop": rec.loop,
                    "a": rec.a,
                    "b": rec.b,
                    "c": rec.c,
                    "alpha": rec.alpha,
                    "beta": rec.beta,
                    "gamma": rec.gamma,
                    "volume": rec.volume,
                    "energy": rec.energy,
                    "max_force": rec.max_force,
                    "rms_force": rec.rms_force,
                    **{f"stress_{component}": rec.stress_kb.get(component) for component in STRESS_COMPONENTS},
                }
            )
    df = pd.DataFrame(rows)

    def scalar_history_figure(column: str, title: str, y_title: str, height: int = 245) -> go.Figure:
        fig = go.Figure()
        values: list[float] = []
        for step in df["step"].unique():
            sub = df[df["step"] == step]
            if column not in sub or sub[column].isna().all():
                continue
            values.extend(float(value) for value in sub[column].dropna())
            fig.add_trace(go.Scatter(x=sub["loop"], y=sub[column], mode="lines+markers", name=step))
        y_range = padded_axis_range(values)
        fig.update_layout(
            height=height,
            title=title,
            xaxis_title="Ionic loop",
            yaxis_title=y_title,
            margin=dict(l=40, r=18, t=48, b=42),
            showlegend=len(df["step"].unique()) > 1,
        )
        if y_range is not None:
            fig.update_yaxes(range=y_range, tickformat=".6f")
        return fig

    left, right = st.columns([2, 1])
    with left:
        if df.empty:
            st.info("Waiting for a completed ionic loop in OUTCAR.")
        else:
            st.subheader("Cell lengths")
            length_cols = st.columns(3)
            for col, (label, title) in zip(length_cols, CELL_LENGTH_PANELS):
                with col:
                    st.plotly_chart(scalar_history_figure(label, title, "Angstrom"), width="stretch")

            st.subheader("Cell angles")
            angle_cols = st.columns(3)
            for col, (label, title) in zip(angle_cols, CELL_ANGLE_PANELS):
                with col:
                    st.plotly_chart(scalar_history_figure(label, title, "degree"), width="stretch")

            fig_ev = go.Figure()
            for step in df["step"].unique():
                sub = df[df["step"] == step]
                fig_ev.add_trace(go.Scatter(x=sub["loop"], y=sub["volume"], mode="lines+markers", name=f"{step} volume", yaxis="y1"))
                fig_ev.add_trace(go.Scatter(x=sub["loop"], y=sub["energy"], mode="lines+markers", name=f"{step} energy", yaxis="y2"))
            fig_ev.update_layout(
                height=360,
                xaxis_title="Ionic loop",
                yaxis=dict(title="Volume (Angstrom^3)"),
                yaxis2=dict(title="TOTEN (eV)", overlaying="y", side="right"),
            )
            st.plotly_chart(fig_ev, width="stretch")

            fig_force = go.Figure()
            for step in df["step"].unique():
                sub = df[df["step"] == step]
                fig_force.add_trace(go.Scatter(x=sub["loop"], y=sub["max_force"], mode="lines+markers", name=f"{step} max force"))
                fig_force.add_trace(go.Scatter(x=sub["loop"], y=sub["rms_force"], mode="lines+markers", name=f"{step} RMS force"))
            fig_force.update_layout(height=320, xaxis_title="Ionic loop", yaxis_title="Force (eV/Angstrom)")
            st.plotly_chart(fig_force, width="stretch")

            fig_stress = go.Figure()
            for step in df["step"].unique():
                sub = df[df["step"] == step]
                for component in STRESS_COMPONENTS:
                    column = f"stress_{component}"
                    if column not in sub or sub[column].isna().all():
                        continue
                    fig_stress.add_trace(
                        go.Scatter(
                            x=sub["loop"],
                            y=sub[column],
                            mode="lines+markers",
                            name=f"{step} {component}",
                            line=dict(dash="solid" if component in ("xx", "yy", "zz") else "dash"),
                        )
                    )
            if fig_stress.data:
                fig_stress.update_layout(height=360, xaxis_title="Ionic loop", yaxis_title="Stress (kB)")
                st.plotly_chart(fig_stress, width="stretch")

    with right:
        choice_names = [parsed.step_name for parsed in parsed_steps]
        if not choice_names:
            st.info("No folders selected.")
        else:
            default_choice = next((parsed.step_name for parsed in reversed(parsed_steps) if parsed.records), choice_names[0])
            selected = st.selectbox("Structure source", choice_names, index=choice_names.index(default_choice))
            selected_step = next(parsed for parsed in parsed_steps if parsed.step_name == selected)
            if selected_step.latest_lattice is None or selected_step.latest_positions is None:
                st.info("No structure available yet.")
            else:
                fig3d = go.Figure()
                xs, ys, zs = cell_edges(selected_step.latest_lattice)
                fig3d.add_trace(
                    go.Scatter3d(
                        x=xs,
                        y=ys,
                        z=zs,
                        mode="lines",
                        line=dict(color="#444444", width=5),
                        name="cell",
                    )
                )
                positions = selected_step.latest_positions
                for element in sorted(set(selected_step.latest_symbols)):
                    idx = [i for i, symbol in enumerate(selected_step.latest_symbols) if symbol == element and i < len(positions)]
                    if not idx:
                        continue
                    pts = positions[idx]
                    fig3d.add_trace(
                        go.Scatter3d(
                            x=pts[:, 0],
                            y=pts[:, 1],
                            z=pts[:, 2],
                            mode="markers",
                            marker=dict(size=7, color=ELEMENT_COLORS.get(element, "#777777"), opacity=0.85),
                            name=element,
                        )
                    )
                fig3d.update_layout(
                    height=560,
                    scene=dict(
                        xaxis_title="x (Angstrom)",
                        yaxis_title="y (Angstrom)",
                        zaxis_title="z (Angstrom)",
                        aspectmode="data",
                    ),
                    margin=dict(l=0, r=0, t=30, b=0),
                )
                st.plotly_chart(fig3d, width="stretch")

        st.write("Files")
        st.code(str(csv_path))
        st.code(str(png_path))
        st.write(f"Last refresh: {time.strftime('%F %T')}")
        st.write(f"Refresh interval: {args.refresh} s")

    time.sleep(max(5, args.refresh))
    st.rerun()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    root = args.root.resolve()
    steps = detect_steps(root, args.folder)
    out_dir = output_dir(root, args.output_dir)
    parsed_steps = collect(steps)
    csv_path = write_csv(out_dir, parsed_steps)
    png_path = write_static_png(root, out_dir, parsed_steps)
    if args.snapshot:
        print(f"Wrote {csv_path}")
        print(f"Wrote {png_path}")
        for parsed in parsed_steps:
            print(f"{parsed.step_name}: {parsed.status_text}, loops={len(parsed.records)}, folder={parsed.folder}")
        return 0
    run_streamlit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
