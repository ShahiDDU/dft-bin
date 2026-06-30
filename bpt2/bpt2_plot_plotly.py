#!/usr/bin/env python3
"""
bpt2_interactive_plotter.py

Interactive browser app for plotting BoltzTraP2 postprocessed .dat tables,
including common transport plots such as:
- Seebeck coefficient vs temperature
- conductivity/tau vs temperature
- electronic thermal conductivity/tau vs temperature
- power factor/tau vs temperature
- transport quantities vs chemical potential

Designed to work directly with the .dat files produced by
bpt2_transport_helper.py in the postprocessed/ folder, but it can also read
other whitespace-separated numeric tables with a commented header line of the
form:
    # col1 col2 col3 ...

Run locally with:
    pip install streamlit plotly pandas
    streamlit run bpt2_interactive_plotter.py

Typical workflow:
1. Generate/postprocess transport data with the helper.
2. Keep this plotter in the same folder as postprocessed/ or point it to that
   folder from the app.
3. Choose one or more files, select x/y columns, and adjust the plot style.

Notes:
- The app reads numeric columns only.
- Plotly already gives pan/zoom/select/save controls in the browser.
- For Seebeck-like columns, you can optionally convert V/K -> uV/K in one click.
"""
from __future__ import annotations

import fnmatch
import io
import math
import pathlib
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="BoltzTraP2 transport plotter", layout="wide")

HELPER_COLUMNS = {"__source_file__", "__source_path__", "__file_label__"}
SEPARATOR_ONLY = {"-", "=", "_"}
PLOT_TEMPLATES = [
    "plotly",
    "plotly_white",
    "plotly_dark",
    "ggplot2",
    "seaborn",
    "simple_white",
    "presentation",
]
MARKER_MODES = ["lines", "lines+markers", "markers"]
LINE_DASHES = ["solid", "dash", "dot", "dashdot"]

COLUMN_LABELS = {
    "T_K": "Temperature (K)",
    "mu_eV": "Chemical potential - Ef (eV)",
    "mu_like_eV": "Chemical potential-like energy (eV)",
    "mu_minus_Ef_raw": "Chemical potential - Ef (raw units)",
    "mu_like_raw": "Chemical potential-like energy (raw units)",
    "S_V_per_K": "Seebeck coefficient (V/K)",
    "sigma_over_tau_S_per_m_s": "Electrical conductivity / tau (S m^-1 s^-1)",
    "kappae_over_tau_W_per_m_K_s": "Electronic thermal conductivity / tau (W m^-1 K^-1 s^-1)",
    "power_factor_over_tau_W_per_m_K2_s": "Power factor / tau (W m^-1 K^-2 s^-1)",
    "RH_m3_per_C": "Hall coefficient (m^3/C)",
    "n_eff_cm3": "Effective carrier concentration (cm^-3)",
    "N_e_per_uc": "Carriers per unit cell",
    "DOS_at_mu": "DOS at chemical potential",
    "S_avg_diag": "Average diagonal Seebeck (V/K)",
    "sigma_avg_diag": "Average diagonal conductivity / tau",
    "kappae_avg_diag": "Average diagonal electronic thermal conductivity / tau",
    "PF_avg_diag": "Average diagonal power factor / tau",
    "Savg_vs_mu": "Average diagonal Seebeck (V/K)",
    "sigmaavg_vs_mu": "Average diagonal conductivity / tau",
    "kappaeavg_vs_mu": "Average diagonal electronic thermal conductivity / tau",
    "PFavg_vs_mu": "Average diagonal power factor / tau",
}

PRESETS = {
    "Custom": {"x_candidates": [], "y_candidates": []},
    "Seebeck vs temperature": {
        "x_candidates": ["T_K"],
        "y_candidates": ["S_V_per_K", "S_avg_diag"],
        "name_hint": "transport_vs_T",
    },
    "Conductivity vs temperature": {
        "x_candidates": ["T_K"],
        "y_candidates": ["sigma_over_tau_S_per_m_s", "sigma_avg_diag"],
        "name_hint": "transport_vs_T",
    },
    "Electronic thermal conductivity vs temperature": {
        "x_candidates": ["T_K"],
        "y_candidates": ["kappae_over_tau_W_per_m_K_s", "kappae_avg_diag"],
        "name_hint": "transport_vs_T",
    },
    "Power factor vs temperature": {
        "x_candidates": ["T_K"],
        "y_candidates": ["power_factor_over_tau_W_per_m_K2_s", "PF_avg_diag"],
        "name_hint": "transport_vs_T",
    },
    "Hall coefficient vs temperature": {
        "x_candidates": ["T_K"],
        "y_candidates": ["RH_m3_per_C"],
        "name_hint": "transport_vs_T",
    },
    "Carrier concentration vs temperature": {
        "x_candidates": ["T_K"],
        "y_candidates": ["n_eff_cm3", "N_e_per_uc"],
        "name_hint": "transport_vs_T",
    },
    "Seebeck vs chemical potential": {
        "x_candidates": ["mu_eV", "mu_like_eV"],
        "y_candidates": ["S_V_per_K", "Savg_vs_mu", "S_avg_diag"],
        "name_hint": "vs_mu",
    },
    "Conductivity vs chemical potential": {
        "x_candidates": ["mu_eV", "mu_like_eV"],
        "y_candidates": ["sigma_over_tau_S_per_m_s", "sigmaavg_vs_mu", "sigma_avg_diag"],
        "name_hint": "vs_mu",
    },
    "Electronic thermal conductivity vs chemical potential": {
        "x_candidates": ["mu_eV", "mu_like_eV"],
        "y_candidates": ["kappae_over_tau_W_per_m_K_s", "kappaeavg_vs_mu", "kappae_avg_diag"],
        "name_hint": "vs_mu",
    },
    "Power factor vs chemical potential": {
        "x_candidates": ["mu_eV", "mu_like_eV"],
        "y_candidates": ["power_factor_over_tau_W_per_m_K2_s", "PFavg_vs_mu", "PF_avg_diag"],
        "name_hint": "vs_mu",
    },
}


@dataclass
class LoadedTable:
    path: pathlib.Path
    df: pd.DataFrame
    comments: List[str]
    header: List[str]


# ---------------------------- parsing ---------------------------- #

def clean_token(token: str) -> str:
    return token.replace("D", "E").replace("d", "e")


def is_float_token(token: str) -> bool:
    try:
        float(clean_token(token))
        return True
    except Exception:
        return False


def parse_comment_header(comments: Sequence[str], ncols: int) -> List[str]:
    """Pick the most likely header line from comment lines."""
    for line in reversed(comments):
        tokens = line.split()
        if len(tokens) != ncols:
            continue
        if all(is_float_token(tok) for tok in tokens):
            continue
        if all("=" in tok for tok in tokens):
            continue
        return tokens
    return [f"col_{i + 1}" for i in range(ncols)]


def parse_numeric_table_from_text(text: str, source_name: str, source_path: str) -> LoadedTable:
    comments: List[str] = []
    numeric_rows: List[List[float]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if set(line) <= SEPARATOR_ONLY:
            continue
        if line.startswith("#"):
            comments.append(line[1:].strip())
            continue

        tokens = line.split()
        parsed: List[float] = []
        ok = True
        for tok in tokens:
            if not is_float_token(tok):
                ok = False
                break
            parsed.append(float(clean_token(tok)))
        if ok:
            numeric_rows.append(parsed)

    if not numeric_rows:
        raise ValueError(f"No numeric data rows found in {source_name}")

    ncols = len(numeric_rows[0])
    header = parse_comment_header(comments, ncols)
    if len(header) != ncols:
        header = [f"col_{i + 1}" for i in range(ncols)]

    df = pd.DataFrame(numeric_rows, columns=header)
    df["__source_file__"] = source_name
    df["__source_path__"] = source_path
    df["__file_label__"] = pathlib.Path(source_name).name

    return LoadedTable(path=pathlib.Path(source_path), df=df, comments=list(comments), header=header)


@st.cache_data(show_spinner=False)
def load_table_from_path(path_str: str, mtime: float) -> LoadedTable:
    path = pathlib.Path(path_str)
    text = path.read_text(encoding="utf-8", errors="ignore")
    return parse_numeric_table_from_text(text, path.name, str(path.resolve()))


# ---------------------------- file discovery ---------------------------- #

def scan_data_files(root: pathlib.Path, recursive: bool = True) -> List[pathlib.Path]:
    if recursive:
        paths = list(root.rglob("*.dat"))
    else:
        paths = list(root.glob("*.dat"))
    return sorted(p for p in paths if p.is_file())


def filter_paths(paths: Sequence[pathlib.Path], name_glob: str, contains_text: str) -> List[pathlib.Path]:
    filtered = []
    contains_text_l = contains_text.lower().strip()
    for path in paths:
        if name_glob and not fnmatch.fnmatch(path.name, name_glob):
            continue
        if contains_text_l and contains_text_l not in str(path).lower():
            continue
        filtered.append(path)
    return filtered


# ---------------------------- data helpers ---------------------------- #

def numeric_columns_from_tables(tables: Sequence[LoadedTable]) -> List[str]:
    cols = set()
    for table in tables:
        for col in table.df.columns:
            if col in HELPER_COLUMNS:
                continue
            if pd.api.types.is_numeric_dtype(table.df[col]):
                cols.add(col)
    return sorted(cols)


def common_numeric_columns(tables: Sequence[LoadedTable]) -> List[str]:
    if not tables:
        return []
    common: Optional[set[str]] = None
    for table in tables:
        local = {
            col
            for col in table.df.columns
            if col not in HELPER_COLUMNS and pd.api.types.is_numeric_dtype(table.df[col])
        }
        common = local if common is None else common.intersection(local)
    return sorted(common or set())


def pick_first_available(candidates: Sequence[str], available: Sequence[str]) -> Optional[str]:
    for cand in candidates:
        if cand in available:
            return cand
    return None


def pretty_column_name(name: str, seebeck_micro: bool = False) -> str:
    if seebeck_micro and is_seebeck_like(name):
        base = COLUMN_LABELS.get(name, name.replace("_", " "))
        return base.replace("(V/K)", "(uV/K)")
    return COLUMN_LABELS.get(name, name.replace("_", " "))


def sanitize_filename(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return name or "plot"


def is_seebeck_like(column_name: str) -> bool:
    name = column_name.lower()
    return (
        name == "s_v_per_k"
        or name.startswith("s_")
        or "seebeck" in name
        or name.startswith("savg")
        or name == "s_avg_diag"
    )


def format_group_value(value: object, round_digits: int) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if pd.isna(value):
            return "NaN"
        rounded = round(float(value), round_digits)
        return f"{rounded:.{max(0, min(round_digits, 10))}g}"
    return str(value)


def group_series_for_column(series: pd.Series, round_digits: int) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.map(lambda x: format_group_value(x, round_digits))
    return series.astype(str)


def apply_basic_transforms(
    series: pd.Series,
    column_name: str,
    seebeck_micro: bool,
    multiplier: float,
    absolute_value: bool,
) -> pd.Series:
    out = series.astype(float)
    if seebeck_micro and is_seebeck_like(column_name):
        out = out * 1.0e6
    if multiplier != 1.0:
        out = out * multiplier
    if absolute_value:
        out = out.abs()
    return out


def smart_default_glob(preset_name: str) -> str:
    if preset_name == "Custom":
        return "*.dat"
    hint = PRESETS.get(preset_name, {}).get("name_hint")
    if hint == "transport_vs_T":
        return "*transport_vs_T.dat"
    if hint == "vs_mu":
        return "*mu*.dat"
    return "*.dat"


# ---------------------------- plotting ---------------------------- #

def build_plot_and_export(
    tables: Sequence[LoadedTable],
    x_col: str,
    y_col: str,
    group_col: Optional[str],
    selected_group_values: Optional[Sequence[str]],
    group_round_digits: int,
    sort_x: bool,
    mode: str,
    dash_style: str,
    line_width: float,
    marker_size: float,
    opacity: float,
    seebeck_micro: bool,
    x_multiplier: float,
    y_multiplier: float,
    abs_y: bool,
    template: str,
    figure_width: int,
    figure_height: int,
    show_legend: bool,
    show_grid: bool,
    log_x: bool,
    log_y: bool,
    title: str,
    x_label_override: str,
    y_label_override: str,
    font_size: int,
) -> Tuple[go.Figure, pd.DataFrame, List[str], List[str]]:
    fig = go.Figure()
    export_frames: List[pd.DataFrame] = []
    skipped_missing: List[str] = []
    skipped_empty: List[str] = []

    for table in tables:
        df = table.df.copy()
        label = pathlib.Path(str(table.path)).name
        if x_col not in df.columns or y_col not in df.columns:
            skipped_missing.append(label)
            continue

        df = df[[c for c in df.columns if c in set(df.columns)]].copy()
        df = df.dropna(subset=[x_col, y_col])
        if df.empty:
            skipped_empty.append(label)
            continue

        df["__plot_x__"] = df[x_col].astype(float) * x_multiplier
        df["__plot_y__"] = apply_basic_transforms(df[y_col], y_col, seebeck_micro, y_multiplier, abs_y)
        trace_y_label = y_label_override.strip() or pretty_column_name(y_col, seebeck_micro=seebeck_micro)

        if group_col and group_col in df.columns and group_col not in {x_col, y_col}:
            df["__group__"] = group_series_for_column(df[group_col], group_round_digits)
            if selected_group_values:
                allowed = set(selected_group_values)
                df = df[df["__group__"].isin(allowed)]
            grouped_items = list(df.groupby("__group__", sort=True))
        else:
            grouped_items = [(None, df)]

        for group_name, group_df in grouped_items:
            working = group_df.dropna(subset=["__plot_x__", "__plot_y__"]).copy()
            if working.empty:
                continue
            if sort_x:
                working = working.sort_values("__plot_x__")

            trace_name_parts = [label]
            if group_name is not None:
                trace_name_parts.append(f"{group_col}={group_name}")
            trace_name = " | ".join(trace_name_parts)

            fig.add_trace(
                go.Scatter(
                    x=working["__plot_x__"],
                    y=working["__plot_y__"],
                    mode=mode,
                    line={"width": line_width, "dash": dash_style},
                    marker={"size": marker_size},
                    opacity=opacity,
                    name=trace_name,
                    hovertemplate=(
                        f"file=%{{customdata[0]}}<br>"
                        + (f"{group_col}=%{{customdata[1]}}<br>" if group_name is not None else "")
                        + f"{x_col}=%{{x:.6g}}<br>{y_col}=%{{y:.6g}}<extra></extra>"
                    ),
                    customdata=(
                        pd.DataFrame(
                            {
                                "file": [label] * len(working),
                                "group": ["" if group_name is None else str(group_name)] * len(working),
                            }
                        )
                    ),
                )
            )

            export_df = pd.DataFrame(
                {
                    "trace_name": trace_name,
                    "source_file": label,
                    "x_column": x_col,
                    "y_column": y_col,
                    "x": working["__plot_x__"].values,
                    "y": working["__plot_y__"].values,
                }
            )
            if group_name is not None:
                export_df["group_column"] = group_col
                export_df["group_value"] = group_name
            export_frames.append(export_df)

    x_label = x_label_override.strip() or pretty_column_name(x_col)
    y_label = y_label_override.strip() or pretty_column_name(y_col, seebeck_micro=seebeck_micro)
    final_title = title.strip() or f"{y_label} vs {x_label}"

    fig.update_layout(
        template=template,
        width=figure_width,
        height=figure_height,
        title=final_title,
        showlegend=show_legend,
        font={"size": font_size},
        legend={"orientation": "v", "itemsizing": "constant"},
        margin={"l": 50, "r": 30, "t": 70, "b": 50},
    )
    fig.update_xaxes(title=x_label, showgrid=show_grid, type="log" if log_x else "linear")
    fig.update_yaxes(title=y_label, showgrid=show_grid, type="log" if log_y else "linear")

    export_data = pd.concat(export_frames, ignore_index=True) if export_frames else pd.DataFrame()
    return fig, export_data, skipped_missing, skipped_empty


# ---------------------------- app ---------------------------- #

def main() -> None:
    st.title("BoltzTraP2 transport plotter")
    st.caption(
        "Plot Seebeck, conductivity, electronic thermal conductivity, power factor, Hall coefficient, "
        "and carrier concentration directly from the .dat files generated by the BoltzTraP2 helper."
    )

    if "name_glob" not in st.session_state:
        st.session_state["name_glob"] = "*.dat"

    with st.sidebar:
        st.header("Data source")
        data_root = st.text_input("Folder containing .dat files", value="postprocessed")
        recursive = st.checkbox("Search subfolders", value=True)
        preset_name = st.selectbox("Preset", list(PRESETS.keys()), index=1)

        if st.button("Use preset file filter"):
            st.session_state["name_glob"] = smart_default_glob(preset_name)

        name_glob = st.text_input("Filename glob", value=st.session_state.get("name_glob", "*.dat"))
        contains_text = st.text_input("Path contains text", value="")
        st.session_state["name_glob"] = name_glob

    root_path = pathlib.Path(data_root).expanduser()
    if not root_path.exists():
        st.error(f"Folder not found: {root_path}")
        st.stop()

    all_files = scan_data_files(root_path, recursive=recursive)
    visible_files = filter_paths(all_files, name_glob=name_glob, contains_text=contains_text)

    left, right = st.columns([1.5, 1])
    with left:
        st.subheader("Available data files")
        if not visible_files:
            st.warning("No .dat files matched the current filters.")
            st.stop()

        default_files: List[str] = []
        hint = PRESETS.get(preset_name, {}).get("name_hint")
        if hint:
            default_files = [str(p) for p in visible_files if hint.lower() in p.name.lower()][:8]
        if not default_files:
            default_files = [str(p) for p in visible_files[: min(8, len(visible_files))]]

        selected_files = st.multiselect(
            "Choose one or more files",
            options=[str(p) for p in visible_files],
            default=default_files,
            format_func=lambda s: str(pathlib.Path(s).relative_to(root_path)) if pathlib.Path(s).is_relative_to(root_path) else s,
        )
    with right:
        st.subheader("Scan summary")
        st.write(f"Root folder: `{root_path}`")
        st.write(f"Matched files: **{len(visible_files)}**")
        st.write(f"Selected files: **{len(selected_files)}**")

    if not selected_files:
        st.info("Select at least one file to continue.")
        st.stop()

    tables: List[LoadedTable] = []
    load_errors: List[str] = []
    for file_str in selected_files:
        path = pathlib.Path(file_str)
        try:
            tables.append(load_table_from_path(str(path.resolve()), path.stat().st_mtime))
        except Exception as exc:  # pragma: no cover - runtime UI path
            load_errors.append(f"{path.name}: {exc}")

    if load_errors:
        with st.expander("Files that could not be read"):
            for msg in load_errors:
                st.write("-", msg)

    if not tables:
        st.error("None of the selected files could be loaded.")
        st.stop()

    all_numeric = numeric_columns_from_tables(tables)
    common_numeric = common_numeric_columns(tables)

    preset = PRESETS.get(preset_name, PRESETS["Custom"])
    x_default = pick_first_available(preset.get("x_candidates", []), common_numeric or all_numeric)
    y_default = pick_first_available(preset.get("y_candidates", []), all_numeric)

    with st.sidebar:
        st.header("Columns")
        if not all_numeric:
            st.error("No numeric columns were found in the selected files.")
            st.stop()

        x_index = (common_numeric or all_numeric).index(x_default) if x_default in (common_numeric or all_numeric) else 0
        x_col = st.selectbox("X column", options=(common_numeric or all_numeric), index=x_index)

        y_default_list = [y_default] if y_default in all_numeric else []
        y_cols = st.multiselect("Y columns", options=all_numeric, default=y_default_list or all_numeric[:1])

        remaining_cols = [c for c in all_numeric if c not in {x_col, *y_cols}]
        group_options = ["<none>"] + remaining_cols
        group_col = st.selectbox("Split traces by column", options=group_options, index=0)
        group_col_value = None if group_col == "<none>" else group_col
        group_round_digits = st.slider("Grouping round digits", min_value=0, max_value=12, value=6)

        selected_group_values: Optional[List[str]] = None
        if group_col_value:
            candidate_groups = set()
            for table in tables:
                if group_col_value in table.df.columns:
                    candidate_groups.update(
                        group_series_for_column(table.df[group_col_value], group_round_digits).dropna().unique().tolist()
                    )
            candidate_groups_sorted = sorted(map(str, candidate_groups))
            if candidate_groups_sorted and len(candidate_groups_sorted) <= 60:
                selected_group_values = st.multiselect(
                    f"Keep only selected {group_col_value} values",
                    options=candidate_groups_sorted,
                    default=candidate_groups_sorted,
                )

        st.header("Data transforms")
        seebeck_micro = st.checkbox("Convert Seebeck-like columns to uV/K", value=True)
        abs_y = st.checkbox("Plot absolute value of Y", value=False)
        x_multiplier = st.number_input("X multiplier", value=1.0, format="%.6g")
        y_multiplier = st.number_input("Y multiplier", value=1.0, format="%.6g")
        sort_x = st.checkbox("Sort points by X before plotting", value=True)

        st.header("Appearance")
        mode = st.selectbox("Trace mode", options=MARKER_MODES, index=0)
        dash_style = st.selectbox("Line style", options=LINE_DASHES, index=0)
        line_width = st.slider("Line width", min_value=0.5, max_value=8.0, value=2.0, step=0.5)
        marker_size = st.slider("Marker size", min_value=2.0, max_value=20.0, value=7.0, step=1.0)
        opacity = st.slider("Opacity", min_value=0.1, max_value=1.0, value=1.0, step=0.05)
        template = st.selectbox("Template", options=PLOT_TEMPLATES, index=1)
        figure_width = st.slider("Figure width (px)", min_value=600, max_value=1800, value=1050, step=50)
        figure_height = st.slider("Figure height (px)", min_value=400, max_value=1200, value=650, step=25)
        font_size = st.slider("Font size", min_value=8, max_value=28, value=14)
        show_legend = st.checkbox("Show legend", value=True)
        show_grid = st.checkbox("Show grid", value=True)
        log_x = st.checkbox("Log scale on X", value=False)
        log_y = st.checkbox("Log scale on Y", value=False)

    if not y_cols:
        st.info("Choose at least one Y column.")
        st.stop()

    preview_tab, plot_tab, files_tab = st.tabs(["Data preview", "Plots", "Loaded files"])

    with preview_tab:
        st.subheader("First rows from the first selected table")
        first_df = tables[0].df.drop(columns=[c for c in HELPER_COLUMNS if c in tables[0].df.columns])
        st.dataframe(first_df.head(25), use_container_width=True)
        st.caption(f"Columns common to all selected files: {', '.join(common_numeric) if common_numeric else 'None'}")

    with files_tab:
        for table in tables:
            with st.expander(pathlib.Path(str(table.path)).name, expanded=False):
                st.write(f"Path: `{table.path}`")
                st.write(f"Rows: **{len(table.df)}**")
                st.write(f"Columns: {', '.join([c for c in table.df.columns if c not in HELPER_COLUMNS])}")
                if table.comments:
                    st.write("Comment/header lines:")
                    for line in table.comments[:20]:
                        st.code(f"# {line}")

    with plot_tab:
        separate_figures = st.checkbox("Draw one figure per Y column", value=True)

        if separate_figures:
            for y_col in y_cols:
                default_title = f"{pretty_column_name(y_col, seebeck_micro)} vs {pretty_column_name(x_col)}"
                with st.expander(f"Plot settings for {y_col}", expanded=True):
                    title = st.text_input(f"Title for {y_col}", value=default_title, key=f"title_{y_col}")
                    x_label_override = st.text_input(
                        f"X label for {y_col}",
                        value=pretty_column_name(x_col),
                        key=f"xlabel_{y_col}",
                    )
                    y_label_override = st.text_input(
                        f"Y label for {y_col}",
                        value=pretty_column_name(y_col, seebeck_micro),
                        key=f"ylabel_{y_col}",
                    )

                fig, export_df, skipped_missing, skipped_empty = build_plot_and_export(
                    tables=tables,
                    x_col=x_col,
                    y_col=y_col,
                    group_col=group_col_value,
                    selected_group_values=selected_group_values,
                    group_round_digits=group_round_digits,
                    sort_x=sort_x,
                    mode=mode,
                    dash_style=dash_style,
                    line_width=line_width,
                    marker_size=marker_size,
                    opacity=opacity,
                    seebeck_micro=seebeck_micro,
                    x_multiplier=x_multiplier,
                    y_multiplier=y_multiplier,
                    abs_y=abs_y,
                    template=template,
                    figure_width=figure_width,
                    figure_height=figure_height,
                    show_legend=show_legend,
                    show_grid=show_grid,
                    log_x=log_x,
                    log_y=log_y,
                    title=title,
                    x_label_override=x_label_override,
                    y_label_override=y_label_override,
                    font_size=font_size,
                )

                st.plotly_chart(fig, use_container_width=False)
                if skipped_missing:
                    st.caption("Skipped because the file does not contain the selected columns: " + ", ".join(sorted(set(skipped_missing))))
                if skipped_empty:
                    st.caption("Skipped because the file had no usable rows after filtering: " + ", ".join(sorted(set(skipped_empty))))

                html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
                stem = sanitize_filename(f"{y_col}_vs_{x_col}")
                c1, c2 = st.columns(2)
                with c1:
                    st.download_button(
                        label=f"Download {y_col} figure as HTML",
                        data=html_bytes,
                        file_name=f"{stem}.html",
                        mime="text/html",
                        key=f"html_{y_col}",
                    )
                with c2:
                    csv_data = export_df.to_csv(index=False).encode("utf-8") if not export_df.empty else b""
                    st.download_button(
                        label=f"Download plotted data for {y_col}",
                        data=csv_data,
                        file_name=f"{stem}_plotted_data.csv",
                        mime="text/csv",
                        key=f"csv_{y_col}",
                    )
        else:
            combo_title = st.text_input(
                "Combined figure title",
                value=f"Selected transport properties vs {pretty_column_name(x_col)}",
                key="combo_title",
            )
            x_label_override = st.text_input("Combined X label", value=pretty_column_name(x_col), key="combo_xlabel")
            y_label_override = st.text_input(
                "Combined Y label",
                value="Selected transport property",
                key="combo_ylabel",
            )

            combo_fig = go.Figure()
            combined_export: List[pd.DataFrame] = []
            missing_all: List[str] = []
            empty_all: List[str] = []

            for y_col in y_cols:
                fig, export_df, skipped_missing, skipped_empty = build_plot_and_export(
                    tables=tables,
                    x_col=x_col,
                    y_col=y_col,
                    group_col=group_col_value,
                    selected_group_values=selected_group_values,
                    group_round_digits=group_round_digits,
                    sort_x=sort_x,
                    mode=mode,
                    dash_style=dash_style,
                    line_width=line_width,
                    marker_size=marker_size,
                    opacity=opacity,
                    seebeck_micro=seebeck_micro,
                    x_multiplier=x_multiplier,
                    y_multiplier=y_multiplier,
                    abs_y=abs_y,
                    template=template,
                    figure_width=figure_width,
                    figure_height=figure_height,
                    show_legend=show_legend,
                    show_grid=show_grid,
                    log_x=log_x,
                    log_y=log_y,
                    title=combo_title,
                    x_label_override=x_label_override,
                    y_label_override=y_label_override,
                    font_size=font_size,
                )
                for trace in fig.data:
                    trace.name = f"{trace.name} | {y_col}"
                    combo_fig.add_trace(trace)
                combined_export.append(export_df)
                missing_all.extend(skipped_missing)
                empty_all.extend(skipped_empty)

            combo_fig.update_layout(
                template=template,
                width=figure_width,
                height=figure_height,
                title=combo_title,
                showlegend=show_legend,
                font={"size": font_size},
                margin={"l": 50, "r": 30, "t": 70, "b": 50},
            )
            combo_fig.update_xaxes(title=x_label_override, showgrid=show_grid, type="log" if log_x else "linear")
            combo_fig.update_yaxes(title=y_label_override, showgrid=show_grid, type="log" if log_y else "linear")

            st.plotly_chart(combo_fig, use_container_width=False)
            if missing_all:
                st.caption("Skipped because the file does not contain one of the selected columns: " + ", ".join(sorted(set(missing_all))))
            if empty_all:
                st.caption("Skipped because the file had no usable rows after filtering: " + ", ".join(sorted(set(empty_all))))

            combo_html = combo_fig.to_html(include_plotlyjs="cdn").encode("utf-8")
            combo_export_df = pd.concat(combined_export, ignore_index=True) if combined_export else pd.DataFrame()
            c1, c2 = st.columns(2)
            with c1:
                st.download_button(
                    label="Download combined figure as HTML",
                    data=combo_html,
                    file_name=sanitize_filename(f"combined_{x_col}.html"),
                    mime="text/html",
                    key="combo_html_button",
                )
            with c2:
                st.download_button(
                    label="Download combined plotted data",
                    data=combo_export_df.to_csv(index=False).encode("utf-8") if not combo_export_df.empty else b"",
                    file_name=sanitize_filename(f"combined_{x_col}_plotted_data.csv"),
                    mime="text/csv",
                    key="combo_csv_button",
                )

        st.info(
            "You can zoom, pan, box-select, autoscale, and save snapshots from the Plotly toolbar above each figure. "
            "For fixed-doping plots, the most convenient inputs are usually the *_transport_vs_T.dat files. "
            "For chemical-potential plots, use the *_vs_mu_*.dat files or the clean summary tables."
        )


if __name__ == "__main__":
    main()

