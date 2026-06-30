#!/usr/bin/env python3
"""
General desktop launcher for the shared DFT command registry.

The GUI intentionally launches tools through the existing DFT entry point:

    DFT <tool> <args>

This keeps conda activation, core-affinity policy, hidden backend aliases, and
the grouped registry behavior in one place.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText


DEFAULT_DFT = Path("/home/shahi/bin/DFT")
RECENT_FILE = Path.home() / ".dft_gui_recent.json"

POLICY_KEYS = [
    "DFT_CORE_POLICY",
    "DFT_NPROCS",
    "NPROCS",
    "OMP_NUM_THREADS",
    "DFT_CPUSET",
    "DFT_RANKFILE",
    "DFT_NOTIFY",
]

HEAVY_WORDS = {
    "vasp",
    "qe",
    "wien",
    "wannier",
    "thermal",
    "phonopy",
    "phono3py",
    "boltz",
    "btp2",
    "workflow",
    "pressure",
    "run",
    "launch",
}

GROUP_KEY_BY_LABEL = {
    "Quantum Espresso": "qe",
    "VASP": "vasp",
    "WIEN2k": "wien2k",
    "Shared": "shared",
}

DEFAULT_PRESET_DIRS = [
    Path.cwd(),
    Path("/home/shahi/Dropbox/Linux/VASP"),
    Path("/home/shahi/Dropbox/Linux/VASP/ZrTe5_codex"),
    Path("/home/shahi/Dropbox/Linux/VASP/BiTeBr"),
    Path("/home/shahi/Dropbox/Linux/VASP/BiTeBr/bulk_pressure_workflow_bitebr_pbe_soc_mbj"),
    Path("/home/shahi/WIEN2k"),
    Path("/home/shahi/Dropbox/Linux"),
]

EXAMPLES = {
    "vasp": [
        "",
        "workflow_manager",
        "gui",
        "plot",
        "vaspkit /path/to/vasp/folder poscar",
        "bulk_pressure_workflow",
    ],
    "VASP_Wannier": [
        "",
        "run",
        "plot",
        "topology",
        "topology --wcc --setup-only --nocc 84 --efermi 0 --nk 41 --nslab 30 --surface default",
        "pressure_workflow",
    ],
    "Thermal_conductivity": [
        "",
        "phonopy --help",
        "phono3py --help",
        "plot --help",
        "trend --help",
    ],
    "VASP_BoltzTraP2": [
        "",
        "calculate --folder /path/to/completed-vasp-folder --dry-run",
        "btj_plot --btj /path/to/case.btj",
        "doping_plot --trace /path/to/case.dope.trace",
        "trace_plot --trace /path/to/case.trace",
    ],
    "qe": [
        "",
        "gui",
        "pwgui",
        "qe_relax_input_generator",
    ],
    "QE_Wannier": [
        "",
        "driver",
        "single",
        "pressure_workflow",
    ],
    "QE_BoltzTraP2": [
        "",
        "calculate --folder /path/to/completed-qe-folder --dry-run",
        "btj_plot --btj /path/to/case.btj",
    ],
    "wien2k": [
        "",
        "structure_from_cif",
        "dos_band_workflow",
    ],
    "WIEN2k_Wannier": [
        "",
        "stepwise /home/shahi/WIEN2k/<case_folder>",
    ],
    "WIEN2k_BoltzTraP2": [
        "",
        "calculate --folder /path/to/wien2k-case --dry-run",
        "btj_plot --btj /path/to/case.btj",
    ],
    "DFT_Tools": [
        "",
        "notifications --test",
        "notifications --setup",
    ],
}


@dataclass(frozen=True)
class ToolInfo:
    group_key: str
    group_label: str
    name: str
    description: str
    path: str


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Desktop GUI launcher for the shared DFT command registry."
    )
    parser.add_argument(
        "--cwd",
        default=str(Path.cwd()),
        help="Initial working directory for launched DFT tools.",
    )
    parser.add_argument(
        "--dft-bin",
        default=str(DEFAULT_DFT),
        help="Path to the DFT launcher. Default: /home/shahi/bin/DFT",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Load the DFT registry and exit without opening the GUI.",
    )
    return parser.parse_args(argv)


def parse_dft_list(text: str) -> list[ToolInfo]:
    tools: list[ToolInfo] = []
    group_label = ""
    group_key = ""
    tool_re = re.compile(r"^\s+(\S+)\s+(?:\[(.*?)\]\s+)?->\s+(.+?)\s*$")

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        if not line.startswith(" ") and line.endswith(":"):
            group_label = line[:-1].strip()
            group_key = GROUP_KEY_BY_LABEL.get(group_label, group_label.lower().replace(" ", "_"))
            continue
        match = tool_re.match(line)
        if match and group_label:
            name, description, path = match.groups()
            tools.append(
                ToolInfo(
                    group_key=group_key,
                    group_label=group_label,
                    name=name,
                    description=description or "",
                    path=path,
                )
            )
    return tools


def load_tools(dft_bin: Path) -> tuple[list[ToolInfo], str]:
    proc = subprocess.run(
        [str(dft_bin), "--list"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
        timeout=30,
    )
    output = proc.stdout
    if proc.returncode != 0:
        detail = proc.stderr.strip() or output.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"Could not load DFT registry from {dft_bin}: {detail}")
    tools = parse_dft_list(output)
    if not tools:
        raise RuntimeError(f"No tools were parsed from: {dft_bin} --list")
    return tools, output


def load_recent_dirs() -> list[str]:
    try:
        data = json.loads(RECENT_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data if isinstance(item, str) and item.strip()]


def save_recent_dirs(paths: Iterable[str]) -> None:
    clean: list[str] = []
    seen: set[str] = set()
    for item in paths:
        value = str(item).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        clean.append(value)
        if len(clean) >= 20:
            break
    try:
        RECENT_FILE.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    except Exception:
        pass


def split_args(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    return shlex.split(text)


def parse_env_overrides(text: str) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for token in split_args(text):
        if "=" not in token:
            raise ValueError(f"Environment override must be KEY=VALUE: {token}")
        key, value = token.split("=", 1)
        if not key or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            raise ValueError(f"Invalid environment variable name: {key}")
        overrides[key] = value
    return overrides


def unique_paths(paths: Iterable[Path | str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for path in paths:
        value = str(path)
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


class DftGui:
    def __init__(self, root: tk.Tk, dft_bin: Path, initial_cwd: Path) -> None:
        self.root = root
        self.dft_bin = dft_bin
        self.initial_cwd = initial_cwd
        self.tools: list[ToolInfo] = []
        self.tools_by_name: dict[str, ToolInfo] = {}
        self.group_nodes: dict[str, str] = {}
        self.selected_tool: ToolInfo | None = None
        self.process: subprocess.Popen[str] | None = None
        self.reader_thread: threading.Thread | None = None
        self.output_queue: queue.Queue[tuple[str, str | int]] = queue.Queue()
        self.recent_dirs = load_recent_dirs()
        self.tool_buttons: dict[str, tk.Label] = {}

        self.cwd_var = tk.StringVar(value=str(initial_cwd))
        self.args_var = tk.StringVar()
        self.env_var = tk.StringVar()
        self.command_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Ready")
        self.stdin_var = tk.StringVar()
        self.example_var = tk.StringVar()
        self.policy_var = tk.StringVar()
        self.path_var = tk.StringVar()

        self._build_ui()
        self._bind_events()
        self.refresh_tools()
        self._update_policy_text()
        self.root.after(80, self._drain_output_queue)

    def _build_ui(self) -> None:
        self.root.title("DFT Launcher")
        self.root.geometry("1320x860")
        self.root.minsize(1120, 720)
        self.root.configure(background="#f4f6f8")
        self._configure_style()

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        left = ttk.Frame(paned, padding=12, style="Panel.TFrame")
        right = ttk.Frame(paned, padding=0, style="App.TFrame")
        paned.add(left, weight=0)
        paned.add(right, weight=1)
        left.configure(width=360)
        left.grid_propagate(False)

        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        ttk.Label(left, text="DFT Tools", style="SectionTitle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        self.sidebar_canvas = tk.Canvas(
            left,
            background="#ffffff",
            highlightthickness=0,
            borderwidth=0,
            width=336,
        )
        self.sidebar_canvas.grid(row=1, column=0, sticky="nsew")
        tree_scroll = ttk.Scrollbar(left, orient=tk.VERTICAL, command=self.sidebar_canvas.yview)
        tree_scroll.grid(row=1, column=1, sticky="ns")
        self.sidebar_canvas.configure(yscrollcommand=tree_scroll.set)
        self.sidebar_frame = ttk.Frame(self.sidebar_canvas, style="Panel.TFrame")
        self.sidebar_window = self.sidebar_canvas.create_window(
            (0, 0), window=self.sidebar_frame, anchor="nw"
        )
        self.sidebar_frame.columnconfigure(0, weight=1)
        self.sidebar_frame.bind(
            "<Configure>",
            lambda _event: self.sidebar_canvas.configure(
                scrollregion=self.sidebar_canvas.bbox("all")
            ),
        )
        self.sidebar_canvas.bind("<Configure>", self._on_sidebar_resize)

        left_buttons = ttk.Frame(left)
        left_buttons.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        left_buttons.columnconfigure(0, weight=1)
        left_buttons.columnconfigure(1, weight=1)
        ttk.Button(left_buttons, text="Refresh", command=self.refresh_tools).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ttk.Button(left_buttons, text="Clear Log", command=self.clear_log).grid(
            row=0, column=1, sticky="ew", padx=(4, 0)
        )

        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        workspace = ttk.PanedWindow(right, orient=tk.VERTICAL)
        workspace.grid(row=0, column=0, sticky="nsew")

        config_panel = ttk.Frame(workspace, padding=14, style="Panel.TFrame")
        output_panel = ttk.Frame(workspace, padding=12, style="Panel.TFrame")
        workspace.add(config_panel, weight=3)
        workspace.add(output_panel, weight=2)

        config_panel.columnconfigure(0, weight=1)
        config_panel.rowconfigure(2, weight=1)

        header = ttk.Frame(config_panel, style="Panel.TFrame")
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        self.selected_label = ttk.Label(header, text="No tool selected", style="Hero.TLabel")
        self.selected_label.grid(row=0, column=0, sticky="w")
        ttk.Label(header, textvariable=self.status_var, style="Status.TLabel").grid(
            row=0, column=1, sticky="e", padx=(12, 0)
        )

        details = ttk.Frame(config_panel, style="Panel.TFrame")
        details.grid(row=1, column=0, sticky="ew", pady=(12, 12))
        details.columnconfigure(0, weight=1)
        details.columnconfigure(1, weight=1)

        desc_frame = ttk.LabelFrame(details, text="Tool", padding=10)
        desc_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        desc_frame.columnconfigure(0, weight=1)
        self.desc_text = self._readonly_text(desc_frame, height=4, mono=False)
        self.desc_text.grid(row=0, column=0, sticky="ew")

        path_frame = ttk.LabelFrame(details, text="Script", padding=10)
        path_frame.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        path_frame.columnconfigure(0, weight=1)
        self.path_text = self._readonly_text(path_frame, height=4, mono=True)
        self.path_text.grid(row=0, column=0, sticky="ew")

        form = ttk.LabelFrame(config_panel, text="Run Configuration", padding=12)
        form.grid(row=2, column=0, sticky="nsew")
        form.columnconfigure(1, weight=1)
        form.rowconfigure(5, weight=1)

        label_pad = {"padx": (0, 12), "pady": (0, 10)}
        field_pad = {"pady": (0, 10)}

        ttk.Label(form, text="Working directory", style="Field.TLabel").grid(
            row=0, column=0, sticky="w", **label_pad
        )
        self.cwd_combo = ttk.Combobox(form, textvariable=self.cwd_var, values=self._folder_values())
        self.cwd_combo.grid(row=0, column=1, sticky="ew", **field_pad)
        ttk.Button(form, text="Browse", command=self.browse_cwd).grid(
            row=0, column=2, padx=(10, 6), pady=(0, 10)
        )
        ttk.Button(form, text="Open", command=self.open_cwd).grid(
            row=0, column=3, pady=(0, 10)
        )

        ttk.Label(form, text="Tool args", style="Field.TLabel").grid(
            row=1, column=0, sticky="w", **label_pad
        )
        ttk.Entry(form, textvariable=self.args_var).grid(
            row=1, column=1, columnspan=3, sticky="ew", **field_pad
        )

        ttk.Label(form, text="Examples", style="Field.TLabel").grid(
            row=2, column=0, sticky="w", **label_pad
        )
        self.example_combo = ttk.Combobox(form, textvariable=self.example_var, state="readonly")
        self.example_combo.grid(row=2, column=1, columnspan=3, sticky="ew", **field_pad)

        ttk.Label(form, text="Env overrides", style="Field.TLabel").grid(
            row=3, column=0, sticky="w", **label_pad
        )
        ttk.Entry(form, textvariable=self.env_var).grid(
            row=3, column=1, columnspan=3, sticky="ew", **field_pad
        )

        command_frame = ttk.LabelFrame(form, text="Command Preview", padding=8)
        command_frame.grid(row=4, column=0, columnspan=4, sticky="ew", pady=(2, 12))
        command_frame.columnconfigure(0, weight=1)
        self.command_text = self._readonly_text(command_frame, height=3, mono=True)
        self.command_text.grid(row=0, column=0, sticky="ew")

        policy_frame = ttk.LabelFrame(form, text="Current DFT Policy", padding=8)
        policy_frame.grid(row=5, column=0, columnspan=4, sticky="nsew")
        policy_frame.columnconfigure(0, weight=1)
        policy_frame.rowconfigure(0, weight=1)
        self.policy_text = self._readonly_text(policy_frame, height=4, mono=True)
        self.policy_text.grid(row=0, column=0, sticky="nsew")

        actions = ttk.Frame(config_panel, style="Panel.TFrame")
        actions.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        actions.columnconfigure(5, weight=1)
        self.run_button = ttk.Button(actions, text="Run", style="Accent.TButton", command=self.run_selected)
        self.run_button.grid(row=0, column=0, sticky="w")
        self.stop_button = ttk.Button(actions, text="Stop", command=self.stop_process, state=tk.DISABLED)
        self.stop_button.grid(row=0, column=1, sticky="w", padx=(8, 0))
        ttk.Button(actions, text="Show Tool List", command=self.show_tool_list).grid(
            row=0, column=2, sticky="w", padx=(8, 0)
        )

        output_panel.columnconfigure(0, weight=1)
        output_panel.rowconfigure(1, weight=1)
        output_header = ttk.Frame(output_panel, style="Panel.TFrame")
        output_header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        output_header.columnconfigure(1, weight=1)
        ttk.Label(output_header, text="Output", style="SectionTitle.TLabel").grid(row=0, column=0, sticky="w")

        input_frame = ttk.Frame(output_header, style="Panel.TFrame")
        input_frame.grid(row=0, column=1, sticky="e")
        ttk.Label(input_frame, text="Send input", style="Field.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.stdin_entry = ttk.Entry(input_frame, textvariable=self.stdin_var, width=46)
        self.stdin_entry.grid(row=0, column=1, sticky="ew")
        self.send_button = ttk.Button(input_frame, text="Send", command=self.send_stdin, state=tk.DISABLED)
        self.send_button.grid(row=0, column=2, padx=(8, 0))

        self.log = ScrolledText(
            output_panel,
            wrap=tk.WORD,
            height=14,
            font=("TkFixedFont", 10),
            background="#101827",
            foreground="#e5e7eb",
            insertbackground="#e5e7eb",
            borderwidth=0,
            padx=10,
            pady=8,
        )
        self.log.grid(row=1, column=0, sticky="nsew")
        self.log.configure(state=tk.NORMAL)

        status = ttk.Frame(self.root, padding=(12, 0, 12, 10), style="App.TFrame")
        status.grid(row=1, column=0, sticky="ew")
        status.columnconfigure(0, weight=1)
        ttk.Label(status, text=f"DFT launcher: {self.dft_bin}", style="Muted.TLabel").grid(
            row=0, column=0, sticky="w"
        )

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("App.TFrame", background="#f4f6f8")
        style.configure("Panel.TFrame", background="#ffffff")
        style.configure("TLabel", background="#ffffff", foreground="#172033")
        style.configure("SectionTitle.TLabel", background="#ffffff", foreground="#172033", font=("", 12, "bold"))
        style.configure("Hero.TLabel", background="#ffffff", foreground="#111827", font=("", 16, "bold"))
        style.configure("Field.TLabel", background="#ffffff", foreground="#374151", font=("", 10, "bold"))
        style.configure("Status.TLabel", background="#ffffff", foreground="#475569")
        style.configure("Muted.TLabel", background="#f4f6f8", foreground="#64748b")
        style.configure("TLabelframe", background="#ffffff", bordercolor="#d8dee9")
        style.configure("TLabelframe.Label", background="#ffffff", foreground="#334155", font=("", 10, "bold"))
        style.configure("TButton", padding=(10, 6))
        style.configure("Accent.TButton", padding=(14, 7), foreground="#ffffff", background="#1f6feb")
        style.map("Accent.TButton", background=[("active", "#1756c2"), ("disabled", "#94a3b8")])
        style.configure("SidebarGroup.TLabel", background="#ffffff", foreground="#64748b", font=("", 9, "bold"))

    def _readonly_text(self, parent: tk.Widget, *, height: int, mono: bool) -> tk.Text:
        widget = tk.Text(
            parent,
            height=height,
            wrap=tk.WORD,
            font=("TkFixedFont", 10) if mono else ("TkDefaultFont", 10),
            background="#f8fafc",
            foreground="#1f2937",
            borderwidth=1,
            relief=tk.SOLID,
            padx=8,
            pady=6,
        )
        widget.configure(state=tk.DISABLED)
        return widget

    def _bind_events(self) -> None:
        self.example_combo.bind("<<ComboboxSelected>>", self._on_example_select)
        self.args_var.trace_add("write", lambda *_: self._update_command_preview())
        self.cwd_var.trace_add("write", lambda *_: self._update_command_preview())
        self.env_var.trace_add("write", lambda *_: self._update_command_preview())
        self.stdin_entry.bind("<Return>", lambda _event: self.send_stdin())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _folder_values(self) -> list[str]:
        return unique_paths(
            [self.cwd_var.get()]
            + [path for path in DEFAULT_PRESET_DIRS if path.exists()]
            + self.recent_dirs
        )

    def _set_text(self, widget: tk.Text, text: str) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, text)
        widget.configure(state=tk.DISABLED)

    def append_log(self, text: str) -> None:
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, text)
        self.log.see(tk.END)
        self.log.configure(state=tk.NORMAL)

    def clear_log(self) -> None:
        self.log.configure(state=tk.NORMAL)
        self.log.delete("1.0", tk.END)

    def refresh_tools(self) -> None:
        try:
            tools, raw = load_tools(self.dft_bin)
        except Exception as exc:
            messagebox.showerror("DFT registry error", str(exc))
            self.status_var.set("Could not load DFT registry")
            return

        self.tools = tools
        self.tools_by_name = {tool.name: tool for tool in tools}
        self.group_nodes.clear()
        self._rebuild_sidebar(tools)

        self.append_log(f"[{time.strftime('%H:%M:%S')}] Loaded DFT registry from {self.dft_bin}\n")
        self.status_var.set(f"Loaded {len(tools)} visible tools")
        if tools:
            self._select_tool(tools[0])
        self.raw_tool_list = raw

    def _on_sidebar_resize(self, event: tk.Event[tk.Widget]) -> None:
        width = max(260, int(event.width))
        self.sidebar_canvas.itemconfigure(self.sidebar_window, width=width)
        wrap = max(220, width - 34)
        for button in self.tool_buttons.values():
            button.configure(wraplength=wrap)

    def _rebuild_sidebar(self, tools: list[ToolInfo]) -> None:
        for child in self.sidebar_frame.winfo_children():
            child.destroy()
        self.tool_buttons.clear()

        current_group = ""
        row = 0
        for tool in tools:
            if tool.group_label != current_group:
                current_group = tool.group_label
                group_label = ttk.Label(
                    self.sidebar_frame,
                    text=current_group.upper(),
                    style="SidebarGroup.TLabel",
                )
                group_label.grid(row=row, column=0, sticky="ew", padx=4, pady=(12 if row else 0, 6))
                row += 1

            button = tk.Label(
                self.sidebar_frame,
                text=tool.name,
                anchor="w",
                justify="left",
                wraplength=300,
                padx=12,
                pady=9,
                cursor="hand2",
                background="#ffffff",
                foreground="#111827",
                font=("TkDefaultFont", 10),
                borderwidth=1,
                relief=tk.FLAT,
            )
            button.grid(row=row, column=0, sticky="ew", padx=2, pady=(0, 4))
            button.bind("<Button-1>", lambda _event, selected=tool: self._select_tool(selected))
            button.bind("<Enter>", lambda _event, label=button: self._hover_sidebar_button(label, True))
            button.bind("<Leave>", lambda _event, label=button: self._hover_sidebar_button(label, False))
            self.tool_buttons[tool.name] = button
            row += 1

        self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all"))

    def _hover_sidebar_button(self, label: tk.Label, active: bool) -> None:
        if self.selected_tool and label is self.tool_buttons.get(self.selected_tool.name):
            return
        label.configure(background="#f1f5f9" if active else "#ffffff")

    def _highlight_sidebar_tool(self, name: str) -> None:
        for tool_name, label in self.tool_buttons.items():
            if tool_name == name:
                label.configure(background="#dbeafe", foreground="#0f172a", font=("TkDefaultFont", 10, "bold"))
            else:
                label.configure(background="#ffffff", foreground="#111827", font=("TkDefaultFont", 10))

    def show_tool_list(self) -> None:
        self.append_log("\n--- DFT --list ---\n")
        self.append_log(getattr(self, "raw_tool_list", "Tool list has not been loaded yet.\n"))
        self.append_log("--- end ---\n")

    def _select_tool(self, tool: ToolInfo) -> None:
        self.selected_tool = tool
        self._highlight_sidebar_tool(tool.name)
        self.selected_label.configure(text=f"{tool.name}  ({tool.group_label})")
        self.path_var.set(tool.path)
        if hasattr(self, "path_text"):
            self._set_text(self.path_text, tool.path)
        self._set_text(self.desc_text, tool.description or "No description registered.")
        examples = EXAMPLES.get(tool.name, [""])
        self.example_combo.configure(values=examples)
        self.example_var.set(examples[0] if examples else "")
        self._update_command_preview()

    def _on_example_select(self, _event: tk.Event[tk.Widget]) -> None:
        self.args_var.set(self.example_var.get())

    def browse_cwd(self) -> None:
        current = self.cwd_var.get().strip() or str(Path.cwd())
        chosen = filedialog.askdirectory(initialdir=current, title="Choose DFT working directory")
        if chosen:
            self.cwd_var.set(chosen)
            self._remember_dir(chosen)

    def open_cwd(self) -> None:
        cwd = Path(self.cwd_var.get()).expanduser()
        if not cwd.exists():
            messagebox.showerror("Folder not found", str(cwd))
            return
        opener = shutil.which("xdg-open")
        if opener:
            subprocess.Popen([opener, str(cwd)])
        else:
            messagebox.showinfo("Open folder", f"Folder: {cwd}")

    def _remember_dir(self, path: str) -> None:
        value = str(Path(path).expanduser())
        self.recent_dirs = unique_paths([value] + self.recent_dirs)
        save_recent_dirs(self.recent_dirs)
        self.cwd_combo.configure(values=self._folder_values())

    def _update_policy_text(self) -> None:
        lines: list[str] = []
        for key in POLICY_KEYS:
            value = os.environ.get(key)
            if value:
                lines.append(f"{key}={value}")
        text = "\n".join(lines) if lines else "No DFT policy overrides currently set in this GUI environment."
        self.policy_var.set(text)
        if hasattr(self, "policy_text"):
            self._set_text(self.policy_text, text)

    def _build_command(self) -> tuple[list[str], str, dict[str, str]]:
        if self.selected_tool is None:
            raise RuntimeError("No tool selected")
        cwd = self.cwd_var.get().strip()
        if not cwd:
            raise RuntimeError("Working directory is required")
        workdir = Path(cwd).expanduser()
        if not workdir.exists() or not workdir.is_dir():
            raise RuntimeError(f"Working directory does not exist: {workdir}")
        args = split_args(self.args_var.get())
        env_overrides = parse_env_overrides(self.env_var.get())
        cmd = [str(self.dft_bin), self.selected_tool.name] + args
        return cmd, str(workdir), env_overrides

    def _update_command_preview(self) -> None:
        if self.selected_tool is None:
            self.command_var.set("")
            return
        try:
            cmd, _cwd, env_overrides = self._build_command()
            prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in env_overrides.items())
            command = " ".join(shlex.quote(part) for part in cmd)
            preview = f"{prefix} {command}".strip()
            self.command_var.set(preview)
        except Exception:
            args = self.args_var.get().strip()
            command = f"{self.dft_bin} {self.selected_tool.name}"
            if args:
                command = f"{command} {args}"
            preview = command
            self.command_var.set(preview)
        if hasattr(self, "command_text"):
            self._set_text(self.command_text, preview)

    def _needs_heavy_confirmation(self) -> bool:
        if self.selected_tool is None:
            return False
        text = f"{self.selected_tool.name} {self.args_var.get()}".lower()
        if "--help" in text or "--dry-run" in text:
            return False
        return any(word in text for word in HEAVY_WORDS)

    def run_selected(self) -> None:
        if self.process is not None:
            messagebox.showinfo("DFT GUI", "A DFT command is already running.")
            return
        try:
            cmd, cwd, env_overrides = self._build_command()
        except Exception as exc:
            messagebox.showerror("Invalid run configuration", str(exc))
            return

        if self._needs_heavy_confirmation():
            preview = self.command_var.get()
            ok = messagebox.askyesno(
                "Confirm DFT launch",
                "This command may launch a calculation or a long workflow.\n\n"
                f"Working directory:\n{cwd}\n\nCommand:\n{preview}\n\nStart it now?",
            )
            if not ok:
                return

        env = dict(os.environ)
        env.update(env_overrides)
        self._remember_dir(cwd)

        self.append_log("\n")
        self.append_log(f"[{time.strftime('%H:%M:%S')}] cwd: {cwd}\n")
        self.append_log(f"[{time.strftime('%H:%M:%S')}] command: {self.command_var.get()}\n")
        if env_overrides:
            self.append_log(
                f"[{time.strftime('%H:%M:%S')}] env: "
                + " ".join(f"{key}={value}" for key, value in env_overrides.items())
                + "\n"
            )

        try:
            self.process = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=0,
                preexec_fn=os.setsid if os.name == "posix" else None,
            )
        except Exception as exc:
            self.process = None
            messagebox.showerror("Launch failed", str(exc))
            return

        self.run_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.send_button.configure(state=tk.NORMAL)
        self.status_var.set(f"Running PID {self.process.pid}")
        self.reader_thread = threading.Thread(target=self._read_process_output, daemon=True)
        self.reader_thread.start()

    def _read_process_output(self) -> None:
        proc = self.process
        if proc is None:
            return
        try:
            assert proc.stdout is not None
            while True:
                chunk = proc.stdout.read(1)
                if chunk:
                    self.output_queue.put(("out", chunk))
                    continue
                if proc.poll() is not None:
                    break
                time.sleep(0.02)
            rc = proc.wait()
        except Exception as exc:
            self.output_queue.put(("out", f"\n[reader error] {exc}\n"))
            rc = proc.poll()
            if rc is None:
                rc = -1
        self.output_queue.put(("done", int(rc)))

    def _drain_output_queue(self) -> None:
        buffer: list[str] = []
        done_rc: int | None = None
        try:
            while True:
                kind, payload = self.output_queue.get_nowait()
                if kind == "out":
                    buffer.append(str(payload))
                elif kind == "done":
                    done_rc = int(payload)
        except queue.Empty:
            pass

        if buffer:
            self.append_log("".join(buffer))

        if done_rc is not None:
            self.append_log(f"\n[{time.strftime('%H:%M:%S')}] command finished with exit code {done_rc}\n")
            self.process = None
            self.run_button.configure(state=tk.NORMAL)
            self.stop_button.configure(state=tk.DISABLED)
            self.send_button.configure(state=tk.DISABLED)
            self.status_var.set(f"Finished with exit code {done_rc}")

        self.root.after(80, self._drain_output_queue)

    def send_stdin(self) -> None:
        if self.process is None or self.process.stdin is None:
            return
        text = self.stdin_var.get()
        try:
            self.process.stdin.write(text + "\n")
            self.process.stdin.flush()
            self.append_log(f"\n[input] {text}\n")
            self.stdin_var.set("")
        except Exception as exc:
            messagebox.showerror("Could not send input", str(exc))

    def stop_process(self) -> None:
        proc = self.process
        if proc is None:
            return
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            else:
                proc.terminate()
            self.append_log(f"\n[{time.strftime('%H:%M:%S')}] sent terminate signal\n")
            self.status_var.set("Stopping...")
        except Exception as exc:
            messagebox.showerror("Could not stop process", str(exc))

    def _on_close(self) -> None:
        if self.process is not None:
            ok = messagebox.askyesno(
                "DFT command running",
                "A DFT command is still running. Stop it and close the GUI?",
            )
            if not ok:
                return
            self.stop_process()
        self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(list(argv or sys.argv[1:]))
    dft_bin = Path(ns.dft_bin).expanduser()
    if not dft_bin.exists():
        print(f"DFT launcher not found: {dft_bin}", file=sys.stderr)
        return 2

    if ns.check:
        try:
            tools, _raw = load_tools(dft_bin)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 2
        counts: dict[str, int] = {}
        labels: dict[str, str] = {}
        for tool in tools:
            counts[tool.group_key] = counts.get(tool.group_key, 0) + 1
            labels[tool.group_key] = tool.group_label
        print(f"Loaded {len(tools)} visible DFT tools from {dft_bin}")
        for key in ("qe", "vasp", "wien2k", "shared"):
            if key in counts:
                print(f"  {labels.get(key, key)}: {counts[key]}")
        return 0

    initial_cwd = Path(ns.cwd).expanduser()
    if not initial_cwd.exists():
        print(f"Initial working directory not found: {initial_cwd}", file=sys.stderr)
        return 2

    root = tk.Tk()
    DftGui(root, dft_bin=dft_bin, initial_cwd=initial_cwd)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
