#!/usr/bin/env python3
"""
vasp_gui.py

Desktop GUI for local VASP workflows.

This is a practical first GUI layer over /home/shahi/bin/VASP/VASP.py:
- choose POSCAR/POTCAR and common calculation options
- generate workflow folders with INCAR, KPOINTS, run.sh, README files
- prepare later steps by copying CONTCAR/CHGCAR/WAVECAR from earlier steps
- run a selected step with local vasp_std/vasp_ncl and stream output

No third-party Python packages are required.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText


HOME = Path.home()
THIS_DIR = Path(__file__).resolve().parent
BACKEND_PATH = THIS_DIR / "VASP.py"
VASP_ROOT = Path("/home/shahi/software/gnu/VASP/vasp.6.4.2")
DEFAULT_PROJECT_ROOT = HOME / "VASP_GUI_Projects"


def first_existing(paths: Iterable[Path], fallback: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    return fallback


DEFAULT_VASP_STD = first_existing(
    [VASP_ROOT / "bin/vasp_std", VASP_ROOT / "build/std/vasp", Path(shutil.which("vasp_std") or "")],
    VASP_ROOT / "bin/vasp_std",
)
DEFAULT_VASP_GAM = first_existing(
    [VASP_ROOT / "bin/vasp_gam", VASP_ROOT / "build/gam/vasp", Path(shutil.which("vasp_gam") or "")],
    VASP_ROOT / "bin/vasp_gam",
)
DEFAULT_VASP_NCL = first_existing(
    [VASP_ROOT / "bin/vasp_ncl", VASP_ROOT / "build/ncl/vasp", Path(shutil.which("vasp_ncl") or "")],
    VASP_ROOT / "bin/vasp_ncl",
)
DEFAULT_MPIRUN = first_existing(
    [Path(shutil.which("mpirun") or ""), Path(shutil.which("mpiexec") or "")],
    Path("mpirun"),
)


PROFILE_VALUES = [
    "semiconductor/insulator",
    "metal",
    "magnetic",
    "heavy/SOC",
    "slab/surface",
]

PIPELINE_VALUES = ["No SOC", "SOC", "Both"]
EXEC_VALUES = ["auto", "vasp_std", "vasp_ncl", "vasp_gam"]
TETRA_ISMEAR = {-4, -5, -14, -15}


def load_backend(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("vasp_gui_backend", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import VASP backend: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["vasp_gui_backend"] = module
    spec.loader.exec_module(module)
    return module


BACKEND = load_backend(BACKEND_PATH)


def clean_project_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return cleaned or "vasp_project"


def parse_int_tuple(text: str, length: int = 3) -> Tuple[int, ...]:
    parts = [p for p in re.split(r"[\s,]+", text.strip()) if p]
    if len(parts) != length:
        raise ValueError(f"Expected {length} integers")
    values = tuple(int(p) for p in parts)
    if any(v <= 0 for v in values):
        raise ValueError("KPOINTS mesh values must be positive")
    return values


def parse_bool_text(text: str) -> bool:
    return str(text).strip().upper() in {".TRUE.", "TRUE", "T", "YES", "Y", "1"}


def optional_int(text: str) -> Optional[int]:
    text = str(text).strip()
    if not text:
        return None
    return int(float(text))


def optional_float(text: str) -> Optional[float]:
    text = str(text).strip()
    if not text:
        return None
    return float(text.replace("D", "E").replace("d", "e"))


def int_from_combo(text: str) -> int:
    token = str(text).strip().split()[0]
    return int(token)


def read_text(path: Path, max_bytes: int = 300000) -> str:
    try:
        with path.open("rb") as fh:
            return fh.read(max_bytes).decode("utf-8", errors="ignore")
    except Exception:
        return ""


def set_text(widget: ScrolledText, text: str, readonly: bool = True) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", tk.END)
    widget.insert(tk.END, text)
    widget.configure(state="disabled" if readonly else "normal")


def append_text(widget: ScrolledText, text: str) -> None:
    widget.configure(state="normal")
    widget.insert(tk.END, text)
    widget.see(tk.END)
    widget.configure(state="normal")


def copy_with_backup(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        backup = dst.with_name(f"{dst.name}.bak_{stamp}")
        shutil.copy2(dst, backup)
    shutil.copy2(src, dst)


def kpoints_scheme(system_kind: str, ismear: int) -> str:
    if int(ismear) in TETRA_ISMEAR:
        return "Gamma"
    if system_kind == "slab":
        return "Gamma"
    return "Monkhorst-Pack"


def recommended_meshes(system_kind: str, profile: str) -> Dict[str, Tuple[int, int, int]]:
    is_slab = system_kind == "slab" or profile == "slab/surface"
    is_metal = profile == "metal"
    if is_slab:
        return {
            "relax": (9, 9, 1),
            "scf": (11, 11, 1),
            "dos": (17, 17, 1) if is_metal else (15, 15, 1),
            "optics": (17, 17, 1),
        }
    return {
        "relax": (7, 7, 7),
        "scf": (9, 9, 9),
        "dos": (15, 15, 15) if is_metal else (13, 13, 13),
        "optics": (15, 15, 15),
    }


def smearing_defaults(profile: str) -> Dict[str, Tuple[int, float]]:
    if profile == "metal":
        return {
            "relax": (1, 0.2),
            "scf": (1, 0.2),
            "dos": (-5, 0.05),
            "band": (1, 0.2),
            "optics": (1, 0.2),
        }
    return {
        "relax": (0, 0.05),
        "scf": (0, 0.05),
        "dos": (-5, 0.05),
        "band": (0, 0.05),
        "optics": (0, 0.05),
    }


def infer_elements(poscar: Path, potcar: Path) -> List[str]:
    elements: List[str] = []
    try:
        if poscar.exists():
            elements = BACKEND._elements_from_poscar(poscar)
    except Exception:
        elements = []
    if not elements:
        try:
            if potcar.exists():
                elements = BACKEND._elements_from_potcar(potcar)
        except Exception:
            elements = []
    return elements or []


def infer_lmaxmix(poscar: Path, potcar: Path, profile: str) -> int:
    if profile == "heavy/SOC":
        return 6
    elements = infer_elements(poscar, potcar)
    try:
        if elements:
            return int(BACKEND._suggest_lmaxmix(elements))
    except Exception:
        pass
    if profile == "magnetic":
        return 4
    return 2


def infer_encut(potcar: Path, default: int = 520) -> int:
    try:
        enmax = BACKEND.parse_potcar_enmax(potcar)
        if enmax:
            return int(math.ceil(1.30 * float(enmax)))
    except Exception:
        pass
    return default


def infer_nbands(poscar: Path, potcar: Path, soc: bool, purpose: str) -> Optional[int]:
    try:
        nelect = BACKEND._estimate_valence_electrons_from_poscar_potcar(poscar, potcar)
        if nelect:
            return int(BACKEND._recommend_nbands(float(nelect), soc=soc, purpose=purpose))
    except Exception:
        return None
    return None


def summarize_structure(poscar: Path, potcar: Path) -> str:
    lines: List[str] = []
    if poscar.exists():
        try:
            species, counts, nions = BACKEND.parse_poscar_symbols_counts_nions(poscar)
            if species:
                lines.append("POSCAR species: " + ", ".join(f"{s}{c}" for s, c in zip(species, counts)))
            else:
                lines.append("POSCAR atom counts: " + " ".join(str(c) for c in counts))
            lines.append(f"Total ions: {nions}")
        except Exception as exc:
            lines.append(f"POSCAR read warning: {exc}")
    else:
        lines.append("POSCAR not selected.")

    if potcar.exists():
        enmax = None
        try:
            enmax = BACKEND.parse_potcar_enmax(potcar)
        except Exception:
            enmax = None
        elements = infer_elements(poscar, potcar)
        if elements:
            lines.append("POTCAR elements: " + ", ".join(elements))
        if enmax:
            lines.append(f"Max ENMAX: {enmax:g} eV; suggested ENCUT: {math.ceil(1.30 * float(enmax))} eV")
    else:
        lines.append("POTCAR not selected.")

    nb_nosoc = infer_nbands(poscar, potcar, soc=False, purpose="band")
    nb_soc = infer_nbands(poscar, potcar, soc=True, purpose="band")
    if nb_nosoc:
        lines.append(f"Suggested NBANDS for bands: no-SOC {nb_nosoc}" + (f", SOC {nb_soc}" if nb_soc else ""))
    return "\n".join(lines)


class ScrollFrame(ttk.Frame):
    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw", tags=("inner",))
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

    def _on_inner_configure(self, _event: tk.Event) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure("inner", width=event.width)


class VaspGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("VASP GUI")
        self.geometry("1180x820")
        self.minsize(980, 680)

        self.backend = BACKEND
        self.current_process: Optional[subprocess.Popen[str]] = None
        self.process_thread: Optional[threading.Thread] = None
        self.output_queue: "queue.Queue[str]" = queue.Queue()

        self._init_vars()
        self._configure_style()
        self._build_ui()
        self.apply_recommendations(show_message=False)
        self.refresh_preview()
        self.refresh_guide()
        self.after(120, self._drain_output_queue)

    def _init_vars(self) -> None:
        self.project_name = tk.StringVar(value="vasp_project")
        self.project_dir = tk.StringVar(value=str(DEFAULT_PROJECT_ROOT / "vasp_project"))
        self.poscar_path = tk.StringVar(value=str(HOME / "POSCAR"))
        self.potcar_path = tk.StringVar(value=str(HOME / "POTCAR"))

        self.vasp_std_path = tk.StringVar(value=str(DEFAULT_VASP_STD))
        self.vasp_gam_path = tk.StringVar(value=str(DEFAULT_VASP_GAM))
        self.vasp_ncl_path = tk.StringVar(value=str(DEFAULT_VASP_NCL))
        self.mpirun_path = tk.StringVar(value=str(DEFAULT_MPIRUN))
        self.mpi_ranks = tk.StringVar(value="8")

        self.system_kind = tk.StringVar(value="bulk")
        self.profile = tk.StringVar(value="semiconductor/insulator")
        self.electronic_pipeline = tk.StringVar(value="No SOC")

        self.do_relax = tk.BooleanVar(value=True)
        self.do_scf = tk.BooleanVar(value=True)
        self.do_dos = tk.BooleanVar(value=True)
        self.do_band = tk.BooleanVar(value=True)
        self.do_optics = tk.BooleanVar(value=False)
        self.copy_inputs = tk.BooleanVar(value=True)

        self.encut = tk.StringVar(value="520")
        self.prec = tk.StringVar(value="Accurate")
        self.lreal = tk.StringVar(value=".FALSE.")
        self.gga = tk.StringVar(value="")
        self.ivdw = tk.StringVar(value="12 D3(BJ)")
        self.algo = tk.StringVar(value="Normal")
        self.lasph = tk.BooleanVar(value=True)
        self.addgrid = tk.BooleanVar(value=True)
        self.lmaxmix = tk.StringVar(value="2")
        self.ncore = tk.StringVar(value="")
        self.kpar = tk.StringVar(value="1")

        self.isif = tk.StringVar(value="3")
        self.ibrion = tk.StringVar(value="2")
        self.nsw = tk.StringVar(value="80")
        self.potim = tk.StringVar(value="0.5")
        self.ediff = tk.StringVar(value="1E-6")
        self.ediffg = tk.StringVar(value="-0.02")
        self.slab_ldipol = tk.BooleanVar(value=False)
        self.slab_idipol = tk.StringVar(value="3")

        self.ispin = tk.StringVar(value="1")
        self.magmom = tk.StringVar(value="")
        self.saxis = tk.StringVar(value="0 0 1")
        self.isym_soc = tk.StringVar(value="0")
        self.lorbit = tk.StringVar(value="11")
        self.nedos = tk.StringVar(value="2000")
        self.dos_emin = tk.StringVar(value="")
        self.dos_emax = tk.StringVar(value="")
        self.nbands_band = tk.StringVar(value="")
        self.nbands_optics = tk.StringVar(value="")
        self.cshift_optics = tk.StringVar(value="0.1")

        self.relax_ismear = tk.StringVar(value="0")
        self.relax_sigma = tk.StringVar(value="0.05")
        self.scf_ismear = tk.StringVar(value="0")
        self.scf_sigma = tk.StringVar(value="0.05")
        self.dos_ismear = tk.StringVar(value="-5")
        self.dos_sigma = tk.StringVar(value="0.05")
        self.band_ismear = tk.StringVar(value="0")
        self.band_sigma = tk.StringVar(value="0.05")
        self.optics_ismear = tk.StringVar(value="0")
        self.optics_sigma = tk.StringVar(value="0.05")

        self.k_relax = tk.StringVar(value="7 7 7")
        self.k_scf = tk.StringVar(value="9 9 9")
        self.k_dos = tk.StringVar(value="13 13 13")
        self.k_optics = tk.StringVar(value="15 15 15")

        self.preview_step = tk.StringVar(value="SCF")
        self.run_step_folder = tk.StringVar(value="")
        self.run_executable = tk.StringVar(value="auto")

    def _configure_style(self) -> None:
        try:
            self.style = ttk.Style(self)
            if "clam" in self.style.theme_names():
                self.style.theme_use("clam")
            self.style.configure("TButton", padding=(8, 5))
            self.style.configure("TEntry", padding=(4, 3))
            self.style.configure("Heading.TLabel", font=("TkDefaultFont", 12, "bold"))
        except Exception:
            pass

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.grid(row=0, column=0, sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        header = ttk.Frame(root)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="VASP GUI", style="Heading.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(header, text=f"Backend: {BACKEND_PATH}").grid(row=0, column=1, sticky="e")

        self.notebook = ttk.Notebook(root)
        self.notebook.grid(row=1, column=0, sticky="nsew")

        self.setup_tab = ScrollFrame(self.notebook)
        self.workflow_tab = ScrollFrame(self.notebook)
        self.run_tab = ScrollFrame(self.notebook)
        self.guide_tab = ttk.Frame(self.notebook)

        self.notebook.add(self.setup_tab, text="Setup")
        self.notebook.add(self.workflow_tab, text="Workflow")
        self.notebook.add(self.run_tab, text="Run")
        self.notebook.add(self.guide_tab, text="Guide")

        self._build_setup_tab(self.setup_tab.inner)
        self._build_workflow_tab(self.workflow_tab.inner)
        self._build_run_tab(self.run_tab.inner)
        self._build_guide_tab(self.guide_tab)

    def _entry(self, parent: ttk.Frame, row: int, label: str, var: tk.Variable, browse: Optional[Any] = None, width: int = 46) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=var, width=width).grid(row=row, column=1, sticky="ew", padx=4, pady=4)
        if browse:
            ttk.Button(parent, text="Browse", command=browse).grid(row=row, column=2, sticky="w", padx=4, pady=4)

    def _combo(self, parent: ttk.Frame, row: int, label: str, var: tk.StringVar, values: List[str], width: int = 28) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=4)
        cb = ttk.Combobox(parent, textvariable=var, values=values, width=width, state="readonly")
        cb.grid(row=row, column=1, sticky="w", padx=4, pady=4)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._settings_changed())

    def _build_setup_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)

        project = ttk.LabelFrame(parent, text="Project")
        project.grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        project.columnconfigure(1, weight=1)
        self._entry(project, 0, "Project name", self.project_name, width=36)
        self.project_name.trace_add("write", lambda *_: self._project_name_changed())
        self._entry(project, 1, "Project directory", self.project_dir, browse=self._pick_project_dir)

        structure = ttk.LabelFrame(parent, text="Structure files")
        structure.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
        structure.columnconfigure(1, weight=1)
        self._entry(structure, 0, "POSCAR", self.poscar_path, browse=self._pick_poscar)
        self._entry(structure, 1, "POTCAR", self.potcar_path, browse=self._pick_potcar)
        ttk.Button(structure, text="Analyze files", command=self.analyze_files).grid(row=2, column=1, sticky="w", padx=4, pady=6)
        ttk.Button(structure, text="Apply recommended defaults", command=self.apply_recommendations).grid(row=2, column=2, sticky="w", padx=4, pady=6)
        self.file_summary = ScrolledText(structure, height=8, wrap="word")
        self.file_summary.grid(row=3, column=0, columnspan=3, sticky="nsew", padx=4, pady=4)
        structure.rowconfigure(3, weight=1)

        executables = ttk.LabelFrame(parent, text="Executables")
        executables.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)
        executables.columnconfigure(1, weight=1)
        self._entry(executables, 0, "vasp_std", self.vasp_std_path, browse=lambda: self._pick_exe(self.vasp_std_path))
        self._entry(executables, 1, "vasp_gam", self.vasp_gam_path, browse=lambda: self._pick_exe(self.vasp_gam_path))
        self._entry(executables, 2, "vasp_ncl", self.vasp_ncl_path, browse=lambda: self._pick_exe(self.vasp_ncl_path))
        self._entry(executables, 3, "mpirun", self.mpirun_path, browse=lambda: self._pick_exe(self.mpirun_path))
        self._entry(executables, 4, "MPI ranks", self.mpi_ranks, width=12)

        config = ttk.Frame(parent)
        config.grid(row=2, column=0, columnspan=2, sticky="ew", padx=4, pady=8)
        ttk.Button(config, text="Save config", command=self.save_config).grid(row=0, column=0, padx=4)
        ttk.Button(config, text="Load config", command=self.load_config).grid(row=0, column=1, padx=4)
        ttk.Button(config, text="Refresh guide", command=self.refresh_guide).grid(row=0, column=2, padx=4)

    def _build_workflow_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)

        choices = ttk.LabelFrame(parent, text="Workflow choices")
        choices.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        choices.columnconfigure(1, weight=1)
        self._combo(choices, 0, "System", self.system_kind, ["bulk", "slab"])
        self._combo(choices, 1, "Material profile", self.profile, PROFILE_VALUES)
        self._combo(choices, 2, "Electronic pipeline", self.electronic_pipeline, PIPELINE_VALUES)
        ttk.Checkbutton(choices, text="RELAX", variable=self.do_relax, command=self._settings_changed).grid(row=3, column=0, sticky="w", padx=4, pady=4)
        ttk.Checkbutton(choices, text="SCF", variable=self.do_scf, command=self._settings_changed).grid(row=3, column=1, sticky="w", padx=4, pady=4)
        ttk.Checkbutton(choices, text="DOS", variable=self.do_dos, command=self._settings_changed).grid(row=4, column=0, sticky="w", padx=4, pady=4)
        ttk.Checkbutton(choices, text="BAND", variable=self.do_band, command=self._settings_changed).grid(row=4, column=1, sticky="w", padx=4, pady=4)
        ttk.Checkbutton(choices, text="OPTICS", variable=self.do_optics, command=self._settings_changed).grid(row=5, column=0, sticky="w", padx=4, pady=4)
        ttk.Checkbutton(choices, text="Copy POSCAR/POTCAR into step folders", variable=self.copy_inputs).grid(row=5, column=1, sticky="w", padx=4, pady=4)

        core = ttk.LabelFrame(parent, text="Core INCAR settings")
        core.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        core.columnconfigure(1, weight=1)
        self._entry(core, 0, "ENCUT", self.encut, width=16)
        self._combo(core, 1, "PREC", self.prec, ["Accurate", "Normal", "High"], width=18)
        self._combo(core, 2, "LREAL", self.lreal, [".FALSE.", "Auto"], width=18)
        self._entry(core, 3, "GGA", self.gga, width=16)
        self._combo(core, 4, "IVDW", self.ivdw, ["0 none", "11 D3", "12 D3(BJ)", "1 D2"], width=18)
        self._combo(core, 5, "ALGO", self.algo, ["Normal", "Fast", "Unset"], width=18)
        ttk.Checkbutton(core, text="LASPH", variable=self.lasph).grid(row=6, column=0, sticky="w", padx=4, pady=4)
        ttk.Checkbutton(core, text="ADDGRID", variable=self.addgrid).grid(row=6, column=1, sticky="w", padx=4, pady=4)
        self._entry(core, 7, "LMAXMIX", self.lmaxmix, width=16)
        self._entry(core, 8, "NCORE", self.ncore, width=16)
        self._entry(core, 9, "KPAR", self.kpar, width=16)

        relax = ttk.LabelFrame(parent, text="Relaxation")
        relax.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
        relax.columnconfigure(1, weight=1)
        self._entry(relax, 0, "ISIF", self.isif, width=14)
        self._entry(relax, 1, "IBRION", self.ibrion, width=14)
        self._entry(relax, 2, "NSW", self.nsw, width=14)
        self._entry(relax, 3, "POTIM", self.potim, width=14)
        self._entry(relax, 4, "EDIFF", self.ediff, width=14)
        self._entry(relax, 5, "EDIFFG", self.ediffg, width=14)
        ttk.Checkbutton(relax, text="Slab dipole correction", variable=self.slab_ldipol).grid(row=6, column=0, sticky="w", padx=4, pady=4)
        self._entry(relax, 7, "IDIPOL", self.slab_idipol, width=14)

        electronic = ttk.LabelFrame(parent, text="Electronic, DOS, bands")
        electronic.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)
        electronic.columnconfigure(1, weight=1)
        self._combo(electronic, 0, "ISPIN", self.ispin, ["1", "2"], width=14)
        self._entry(electronic, 1, "MAGMOM", self.magmom, width=36)
        self._entry(electronic, 2, "SAXIS", self.saxis, width=16)
        self._entry(electronic, 3, "ISYM for SOC", self.isym_soc, width=16)
        self._entry(electronic, 4, "LORBIT", self.lorbit, width=16)
        self._entry(electronic, 5, "NEDOS", self.nedos, width=16)
        self._entry(electronic, 6, "DOS EMIN", self.dos_emin, width=16)
        self._entry(electronic, 7, "DOS EMAX", self.dos_emax, width=16)
        self._entry(electronic, 8, "NBANDS band", self.nbands_band, width=16)
        self._entry(electronic, 9, "NBANDS optics", self.nbands_optics, width=16)
        self._entry(electronic, 10, "CSHIFT optics", self.cshift_optics, width=16)

        smear = ttk.LabelFrame(parent, text="Smearing")
        smear.grid(row=2, column=0, sticky="nsew", padx=4, pady=4)
        for c in range(5):
            smear.columnconfigure(c, weight=1)
        labels = [("RELAX", self.relax_ismear, self.relax_sigma), ("SCF", self.scf_ismear, self.scf_sigma), ("DOS", self.dos_ismear, self.dos_sigma), ("BAND", self.band_ismear, self.band_sigma), ("OPTICS", self.optics_ismear, self.optics_sigma)]
        for col, (name, ismear, sigma) in enumerate(labels):
            ttk.Label(smear, text=name).grid(row=0, column=col, sticky="w", padx=4, pady=2)
            ttk.Entry(smear, textvariable=ismear, width=8).grid(row=1, column=col, sticky="w", padx=4, pady=2)
            ttk.Entry(smear, textvariable=sigma, width=8).grid(row=2, column=col, sticky="w", padx=4, pady=2)
        ttk.Label(smear, text="Top row: ISMEAR, bottom row: SIGMA").grid(row=3, column=0, columnspan=5, sticky="w", padx=4, pady=4)

        kpoints = ttk.LabelFrame(parent, text="KPOINTS meshes")
        kpoints.grid(row=2, column=1, sticky="nsew", padx=4, pady=4)
        kpoints.columnconfigure(1, weight=1)
        self._entry(kpoints, 0, "RELAX", self.k_relax, width=20)
        self._entry(kpoints, 1, "SCF", self.k_scf, width=20)
        self._entry(kpoints, 2, "DOS", self.k_dos, width=20)
        self._entry(kpoints, 3, "OPTICS", self.k_optics, width=20)

        actions = ttk.Frame(parent)
        actions.grid(row=3, column=0, columnspan=2, sticky="ew", padx=4, pady=8)
        ttk.Button(actions, text="Apply recommended defaults", command=self.apply_recommendations).grid(row=0, column=0, padx=4)
        ttk.Button(actions, text="Refresh preview", command=self.refresh_preview).grid(row=0, column=1, padx=4)
        ttk.Button(actions, text="Generate workflow", command=self.generate_workflow).grid(row=0, column=2, padx=4)
        ttk.Label(actions, text="Preview").grid(row=0, column=3, padx=(24, 4))
        ttk.Combobox(actions, textvariable=self.preview_step, values=["RELAX", "SCF", "DOS", "BAND", "OPTICS"], width=10, state="readonly").grid(row=0, column=4, padx=4)

        self.preview = ScrolledText(parent, height=20, wrap="none")
        self.preview.grid(row=4, column=0, columnspan=2, sticky="nsew", padx=4, pady=4)
        parent.rowconfigure(4, weight=1)

    def _build_run_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(3, weight=1)

        run = ttk.LabelFrame(parent, text="Run selected step")
        run.grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        run.columnconfigure(1, weight=1)
        self._entry(run, 0, "Step folder", self.run_step_folder, browse=self._pick_step_folder)
        ttk.Button(run, text="Refresh generated steps", command=self.refresh_step_choices).grid(row=1, column=0, padx=4, pady=4, sticky="w")
        self.step_combo = ttk.Combobox(run, textvariable=self.run_step_folder, values=[], state="readonly")
        self.step_combo.grid(row=1, column=1, sticky="ew", padx=4, pady=4)
        self._combo(run, 2, "Executable", self.run_executable, EXEC_VALUES, width=18)
        self._entry(run, 3, "MPI ranks", self.mpi_ranks, width=16)
        ttk.Button(run, text="Validate step", command=self.validate_selected_step).grid(row=4, column=0, padx=4, pady=4, sticky="w")
        ttk.Button(run, text="Prepare from previous step", command=self.prepare_selected_step).grid(row=4, column=1, padx=4, pady=4, sticky="w")
        ttk.Button(run, text="Run", command=self.run_selected_step).grid(row=4, column=2, padx=4, pady=4, sticky="w")
        ttk.Button(run, text="Stop", command=self.stop_running_job).grid(row=4, column=3, padx=4, pady=4, sticky="w")

        self.run_summary = ScrolledText(parent, height=8, wrap="word")
        self.run_summary.grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        self.log = ScrolledText(parent, height=24, wrap="none")
        self.log.grid(row=3, column=0, sticky="nsew", padx=4, pady=4)

        log_actions = ttk.Frame(parent)
        log_actions.grid(row=2, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(log_actions, text="Analyze vasp.out / OUTCAR", command=self.analyze_run_output).grid(row=0, column=0, padx=4)
        ttk.Button(log_actions, text="Clear log", command=lambda: set_text(self.log, "", readonly=False)).grid(row=0, column=1, padx=4)

    def _build_guide_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        self.guide = ScrolledText(parent, wrap="word")
        self.guide.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        ttk.Button(parent, text="Refresh guide", command=self.refresh_guide).grid(row=1, column=0, sticky="w", padx=8, pady=(0, 8))

    def _settings_changed(self) -> None:
        if self.profile.get() == "slab/surface":
            self.system_kind.set("slab")
        self.refresh_guide()

    def _project_name_changed(self) -> None:
        base = DEFAULT_PROJECT_ROOT / clean_project_name(self.project_name.get())
        current = Path(self.project_dir.get()).expanduser()
        try:
            if str(current).startswith(str(DEFAULT_PROJECT_ROOT)):
                self.project_dir.set(str(base))
        except Exception:
            self.project_dir.set(str(base))

    def _pick_project_dir(self) -> None:
        path = filedialog.askdirectory(title="Select project directory", initialdir=str(DEFAULT_PROJECT_ROOT))
        if path:
            self.project_dir.set(path)

    def _pick_poscar(self) -> None:
        path = filedialog.askopenfilename(title="Select POSCAR", initialdir=str(HOME))
        if path:
            self.poscar_path.set(path)
            self.analyze_files()

    def _pick_potcar(self) -> None:
        path = filedialog.askopenfilename(title="Select POTCAR", initialdir=str(HOME))
        if path:
            self.potcar_path.set(path)
            self.analyze_files()

    def _pick_exe(self, var: tk.StringVar) -> None:
        path = filedialog.askopenfilename(title="Select executable", initialdir=str(VASP_ROOT))
        if path:
            var.set(path)

    def _pick_step_folder(self) -> None:
        initial = Path(self.project_dir.get()).expanduser()
        path = filedialog.askdirectory(title="Select VASP step folder", initialdir=str(initial))
        if path:
            self.run_step_folder.set(path)

    def analyze_files(self) -> None:
        poscar = Path(self.poscar_path.get()).expanduser()
        potcar = Path(self.potcar_path.get()).expanduser()
        set_text(self.file_summary, summarize_structure(poscar, potcar), readonly=True)

    def apply_recommendations(self, show_message: bool = True) -> None:
        poscar = Path(self.poscar_path.get()).expanduser()
        potcar = Path(self.potcar_path.get()).expanduser()
        profile = self.profile.get()
        system = self.system_kind.get()
        if profile == "slab/surface":
            system = "slab"
            self.system_kind.set("slab")

        self.encut.set(str(infer_encut(potcar)))
        self.lmaxmix.set(str(infer_lmaxmix(poscar, potcar, profile)))

        try:
            nprocs = int(self.mpi_ranks.get())
            self.ncore.set(str(BACKEND._suggest_ncore(nprocs)))
            self.kpar.set("2" if nprocs >= 8 and nprocs % 2 == 0 else "1")
        except Exception:
            self.ncore.set("")
            self.kpar.set("1")

        meshes = recommended_meshes(system, profile)
        self.k_relax.set("%d %d %d" % meshes["relax"])
        self.k_scf.set("%d %d %d" % meshes["scf"])
        self.k_dos.set("%d %d %d" % meshes["dos"])
        self.k_optics.set("%d %d %d" % meshes["optics"])

        smearing = smearing_defaults(profile)
        self.relax_ismear.set(str(smearing["relax"][0]))
        self.relax_sigma.set(f"{smearing['relax'][1]:g}")
        self.scf_ismear.set(str(smearing["scf"][0]))
        self.scf_sigma.set(f"{smearing['scf'][1]:g}")
        self.dos_ismear.set(str(smearing["dos"][0]))
        self.dos_sigma.set(f"{smearing['dos'][1]:g}")
        self.band_ismear.set(str(smearing["band"][0]))
        self.band_sigma.set(f"{smearing['band'][1]:g}")
        self.optics_ismear.set(str(smearing["optics"][0]))
        self.optics_sigma.set(f"{smearing['optics'][1]:g}")

        if system == "slab":
            self.isif.set("2")
            self.slab_ldipol.set(True)
        else:
            self.isif.set("3")
            self.slab_ldipol.set(False)

        if profile == "magnetic":
            self.ispin.set("2")
        elif profile == "heavy/SOC":
            self.electronic_pipeline.set("SOC")
            self.ispin.set("1")
        elif profile == "slab/surface":
            self.electronic_pipeline.set("No SOC")
        else:
            self.ispin.set("1")

        nb_band = infer_nbands(poscar, potcar, soc=(self.electronic_pipeline.get() == "SOC"), purpose="band")
        nb_opt = infer_nbands(poscar, potcar, soc=(self.electronic_pipeline.get() == "SOC"), purpose="optics")
        if nb_band:
            self.nbands_band.set(str(nb_band))
        if nb_opt:
            self.nbands_optics.set(str(nb_opt))

        self.analyze_files()
        self.refresh_preview()
        self.refresh_guide()
        if show_message:
            messagebox.showinfo("Defaults applied", "Recommended defaults were applied from the selected profile and files.")

    def _common_values(self) -> Dict[str, Any]:
        return {
            "system_kind": self.system_kind.get(),
            "encut": int(float(self.encut.get())),
            "ivdw": int_from_combo(self.ivdw.get()),
            "gga": self.gga.get().strip() or None,
            "ediff": float(self.ediff.get().replace("D", "E").replace("d", "e")),
            "ediffg": float(self.ediffg.get().replace("D", "E").replace("d", "e")),
            "nsw": int(float(self.nsw.get())),
            "ibrion": int(float(self.ibrion.get())),
            "potim": float(self.potim.get().replace("D", "E").replace("d", "e")),
            "lreal": self.lreal.get(),
            "prec": self.prec.get(),
            "addgrid": bool(self.addgrid.get()),
            "lasph": bool(self.lasph.get()),
            "lmaxmix": optional_int(self.lmaxmix.get()),
            "algo": None if self.algo.get() == "Unset" else self.algo.get(),
            "ncore": optional_int(self.ncore.get()),
            "kpar": optional_int(self.kpar.get()),
            "isif": int(float(self.isif.get())),
            "ispin": int(float(self.ispin.get())),
            "magmom": self.magmom.get().strip() or None,
            "saxis": self.saxis.get().strip() or "0 0 1",
            "magmom_soc": None,
            "isym_soc": int(float(self.isym_soc.get())),
            "slab_ldipol": bool(self.slab_ldipol.get()),
            "slab_idipol": int(float(self.slab_idipol.get())),
            "lorbit": int(float(self.lorbit.get())),
            "nedos": int(float(self.nedos.get())),
            "dos_emin": optional_float(self.dos_emin.get()),
            "dos_emax": optional_float(self.dos_emax.get()),
            "nbands_band": optional_int(self.nbands_band.get()),
            "nbands_optics": optional_int(self.nbands_optics.get()),
            "cshift_optics": float(self.cshift_optics.get().replace("D", "E").replace("d", "e")),
            "relax_ismear": int(float(self.relax_ismear.get())),
            "relax_sigma": float(self.relax_sigma.get()),
            "scf_ismear": int(float(self.scf_ismear.get())),
            "scf_sigma": float(self.scf_sigma.get()),
            "dos_ismear": int(float(self.dos_ismear.get())),
            "dos_sigma": float(self.dos_sigma.get()),
            "band_ismear": int(float(self.band_ismear.get())),
            "band_sigma": float(self.band_sigma.get()),
            "optics_ismear": int(float(self.optics_ismear.get())),
            "optics_sigma": float(self.optics_sigma.get()),
            "k_relax": parse_int_tuple(self.k_relax.get()),
            "k_scf": parse_int_tuple(self.k_scf.get()),
            "k_dos": parse_int_tuple(self.k_dos.get()),
            "k_optics": parse_int_tuple(self.k_optics.get()),
        }

    def _build_state(self, step: str, do_soc: bool = False) -> Any:
        c = self._common_values()
        kind = c["system_kind"]
        if step == "RELAX":
            return BACKEND._build_step_incar_relax(
                system_kind=kind,
                encut=c["encut"],
                ivdw=c["ivdw"],
                gga=c["gga"],
                isif=c["isif"],
                pstress_kb=None,
                ispin=c["ispin"],
                magmom=c["magmom"],
                ediff=c["ediff"],
                ediffg=c["ediffg"],
                nsw=c["nsw"],
                ibrion=c["ibrion"],
                potim=c["potim"],
                ismear=c["relax_ismear"],
                sigma=c["relax_sigma"],
                lreal=c["lreal"],
                prec=c["prec"],
                addgrid=c["addgrid"],
                lasph=c["lasph"],
                write_wav=False,
                write_chg=False,
                slab_ldipol=c["slab_ldipol"],
                slab_idipol=c["slab_idipol"],
                lmaxmix=c["lmaxmix"],
                algo=c["algo"],
                ncore=c["ncore"],
                kpar=c["kpar"],
            )
        if step == "SCF":
            return BACKEND._build_step_incar_scf(
                system_kind=kind,
                encut=c["encut"],
                ivdw=c["ivdw"],
                gga=c["gga"],
                do_soc=do_soc,
                ediff=c["ediff"],
                ismear=c["scf_ismear"],
                sigma=c["scf_sigma"],
                lreal=c["lreal"],
                prec=c["prec"],
                addgrid=c["addgrid"],
                lasph=c["lasph"],
                ispin=c["ispin"],
                magmom_collinear=c["magmom"],
                saxis=c["saxis"],
                magmom_soc=c["magmom_soc"],
                isym_soc=c["isym_soc"],
                lmaxmix=c["lmaxmix"],
                slab_ldipol=c["slab_ldipol"],
                slab_idipol=c["slab_idipol"],
                algo=c["algo"],
                ncore=c["ncore"],
                kpar=c["kpar"],
                icharg=2,
                istart=0,
                lorbit_scf=c["lorbit"],
            )
        if step == "DOS":
            return BACKEND._build_step_incar_dos(
                system_kind=kind,
                encut=c["encut"],
                ivdw=c["ivdw"],
                gga=c["gga"],
                do_soc=do_soc,
                ediff=c["ediff"],
                ismear=c["dos_ismear"],
                sigma=c["dos_sigma"],
                nedos=c["nedos"],
                emin=c["dos_emin"],
                emax=c["dos_emax"],
                lorbit=c["lorbit"],
                lreal=c["lreal"],
                prec=c["prec"],
                addgrid=c["addgrid"],
                lasph=c["lasph"],
                saxis=c["saxis"],
                magmom_soc=c["magmom_soc"],
                isym_soc=c["isym_soc"],
                lmaxmix=c["lmaxmix"],
                ispin=c["ispin"],
                magmom_collinear=c["magmom"],
                slab_ldipol=c["slab_ldipol"],
                slab_idipol=c["slab_idipol"],
                algo=c["algo"],
                ncore=c["ncore"],
                kpar=c["kpar"],
            )
        if step == "BAND":
            return BACKEND._build_step_incar_band(
                system_kind=kind,
                encut=c["encut"],
                ivdw=c["ivdw"],
                gga=c["gga"],
                do_soc=do_soc,
                ediff=c["ediff"],
                ismear=c["band_ismear"],
                sigma=c["band_sigma"],
                nedos=c["nedos"],
                nbands=c["nbands_band"],
                lorbit=c["lorbit"],
                lreal=c["lreal"],
                prec=c["prec"],
                addgrid=c["addgrid"],
                lasph=c["lasph"],
                saxis=c["saxis"],
                magmom_soc=c["magmom_soc"],
                isym_soc=c["isym_soc"],
                lmaxmix=c["lmaxmix"],
                ispin=c["ispin"],
                magmom_collinear=c["magmom"],
                slab_ldipol=c["slab_ldipol"],
                slab_idipol=c["slab_idipol"],
                algo=c["algo"],
                ncore=c["ncore"],
                kpar=c["kpar"],
            )
        if step == "OPTICS":
            return BACKEND._build_step_incar_optics(
                system_kind=kind,
                encut=c["encut"],
                ivdw=c["ivdw"],
                gga=c["gga"],
                do_soc=do_soc,
                ediff=c["ediff"],
                ismear=c["optics_ismear"],
                sigma=c["optics_sigma"],
                nbands=c["nbands_optics"],
                cshift=c["cshift_optics"],
                nedos=c["nedos"],
                lreal=c["lreal"],
                prec=c["prec"],
                addgrid=c["addgrid"],
                lasph=c["lasph"],
                saxis=c["saxis"],
                magmom_soc=c["magmom_soc"],
                isym_soc=c["isym_soc"],
                lmaxmix=c["lmaxmix"],
                ispin=c["ispin"],
                magmom_collinear=c["magmom"],
                slab_ldipol=c["slab_ldipol"],
                slab_idipol=c["slab_idipol"],
                algo=c["algo"],
                ncore=c["ncore"],
                kpar=c["kpar"],
            )
        raise ValueError(step)

    def refresh_preview(self) -> None:
        try:
            step = self.preview_step.get()
            do_soc = self.electronic_pipeline.get() == "SOC"
            state = self._build_state(step, do_soc=do_soc)
            text = ["# INCAR preview", state.render(annotated=True)]
            c = self._common_values()
            if step == "BAND":
                text.append("# KPOINTS preview\nBand folder gets a placeholder line-mode KPOINTS. Replace it with a real high-symmetry path before production.")
            else:
                mesh_key = {"RELAX": "k_relax", "SCF": "k_scf", "DOS": "k_dos", "OPTICS": "k_optics"}.get(step, "k_scf")
                ismear_key = {"RELAX": "relax_ismear", "SCF": "scf_ismear", "DOS": "dos_ismear", "OPTICS": "optics_ismear"}.get(step, "scf_ismear")
                mesh = c[mesh_key]
                scheme = kpoints_scheme(c["system_kind"], c[ismear_key])
                text.append("# KPOINTS preview")
                text.append("\n".join(["Automatic mesh", "0", scheme, f"{mesh[0]} {mesh[1]} {mesh[2]}", "0 0 0", ""]))
            set_text(self.preview, "\n".join(text), readonly=False)
        except Exception as exc:
            set_text(self.preview, f"Preview error: {exc}", readonly=False)

    def _pipeline_soc_values(self) -> List[bool]:
        mode = self.electronic_pipeline.get()
        if mode == "Both":
            return [False, True]
        if mode == "SOC":
            return [True]
        return [False]

    def generate_workflow(self) -> None:
        try:
            c = self._common_values()
        except Exception as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        if (self.do_dos.get() or self.do_band.get() or self.do_optics.get()) and not self.do_scf.get():
            self.do_scf.set(True)
            messagebox.showinfo("SCF enabled", "DOS, BAND, and OPTICS need CHGCAR from SCF, so SCF was enabled.")

        if not any([self.do_relax.get(), self.do_scf.get(), self.do_dos.get(), self.do_band.get(), self.do_optics.get()]):
            messagebox.showerror("No steps", "Select at least one calculation step.")
            return

        project_dir = Path(self.project_dir.get()).expanduser().resolve()
        workflow_dir = project_dir / "workflow"
        if workflow_dir.exists() and any(workflow_dir.iterdir()):
            ok = messagebox.askyesno(
                "Existing workflow",
                "Workflow files already exist. Continue and overwrite generated INCAR/KPOINTS/run.sh files?",
            )
            if not ok:
                return

        poscar = Path(self.poscar_path.get()).expanduser()
        potcar = Path(self.potcar_path.get()).expanduser()
        project_dir.mkdir(parents=True, exist_ok=True)
        workflow_dir.mkdir(parents=True, exist_ok=True)

        created: List[Path] = []
        try:
            if self.do_relax.get():
                name = "01_relax_ions" if c["system_kind"] == "slab" else "01_relax"
                step_dir = workflow_dir / name
                self._write_step(step_dir, "RELAX", do_soc=False, mesh=c["k_relax"], ismear=c["relax_ismear"])
                created.append(step_dir)

            if self.do_scf.get() or self.do_dos.get() or self.do_band.get() or self.do_optics.get():
                for do_soc in self._pipeline_soc_values():
                    suffix = "_soc" if do_soc else ""
                    if self.do_scf.get():
                        step_dir = workflow_dir / f"02_scf{suffix}"
                        self._write_step(step_dir, "SCF", do_soc=do_soc, mesh=c["k_scf"], ismear=c["scf_ismear"])
                        created.append(step_dir)
                    if self.do_dos.get():
                        step_dir = workflow_dir / f"03_dos{suffix}"
                        self._write_step(step_dir, "DOS", do_soc=do_soc, mesh=c["k_dos"], ismear=c["dos_ismear"])
                        created.append(step_dir)
                    if self.do_band.get():
                        step_dir = workflow_dir / f"04_band{suffix}"
                        self._write_step(step_dir, "BAND", do_soc=do_soc, mesh=None, ismear=c["band_ismear"])
                        created.append(step_dir)
                    if self.do_optics.get():
                        step_dir = workflow_dir / f"05_optics{suffix}"
                        self._write_step(step_dir, "OPTICS", do_soc=do_soc, mesh=c["k_optics"], ismear=c["optics_ismear"])
                        created.append(step_dir)

            if self.copy_inputs.get():
                for step_dir in created:
                    if poscar.exists():
                        shutil.copy2(poscar, step_dir / "POSCAR")
                    if potcar.exists():
                        shutil.copy2(potcar, step_dir / "POTCAR")

            self._write_project_files(project_dir, created)
            self.run_step_folder.set(str(created[0] if created else workflow_dir))
            self.refresh_step_choices()
            messagebox.showinfo("Workflow generated", f"Generated {len(created)} step folders under:\n{workflow_dir}")
        except Exception as exc:
            messagebox.showerror("Generation failed", str(exc))

    def _write_step(self, step_dir: Path, step: str, do_soc: bool, mesh: Optional[Tuple[int, int, int]], ismear: int) -> None:
        step_dir.mkdir(parents=True, exist_ok=True)
        state = self._build_state(step, do_soc=do_soc)
        BACKEND.write_incar_files(state, step_dir / "INCAR")
        if step == "BAND":
            BACKEND.write_kpoints_band_placeholder(step_dir / "KPOINTS", system_kind=self.system_kind.get())
        elif mesh is not None:
            BACKEND.write_kpoints_mesh(
                step_dir / "KPOINTS",
                mesh,
                title=f"{step} mesh",
                scheme=kpoints_scheme(self.system_kind.get(), ismear),
            )
        self._write_run_script(step_dir)
        readme = [
            f"{step} step" + (" with SOC" if do_soc else ""),
            "",
            "Required files before run: INCAR, KPOINTS, POSCAR, POTCAR.",
        ]
        if step == "SCF":
            readme.append("After RELAX, copy CONTCAR from 01_relax*/ to this folder as POSCAR.")
        if step in {"DOS", "BAND", "OPTICS"}:
            readme.append("Before this step, copy CHGCAR and usually WAVECAR from the matching SCF folder.")
        if step == "BAND":
            readme.append("Replace placeholder KPOINTS with a real line-mode band path before production.")
        (step_dir / "README.txt").write_text("\n".join(readme) + "\n", encoding="utf-8")

    def _write_run_script(self, step_dir: Path) -> None:
        nprocs = shlex.quote(self.mpi_ranks.get().strip() or "1")
        mpirun = shlex.quote(self.mpirun_path.get().strip() or "mpirun")
        std = shlex.quote(self.vasp_std_path.get().strip())
        gam = shlex.quote(self.vasp_gam_path.get().strip())
        ncl = shlex.quote(self.vasp_ncl_path.get().strip())
        script = f"""#!/usr/bin/env bash
set -e
set -o pipefail

if [ -f /home/shahi/bin/dft_tools/core_affinity.sh ]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi

NPROCS="${{NPROCS:-{nprocs}}}"
OMP_NUM_THREADS="${{OMP_NUM_THREADS:-${{DFT_OMP_NUM_THREADS:-1}}}}"
export OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS:-1}}"
export GOTO_NUM_THREADS="${{GOTO_NUM_THREADS:-1}}"
export MKL_NUM_THREADS="${{MKL_NUM_THREADS:-1}}"
export BLIS_NUM_THREADS="${{BLIS_NUM_THREADS:-1}}"
MPIRUN="${{MPIRUN:-${{DFT_MPIRUN:-{mpirun}}}}}"
VASP_STD="${{VASP_STD:-{std}}}"
VASP_GAM="${{VASP_GAM:-{gam}}}"
VASP_NCL="${{VASP_NCL:-{ncl}}}"
RANKFILE="${{VASP_RANKFILE:-${{DFT_RANKFILE:-}}}}"

exe="$VASP_STD"
if grep -Eiq '^\\s*LSORBIT\\s*=\\s*\\.?(TRUE|T)\\.?' INCAR 2>/dev/null; then
  exe="$VASP_NCL"
fi

if [ "$NPROCS" = "1" ]; then
  "$exe" 2>&1 | tee vasp.out
elif [ -n "$RANKFILE" ] && [ -f "$RANKFILE" ]; then
  "$MPIRUN" -np "$NPROCS" --map-by "rankfile:file=$RANKFILE" "$exe" 2>&1 | tee vasp.out
else
  "$MPIRUN" -np "$NPROCS" "$exe" 2>&1 | tee vasp.out
fi
"""
        path = step_dir / "run.sh"
        path.write_text(script, encoding="utf-8")
        try:
            path.chmod(0o755)
        except Exception:
            pass

    def _write_project_files(self, project_dir: Path, created: List[Path]) -> None:
        config = self._config_payload()
        config["generated_steps"] = [str(p) for p in created]
        (project_dir / "vasp_gui_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        guide = self._guide_text()
        (project_dir / "README_VASP_GUI.txt").write_text(guide, encoding="utf-8")

    def refresh_step_choices(self) -> None:
        project_dir = Path(self.project_dir.get()).expanduser()
        workflow_dir = project_dir / "workflow"
        steps = sorted(str(p) for p in workflow_dir.glob("*") if p.is_dir() and (p / "INCAR").exists())
        self.step_combo.configure(values=steps)
        if steps and not self.run_step_folder.get():
            self.run_step_folder.set(steps[0])

    def _step_path(self) -> Path:
        value = self.run_step_folder.get().strip()
        if not value:
            raise ValueError("Select a step folder.")
        return Path(value).expanduser().resolve()

    def validate_selected_step(self) -> None:
        try:
            step = self._step_path()
            text = self._validate_step_text(step)
            set_text(self.run_summary, text, readonly=True)
        except Exception as exc:
            messagebox.showerror("Validation failed", str(exc))

    def _validate_step_text(self, step: Path) -> str:
        lines = [f"Step: {step}"]
        missing = []
        for name in ["INCAR", "KPOINTS", "POSCAR", "POTCAR"]:
            if not (step / name).exists():
                missing.append(name)
        if missing:
            lines.append("Missing: " + ", ".join(missing))
        else:
            lines.append("Basic input files: OK")

        incar = step / "INCAR"
        incar_text = read_text(incar).upper()
        if "LSORBIT" in incar_text and ".TRUE" in incar_text:
            lines.append("SOC detected: use vasp_ncl.")
        if re.search(r"^\s*ICHARG\s*=\s*11\b", incar_text, flags=re.MULTILINE):
            if not (step / "CHGCAR").exists():
                lines.append("ICHARG=11 detected: CHGCAR is missing; prepare from SCF first.")
            else:
                lines.append("CHGCAR found for ICHARG=11.")

        kpoints_text = read_text(step / "KPOINTS", max_bytes=10000).lower()
        if "placeholder" in kpoints_text and "line-mode" in kpoints_text:
            lines.append("BAND KPOINTS is a placeholder. Replace it with a real line-mode k-path.")
        return "\n".join(lines)

    def prepare_selected_step(self) -> None:
        try:
            step = self._step_path()
            parent = step.parent
            name = step.name
            actions: List[str] = []
            if name.startswith("02_scf"):
                relax = parent / ("01_relax_ions" if (parent / "01_relax_ions").exists() else "01_relax")
                src = relax / "CONTCAR"
                if not src.exists():
                    raise FileNotFoundError(f"Could not find {src}")
                copy_with_backup(src, step / "POSCAR")
                actions.append(f"Copied {src.name} from {relax.name} to POSCAR.")
            elif name.startswith(("03_dos", "04_band", "05_optics")):
                soc = name.endswith("_soc")
                scf = parent / ("02_scf_soc" if soc else "02_scf")
                if not scf.exists() and soc:
                    scf = parent / "02_scf"
                for fname in ["CHGCAR", "WAVECAR"]:
                    src = scf / fname
                    if src.exists():
                        copy_with_backup(src, step / fname)
                        actions.append(f"Copied {fname} from {scf.name}.")
                if not (step / "POSCAR").exists() and (scf / "POSCAR").exists():
                    copy_with_backup(scf / "POSCAR", step / "POSCAR")
                    actions.append("Copied POSCAR from SCF.")
                if not (step / "POTCAR").exists() and (scf / "POTCAR").exists():
                    copy_with_backup(scf / "POTCAR", step / "POTCAR")
                    actions.append("Copied POTCAR from SCF.")
                if not actions:
                    raise FileNotFoundError(f"No CHGCAR/WAVECAR/POSCAR files found in {scf}")
            else:
                actions.append("No preparation rule for this step. RELAX can run directly after POSCAR/POTCAR are present.")
            set_text(self.run_summary, "\n".join(actions) + "\n\n" + self._validate_step_text(step), readonly=True)
        except Exception as exc:
            messagebox.showerror("Prepare failed", str(exc))

    def _resolve_executable(self, step: Path) -> Path:
        choice = self.run_executable.get()
        if choice == "auto":
            incar_text = read_text(step / "INCAR").upper()
            choice = "vasp_ncl" if ("LSORBIT" in incar_text and ".TRUE" in incar_text) else "vasp_std"
        if choice == "vasp_ncl":
            return Path(self.vasp_ncl_path.get()).expanduser()
        if choice == "vasp_gam":
            return Path(self.vasp_gam_path.get()).expanduser()
        return Path(self.vasp_std_path.get()).expanduser()

    def run_selected_step(self) -> None:
        if self.current_process is not None:
            messagebox.showwarning("Job running", "A VASP process is already running.")
            return
        try:
            step = self._step_path()
            validation = self._validate_step_text(step)
            set_text(self.run_summary, validation, readonly=True)
            if "Missing:" in validation:
                if not messagebox.askyesno("Missing files", "Some input files are missing. Run anyway?"):
                    return
            exe = self._resolve_executable(step)
            if not exe.exists() and shutil.which(str(exe)) is None:
                messagebox.showerror("Executable missing", f"Cannot find executable:\n{exe}")
                return
            ranks = int(float(self.mpi_ranks.get()))
            if ranks > 1:
                mpirun = self.mpirun_path.get().strip() or "mpirun"
                if not Path(mpirun).expanduser().exists() and shutil.which(mpirun) is None:
                    messagebox.showerror("MPI missing", f"Cannot find mpirun/mpiexec:\n{mpirun}")
                    return
                rankfile = os.environ.get("VASP_RANKFILE") or os.environ.get("DFT_RANKFILE")
                if rankfile and Path(rankfile).is_file():
                    cmd = [mpirun, "-np", str(ranks), "--map-by", f"rankfile:file={rankfile}", str(exe)]
                else:
                    cmd = [mpirun, "-np", str(ranks), str(exe)]
            else:
                cmd = [str(exe)]
            append_text(self.log, f"\n$ {' '.join(shlex.quote(x) for x in cmd)}\n[cwd] {step}\n")
            env = dict(os.environ)
            env.update(
                {
                    "VASP_STD": self.vasp_std_path.get(),
                    "VASP_GAM": self.vasp_gam_path.get(),
                    "VASP_NCL": self.vasp_ncl_path.get(),
                    "NPROCS": str(ranks),
                }
            )
            self.process_thread = threading.Thread(target=self._run_worker, args=(cmd, step, env), daemon=True)
            self.process_thread.start()
        except Exception as exc:
            messagebox.showerror("Run failed", str(exc))

    def _run_worker(self, cmd: List[str], cwd: Path, env: Dict[str, str]) -> None:
        log_path = cwd / "vasp.out"
        try:
            with log_path.open("w", encoding="utf-8", errors="replace") as log_fh:
                self.current_process = subprocess.Popen(
                    cmd,
                    cwd=str(cwd),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert self.current_process.stdout is not None
                for line in self.current_process.stdout:
                    log_fh.write(line)
                    log_fh.flush()
                    self.output_queue.put(line)
                rc = self.current_process.wait()
                self.output_queue.put(f"\n[process exited with code {rc}]\n")
        except Exception as exc:
            self.output_queue.put(f"\n[run failed] {exc}\n")
        finally:
            self.current_process = None

    def _drain_output_queue(self) -> None:
        try:
            while True:
                append_text(self.log, self.output_queue.get_nowait())
        except queue.Empty:
            pass
        self.after(120, self._drain_output_queue)

    def stop_running_job(self) -> None:
        proc = self.current_process
        if proc is None:
            return
        try:
            proc.terminate()
            append_text(self.log, "\n[terminate requested]\n")
        except Exception as exc:
            append_text(self.log, f"\n[terminate failed] {exc}\n")

    def analyze_run_output(self) -> None:
        try:
            step = self._step_path()
            text = self._analyze_output_text(step)
            set_text(self.run_summary, text, readonly=True)
        except Exception as exc:
            messagebox.showerror("Analyze failed", str(exc))

    def _analyze_output_text(self, step: Path) -> str:
        outcar = read_text(step / "OUTCAR", max_bytes=2_000_000)
        vaspout = read_text(step / "vasp.out", max_bytes=2_000_000)
        text = outcar or vaspout
        if not text:
            return f"No OUTCAR or vasp.out found in {step}"
        lines: List[str] = [f"Output summary: {step}"]
        toten = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-+0-9.Ee]+)", text)
        if toten:
            lines.append(f"Last TOTEN: {toten[-1]} eV")
        efermi = re.findall(r"E-fermi\s*:\s*([-+0-9.Ee]+)", text)
        if efermi:
            lines.append(f"Last E-fermi: {efermi[-1]} eV")
        ionic = len(re.findall(r"^\s*\d+\s+F=", text, flags=re.MULTILINE))
        if ionic:
            lines.append(f"Ionic/electronic summary lines: {ionic}")
        if "reached required accuracy" in text.lower():
            lines.append("Convergence marker: reached required accuracy.")
        if "aborting loop because ediff is reached" in text.lower():
            lines.append("SCF marker: EDIFF reached.")
        if "error" in text.lower() or "fatal" in text.lower():
            lines.append("Warning: output contains 'error' or 'fatal'. Inspect vasp.out/OUTCAR.")
        return "\n".join(lines)

    def _guide_text(self) -> str:
        system = self.system_kind.get()
        profile = self.profile.get()
        pipeline = self.electronic_pipeline.get()
        lines = [
            "Step-by-step VASP choices",
            "",
            "1. Setup",
            "   Select POSCAR and POTCAR first. Click Analyze files, then Apply recommended defaults.",
            "",
            "2. System",
            f"   Current choice: {system}.",
            "   Use bulk for 3D periodic crystals. Use slab for surfaces/vacuum; slab should normally use ISIF=2 and LDIPOL=.TRUE.",
            "",
            "3. Material profile",
            f"   Current choice: {profile}.",
        ]
        if profile == "metal":
            lines.extend(
                [
                    "   Choose metal when the Fermi level crosses bands.",
                    "   Recommended: ISMEAR=1, SIGMA=0.2 for RELAX/SCF; dense KPOINTS for DOS.",
                ]
            )
        elif profile == "magnetic":
            lines.extend(
                [
                    "   Choose magnetic for Fe/Co/Ni/Mn/Cr compounds or suspected spin order.",
                    "   Recommended: ISPIN=2 and set MAGMOM. Example for two Fe atoms: 2*5.0.",
                ]
            )
        elif profile == "heavy/SOC":
            lines.extend(
                [
                    "   Choose heavy/SOC for Bi, Pb, W, Ta, topological materials, or final SOC bands.",
                    "   Recommended: electronic pipeline SOC, executable vasp_ncl, ISYM=0, LMAXMIX=6 when heavy/f elements are present.",
                ]
            )
        else:
            lines.extend(
                [
                    "   For semiconductors/insulators, use ISMEAR=0 and SIGMA=0.05 for RELAX/SCF.",
                    "   For DOS, ISMEAR=-5 is common with a dense Gamma-centered KPOINTS mesh.",
                ]
            )
        lines.extend(
            [
                "",
                "4. Workflow steps",
                "   Generate RELAX first if the structure is not optimized.",
                "   Generate SCF because DOS/BAND/OPTICS need CHGCAR from SCF.",
                "   Generate DOS for density of states and BAND for line-mode band structure.",
                "",
                "5. SOC pipeline",
                f"   Current choice: {pipeline}.",
                "   No SOC is fastest and is the usual first pass. SOC uses vasp_ncl. Both creates no-SOC and SOC electronic folders.",
                "",
                "6. KPOINTS",
                "   RELAX can use a moderate mesh. SCF should be denser. DOS and OPTICS need dense meshes.",
                "   BAND folders get a placeholder line-mode KPOINTS. Replace it using VASPKIT or another k-path tool before production.",
                "",
                "7. Run order",
                "   Run 01_relax or 01_relax_ions.",
                "   Select 02_scf and click Prepare from previous step to copy CONTCAR -> POSCAR, then run SCF.",
                "   Select 03_dos/04_band/05_optics and click Prepare from previous step to copy CHGCAR/WAVECAR from SCF, then run.",
                "",
                "8. Website later",
                "   A public website should not expose the VASP executable directly. VASP is licensed software, so users/jobs must be limited to licensed users or to your licensed server policy.",
                "   The safe architecture is: web form -> job queue -> isolated working directory -> scheduler/local runner -> output viewer.",
            ]
        )
        return "\n".join(lines) + "\n"

    def refresh_guide(self) -> None:
        set_text(self.guide, self._guide_text(), readonly=True)

    def _config_payload(self) -> Dict[str, Any]:
        keys = [
            "project_name", "project_dir", "poscar_path", "potcar_path",
            "vasp_std_path", "vasp_gam_path", "vasp_ncl_path", "mpirun_path", "mpi_ranks",
            "system_kind", "profile", "electronic_pipeline",
            "encut", "prec", "lreal", "gga", "ivdw", "algo", "lmaxmix", "ncore", "kpar",
            "isif", "ibrion", "nsw", "potim", "ediff", "ediffg", "slab_idipol",
            "ispin", "magmom", "saxis", "isym_soc", "lorbit", "nedos", "dos_emin", "dos_emax",
            "nbands_band", "nbands_optics", "cshift_optics",
            "relax_ismear", "relax_sigma", "scf_ismear", "scf_sigma", "dos_ismear", "dos_sigma",
            "band_ismear", "band_sigma", "optics_ismear", "optics_sigma",
            "k_relax", "k_scf", "k_dos", "k_optics",
        ]
        data: Dict[str, Any] = {}
        for key in keys:
            var = getattr(self, key)
            data[key] = var.get()
        for key in ["do_relax", "do_scf", "do_dos", "do_band", "do_optics", "copy_inputs", "lasph", "addgrid", "slab_ldipol"]:
            data[key] = bool(getattr(self, key).get())
        return data

    def save_config(self) -> None:
        project_dir = Path(self.project_dir.get()).expanduser()
        project_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Save VASP GUI config",
            initialdir=str(project_dir),
            initialfile="vasp_gui_config.json",
            defaultextension=".json",
        )
        if not path:
            return
        Path(path).write_text(json.dumps(self._config_payload(), indent=2), encoding="utf-8")
        messagebox.showinfo("Config saved", path)

    def load_config(self) -> None:
        path = filedialog.askopenfilename(title="Load VASP GUI config", initialdir=str(DEFAULT_PROJECT_ROOT), filetypes=[("JSON", "*.json"), ("All files", "*")])
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self._apply_config(data)
            self.refresh_preview()
            self.refresh_guide()
            self.analyze_files()
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))

    def _apply_config(self, data: Dict[str, Any]) -> None:
        for key, value in data.items():
            if not hasattr(self, key):
                continue
            var = getattr(self, key)
            try:
                if isinstance(var, tk.BooleanVar):
                    var.set(bool(value))
                elif isinstance(var, tk.StringVar):
                    var.set(str(value))
            except Exception:
                pass


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Desktop GUI for generating and running local VASP workflows.")
    parser.add_argument("--check", action="store_true", help="Check imports and configured executable paths without opening the GUI.")
    args = parser.parse_args(argv)

    if args.check:
        print("VASP GUI check: OK")
        print(f"backend: {BACKEND_PATH}")
        print(f"vasp_std: {DEFAULT_VASP_STD}")
        print(f"vasp_gam: {DEFAULT_VASP_GAM}")
        print(f"vasp_ncl: {DEFAULT_VASP_NCL}")
        print(f"mpirun: {DEFAULT_MPIRUN}")
        return 0

    app = VaspGUI()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
