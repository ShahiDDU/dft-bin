#!/usr/bin/env python3
from __future__ import annotations

import runpy
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "--code", "wien2k", *sys.argv[1:]]
runpy.run_path(str(Path(__file__).resolve().parents[1] / "dft_tools/dft_wannier_menu.py"), run_name="__main__")
