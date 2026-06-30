# DFT Tool Layout

This folder is now organized around a single launcher and a single registry:

- `DFT`: main terminal entrypoint for Quantum Espresso, VASP, WIEN2k, and shared tools
- `dft_tools/registry.sh`: single source of truth for tool names, paths, categories, and conda environments
- `QE/`: Quantum Espresso scripts
- `VASP/`: VASP scripts
- `WIEN2k/`: WIEN2k scripts
- `bpt2/`: shared BoltzTraP2 utilities
- `extra/`: secondary, duplicate, archive, and non-core files

The active folders now keep the main entry scripts and the most useful default workflows.
Specialized variants, duplicates, examples, caches, and archive material are moved into `extra/`.

## How to run

- `DFT` for the interactive menu
- `DFT --list` to see every registered tool
- `DFT --list qe` to see only Quantum Espresso tools
- `DFT qe .`
- `DFT vasp .`
- `DFT wien2k .`

Legacy wrappers such as `QE/QE`, `VASP/VASP`, `VASP/merge`, `VASP/convergence_vasp`, `QE/QE_GUI`, `VASP/VASP_GUI`, `LDOS`, and `plot_vasp` now delegate to `DFT` so older terminal habits still work.

## How to patch quickly in the future

1. Put the real script in the correct domain folder:
   - `QE/` for Quantum Espresso
   - `VASP/` for VASP
   - `WIEN2k/` for WIEN2k
   - `bpt2/` for shared post-processing
2. Register the tool once in `dft_tools/registry.sh`.
3. If you want an extra shortcut command, make it a thin wrapper that calls `DFT <tool>`.

Do not duplicate hard-coded script paths across multiple wrappers. Patch the registry once instead.

## Core vs extra

Examples of what stays in the active folders:

- `QE/fatband/fatband.py`
- `VASP/Plot/vasp_plot_menu.py`
- `VASP/Plot/band_plot_vasp.py`
- `VASP/Plot/dos_plot_vasp.py`
- `VASP/Plot/Band_DOS_FATBAND.py`

Examples of what moved to `extra/`:

- old duplicate plot scripts
- specialized one-off fatband variants
- example input files
- caches and copied files
