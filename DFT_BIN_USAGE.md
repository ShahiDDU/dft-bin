# DFT Bin Scripts

This folder was copied from the old Ubuntu 22.04 computer and repaired for the
current machine.

## 1. Load an environment

GNU environment:

```bash
source /home/shahi/software/env/gnu.sh
```

Intel OneAPI environment:

```bash
source /home/shahi/software/env/intel-oneapi.sh
```

The main launcher loads the GNU environment by default. To run it with another
environment file:

```bash
DFT_ENV_FILE=/home/shahi/software/env/intel-oneapi.sh DFT
```

## 2. Start the DFT launcher

```bash
DFT
```

List available menus:

```bash
DFT --list
DFT --list qe
DFT --list vasp
DFT --list wien2k
```

Run a tool directly:

```bash
DFT qe .
DFT run_qe . --np 8
DFT vasp .
DFT VASP_Wannier .
DFT WIEN2k_BoltzTraP2 .
```

## 3. Conda behavior

The old scripts expected several conda environments from the Ubuntu 22.04
computer. On this machine the launcher uses the active software environment by
default and does not require conda.

To force the old conda behavior:

```bash
DFT_USE_CONDA=1 DFT
```

## 4. Important installed paths

```text
GNU QE 7.5:          /home/shahi/software/gnu/QE7.5
GNU VASP:            /home/shahi/software/gnu/VASP/vasp.6.4.2
GNU Wannier90:       /home/shahi/software/gnu/wannier90-3.1.0
GNU Wannier90 MPI:   /home/shahi/software/gnu/wannier90-3.1.0-mpi
Intel Wannier90:     /home/shahi/software/intel/wannier90-qe-7.5
Sci tools venv:      /home/shahi/software/venvs/scitools
```

## 5. Override executables

For QE/Wannier scripts, set these before running if you need a different build:

```bash
export PW_EXE=/path/to/pw.x
export PW2WANNIER90_EXE=/path/to/pw2wannier90.x
export W90=/path/to/wannier90.x
export PW90=/path/to/postw90.x
export KMESH_PL=/path/to/kmesh.pl
```

For VASP scripts:

```bash
export VASP_STD=/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_std
export VASP_NCL=/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_ncl
```

## 6. Verification performed

The scripts were copied into `/home/shahi/bin`, old executable paths were
updated, Python files were byte-compiled, menu registry paths were checked, and
these Python modules were verified in the DFT environment:

```text
numpy scipy matplotlib h5py pandas ase spglib reportlab tkinter plotly
```
