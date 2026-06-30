# Interactive VASP Pressure + Wannier Workflow

Run the generator from the terminal:

```bash
DFT vasp_bulk_pressure
```

or directly:

```bash
/home/shahi/bin/VASP/setup_bulk_pressure_mbj_soc.sh
```

If no arguments are provided, the script asks for:

- source `POSCAR`
- target workflow folder
- material/system name
- pressure list in GPa
- pipelines: `pbe`, `pbe_soc`, `pbe_mbj`, `pbe_mbj_soc`
- convergence-test settings
- Wannier settings: pipelines, `num_wann`, projections, disentanglement windows
- `ENCUT`, `NBANDS`, `NEDOS`, DOS energy range, vdW correction
- relax/SCF/DOS/band k-meshes, or `auto`
- whether runners should pause for VASPKIT POSCAR preparation
- whether runners should pause for VASPKIT KPOINTS generation
- VASP, VASPKIT, Wannier90, and postw90 executable paths

Generated folders per pressure:

- `01_relax`
- `02_scf_<pipeline>`
- `03_dos_<pipeline>`
- `04_band_<pipeline>`
- `05_wannier_<pipeline>` when Wannier is enabled
- `90_convergence_<pipeline>` when convergence tests are enabled

Run one pressure:

```bash
cd <workflow>/P0
bash run_everything.sh pbe_mbj_soc
bash run_wannier.sh pbe_mbj_soc
```

Run all pressures:

```bash
cd <workflow>
bash run_all_pressures.sh pbe_mbj_soc
bash run_all_pressures_wannier.sh pbe_mbj_soc
```

Open VASPKIT interactively from DFT:

```bash
DFT vaspkit .
DFT vaspkit /path/to/calculation
```

Open VASPKIT inside a generated pressure workflow:

```bash
cd <workflow>/P0
bash run_vaspkit.sh 01_relax poscar
bash run_vaspkit.sh 02_scf_pbe_mbj_soc kmesh
bash run_vaspkit.sh 04_band_pbe_mbj_soc kpath
bash run_vaspkit.sh 03_dos_pbe_mbj_soc analysis
```

For band folders, `run_vaspkit.sh` tries to promote VASPKIT-generated
`KPOINTS`, `KPOINT.in`, `KPOINTS.in`, or `KPATH.in` into `KPOINTS_OPT`, then
restores the regular mesh `KPOINTS` used by VASP.

Dedicated VASPKIT preparation helpers are also generated in every pressure
folder:

```bash
cd <workflow>/P0
bash prepare_poscar_vaspkit.sh
bash generate_kmesh_vaspkit.sh relax
bash generate_kmesh_vaspkit.sh scf pbe_mbj_soc
bash generate_kmesh_vaspkit.sh dos pbe_mbj_soc
bash generate_band_kpath_vaspkit.sh pbe_mbj_soc
```

To make the main runner pause at POSCAR and KPOINTS preparation points:

```bash
cd <workflow>/P0
VASPKIT_POSCAR_PREP=1 VASPKIT_KMESH_PREP=1 bash run_everything.sh pbe_mbj_soc
```

The older `DFT vasp` all-in-one runner can also open these generated workflows. Choose:

```text
1) Workflow manager
2) Open EXISTING workflow
7) Run generated workflow helper scripts
```

Option `7` can call `run_everything.sh`, `run_wannier.sh`, VASPKIT preparation helpers, and all-pressure runners from inside VASP.py.

Enable email notification for job completion/failure:

```bash
DFT notify_test --setup
DFT notify_test --test
cd <workflow>/P0
DFT_NOTIFY=1 bash run_everything.sh pbe_mbj_soc
DFT_NOTIFY=1 bash run_wannier.sh pbe_mbj_soc
```

The existing non-interactive interface still works:

```bash
PIPELINES="pbe pbe_soc pbe_mbj_soc" \
PRESSURES_GPA="0 2 4 6" \
WANNIER_MODE=1 \
VASP/setup_bulk_pressure_mbj_soc.sh POSCAR ./target MaterialName
```
