# Interactive QE Pressure + Wannier Workflow

Run the generator from the terminal:

```bash
DFT qe_bulk_pressure
```

or directly:

```bash
python3 /home/shahi/bin/QE/setup_bulk_pressure_wannier.py
```

The generator asks for:

- QE geometry input or CIF file
- target workflow folder
- material name and QE prefix
- pseudopotential directory
- pressure list in GPa
- pipelines: `pbe`, `pbe_soc`, `pbe_tb09`, `pbe_tb09_soc`
- `ecutwfc`, `ecutrho`, `nbnd`, smearing, k-meshes
- Wannier `num_wann`, projections, disentanglement windows, and DOS mesh

Generated pressure folders contain:

- `01_vc_relax`
- `02_scf_<pipeline>`
- `03_nscf_dos_<pipeline>`
- `04_dos_<pipeline>`
- `05_projwfc_<pipeline>`
- `06_bands_<pipeline>`
- `07_bands_post_<pipeline>`
- `08_wannier_<pipeline>`

Run one pressure:

```bash
cd <workflow>/P0
bash run_everything.sh pbe_tb09_soc
bash run_wannier.sh pbe_tb09_soc
```

Run all pressures:

```bash
cd <workflow>
bash run_all_pressures.sh pbe_tb09_soc
bash run_all_pressures_wannier.sh pbe_tb09_soc
```

Enable email notification for job completion/failure:

```bash
DFT notify_test --setup
DFT notify_test --test
cd <workflow>/P0
DFT_NOTIFY=1 bash run_everything.sh pbe_tb09_soc
DFT_NOTIFY=1 bash run_wannier.sh pbe_tb09_soc
```

For SOC, choose fully relativistic UPF pseudopotentials. For TB09/mBJ, the
generator uses `input_dft='tb09'`; validate carefully against PBE/PBE+SOC and
direct QE bands before trusting the Wannier interpolation.
