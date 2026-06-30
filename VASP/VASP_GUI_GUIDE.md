# VASP GUI Guide

## First Run

1. Start the GUI with:

   ```bash
   /home/shahi/bin/VASP_GUI
   ```

2. In **Setup**, select your `POSCAR` and `POTCAR`.

3. Click **Analyze files**, then **Apply recommended defaults**.

4. In **Workflow**, choose:

   - **System**: `bulk` for 3D crystals, `slab` for surfaces/vacuum.
   - **Material profile**:
     - `semiconductor/insulator`: default first choice for non-metal systems.
     - `metal`: use for metallic systems.
     - `magnetic`: use for Fe/Co/Ni/Mn/Cr systems and set `MAGMOM`.
     - `heavy/SOC`: use for final SOC calculations with heavy elements.
   - **Electronic pipeline**:
     - `No SOC`: first pass and fastest.
     - `SOC`: final SOC run using `vasp_ncl`.
     - `Both`: generate both no-SOC and SOC electronic folders.

5. Click **Generate workflow**.

6. In **Run**, run in this order:

   - Run `01_relax` or `01_relax_ions`.
   - Select `02_scf`, click **Prepare from previous step**, then run.
   - Select `03_dos`, `04_band`, or `05_optics`, click **Prepare from previous step**, then run.

## Recommended Choices

- Bulk relaxation: `ISIF=3`, `IBRION=2`, `EDIFFG=-0.02`.
- Slab relaxation: `ISIF=2`, `LDIPOL=.TRUE.`, `IDIPOL=3`.
- Semiconductor/insulator: `ISMEAR=0`, `SIGMA=0.05` for relax/SCF.
- Metal: `ISMEAR=1`, `SIGMA=0.2` for relax/SCF.
- DOS: use dense KPOINTS; `ISMEAR=-5` is common when the mesh is suitable.
- Band structure: replace the placeholder `KPOINTS` with a real line-mode k-path before production.
- SOC: use `vasp_ncl`, `LSORBIT=.TRUE.`, usually `ISYM=0`.

## Website Later

Do not expose the VASP binary directly to arbitrary public users. VASP is licensed software, so web access must be restricted to licensed users or a licensed compute service policy.

A safe future design is:

```text
web form -> job queue -> isolated working directory -> local runner/scheduler -> output viewer
```

The desktop GUI created here is a good prototype for the form fields, defaults, generated files, and run order.
