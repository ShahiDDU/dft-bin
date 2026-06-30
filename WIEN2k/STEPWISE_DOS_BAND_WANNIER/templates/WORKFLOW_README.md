# Stepwise WIEN2k DOS/Band/Wannier Workflow

This folder was installed by the `DFT wien2k_stepwise_wannier` tool.

## Purpose

Run a WIEN2k case step by step, with checkpoints and prerequisite checks, for:

- scalar SCF
- scalar DOS + band
- scalar Wannier
- SOC SCF
- SOC DOS + band
- SOC Wannier
- direct WIEN2k vs Wannier comparison plots

## Required inputs before starting

- `case.struct`
- `case.klist_band`
- editable `config.sh`

## Important edit before Wannier

Set the material-specific projections in `config.sh`, for example:

```bash
WANN_PROJ_SCALAR="Te:p Zr:d"
WANN_PROJ_SOC="Te:p Zr:d"
```

If `WANN_PROJ` is left empty, the Wannier step stops intentionally.

## Main command

```bash
bash stepwise_runner.sh
```

You can also run individual subcommands, for example:

```bash
bash stepwise_runner.sh init
bash stepwise_runner.sh scalar-scf
bash stepwise_runner.sh scalar-dos-band
bash stepwise_runner.sh scalar-wannier
bash stepwise_runner.sh soc-scf
bash stepwise_runner.sh soc-dos-band
bash stepwise_runner.sh soc-wannier
```

## State and checkpoints

- workflow state: `wien2k_workflow_state.json`
- command log: `COMMANDS_LOG.md`
- snapshots: `.workflow_checkpoints/`
