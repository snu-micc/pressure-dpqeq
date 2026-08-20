# Pressure-controlled DP-QEq simulations of Li/LPSC interfaces

[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22028882.svg)](https://doi.org/10.5281/zenodo.22028882)

This repository contains the molecular dynamics scripts associated with the
pressure-aware Deep Potential (DP) and DP-QEq simulations reported in the
accompanying manuscript. The training datasets and initial Li/Li6PS5Cl
(Li/LPSC) interfacial structure are archived separately on Zenodo.

## Repository contents

- `code/run_dp_npt.py`: pressure-controlled NPT molecular dynamics using a
  Deep Potential model.
- `code/run_dpqeq_constq_npt.py`: pressure-controlled DP-QEq NPT molecular
  dynamics at fixed total charge.
- `code/run_dpqeq_constp_npt.py`: pressure-controlled DP-QEq NPT molecular
  dynamics with electrode-dependent electronegativity shifts.

## Associated data

The training datasets and initial Li/LPSC interfacial structure are available
through Zenodo:

Jang, K. (2026). *Resolving pressure-charge-reaction coupling at solid-state
battery interfaces with machine-learning molecular dynamics* [Data set].
Zenodo. https://doi.org/10.5281/zenodo.22028882

## Model availability

The trained model file is not distributed in this repository. Model
architecture and training parameters are described in the Methods and
Supplementary Information of the accompanying manuscript.

## Requirements

The scripts require Python 3.9 or later, NumPy, ASE, and DeePMD-kit 2.x. The
DP-QEq scripts additionally require JAX, JAXlib, JAXopt, DMFF, and
freud-analysis. Package builds should be selected for the available CUDA
environment.

## Simulation input

Each simulation requires a starting structure, an applicable frozen Deep
Potential model, and a simulation-control file. The model and structure paths
are supplied through `--model` and `--structure`, respectively. The control
file must contain the following entries:

```text
variable NSTEPS equal 500000
variable TEMP equal 400
variable DUMP_FREQ equal 250
variable PRES equal 1.0
variable TAU_T equal 20
variable TAU_P equal 500
timestep 0.001
```

Pressure is given in bar and the timestep is given in picoseconds.

An optional `initial_charge_guess.txt` can be supplied to the DP-QEq scripts;
otherwise, neutral initial charges are used. A restarted DP-QEq calculation
also uses the generated `restart_charge_guess.txt` file.

## Running simulations

Run the following commands from the repository root after obtaining the
associated structure and model and preparing a condition-specific control
file named `input.lammps`:

```bash
MD_SEED=42 python code/run_dp_npt.py \
  --model /path/to/model.pb \
  --structure /path/to/POSCAR \
  --input input.lammps

MD_SEED=42 python code/run_dpqeq_constq_npt.py \
  --model /path/to/model.pb \
  --structure /path/to/POSCAR \
  --input input.lammps

MD_SEED=42 python code/run_dpqeq_constp_npt.py \
  --model /path/to/model.pb \
  --structure /path/to/POSCAR \
  --input input.lammps
```

The velocity seed can alternatively be supplied through `--seed`. Use
`python SCRIPT.py --help` for additional settings. The default ConstP atom
ranges correspond to the 15,232-atom cell used in this study; other cells
require a matching JSON configuration supplied through `--config`.

The main outputs are `md.traj`, `md.log`, `md.xyz`,
`wrapped_trajectory.traj`, and the saved virial data. DP-QEq simulations also
write charge and charge-restart files. Re-running the same command continues
from a valid trajectory restart.

## References

1. Zhang, L., Han, J., Wang, H., Car, R. & E, W. Deep Potential Molecular
   Dynamics: A Scalable Model with the Accuracy of Quantum Mechanics.
   *Phys. Rev. Lett.* **120**, 143001 (2018).
   https://doi.org/10.1103/PhysRevLett.120.143001
2. Hu, T. *et al.* Observation of dendrite formation at Li metal-electrolyte
   interface by a machine-learning enhanced constant potential framework.
   *Nat. Commun.* **16**, 7379 (2025).
   https://doi.org/10.1038/s41467-025-62824-5
