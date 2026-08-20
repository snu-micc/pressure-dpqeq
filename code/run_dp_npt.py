#!/usr/bin/env python3
"""Pressure-controlled molecular dynamics with a Deep Potential model."""

from __future__ import annotations

import numpy as np
import ase.io
import argparse
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union, Callable
from ase.calculators.calculator import Calculator, all_changes
from deepmd.infer import DeepPot
from dataclasses import dataclass
from ase import units
from ase.io.trajectory import Trajectory
from ase.md import MDLogger
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

DEFAULT_TYPE_MAP = {"Li": 0, "P": 1, "S": 2, "Cl": 3}

def virial_to_ase_stress(virial: np.ndarray, volume: float) -> np.ndarray:
    """Convert a 3x3 Deep Potential virial to ASE Voigt stress."""

    matrix = np.asarray(virial, dtype=float).reshape(3, 3)
    return -np.array(
        [
            matrix[0, 0],
            matrix[1, 1],
            matrix[2, 2],
            matrix[1, 2],
            matrix[0, 2],
            matrix[0, 1],
        ]
    ) / volume

class DPOnlyCalculator(Calculator):
    """Evaluate energy, forces, and stress with a Deep Potential model."""

    name = "DPOnly"
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        model: Union[str, Path],
        type_map: Optional[Mapping[str, int]] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        model_path = Path(model).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Deep Potential model not found: {model_path}")
        self.dp = DeepPot(str(model_path))
        self.type_map = dict(type_map or DEFAULT_TYPE_MAP)

    def calculate(
        self,
        atoms=None,
        properties: Sequence[str] = ("energy", "forces", "stress"),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        symbols = self.atoms.get_chemical_symbols()
        try:
            atom_types = [self.type_map[symbol] for symbol in symbols]
        except KeyError as exc:
            raise ValueError(f"No Deep Potential type mapping for element: {exc.args[0]}") from exc

        coordinates = np.asarray(self.atoms.get_positions(), dtype=float).reshape(-1)
        cell = np.asarray(self.atoms.cell.array, dtype=float).reshape(-1)
        energy, forces, virial = self.dp.eval(coordinates, cell, atom_types)

        self.results = {
            "energy": float(np.asarray(energy).reshape(-1)[0]),
            "forces": np.asarray(forces, dtype=float).reshape(-1, 3),
            "stress": virial_to_ase_stress(virial, self.atoms.get_volume()),
        }

VIRIAL_TEXT_FILE = "virial_frames.txt"

VIRIAL_ARRAY_FILE = "virial.npy"

@dataclass(frozen=True)
class MDParameters:
    """Simulation controls parsed from the LAMMPS-style input file."""

    steps: int
    temperature_k: float
    dump_frequency: int
    timestep_ps: float
    pressure_bar: float
    thermostat_time_fs: float
    barostat_time_fs: float

@dataclass
class RestartState:
    """Atoms and output modes for a fresh or restarted trajectory."""

    atoms: object
    saved_frames: int
    completed_steps: int
    is_restart: bool
    trajectory_mode: str
    log_mode: str

def parse_lammps_input(path: Union[str, Path] = "input.lammps") -> MDParameters:
    """Parse the seven required controls from a LAMMPS-style text file."""

    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Simulation-control file not found: {input_path}")

    values: dict[str, float] = {}
    variable_names = {
        "NSTEPS": "steps",
        "TEMP": "temperature_k",
        "DUMP_FREQ": "dump_frequency",
        "PRES": "pressure_bar",
        "TAU_T": "thermostat_time_fs",
        "TAU_P": "barostat_time_fs",
    }

    for line_number, raw_line in enumerate(
        input_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        tokens = line.split()
        try:
            if tokens[0] == "variable" and len(tokens) >= 4:
                key = variable_names.get(tokens[1])
                if key is not None:
                    values[key] = float(tokens[-1])
            elif tokens[0] == "timestep" and len(tokens) == 2:
                values["timestep_ps"] = float(tokens[1])
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric value in {input_path} at line {line_number}: "
                f"{raw_line}"
            ) from exc

    required = {
        "steps",
        "temperature_k",
        "dump_frequency",
        "timestep_ps",
        "pressure_bar",
        "thermostat_time_fs",
        "barostat_time_fs",
    }
    missing = sorted(required.difference(values))
    if missing:
        raise ValueError(
            f"Missing required controls in {input_path}: {', '.join(missing)}"
        )

    steps = int(values["steps"])
    dump_frequency = int(values["dump_frequency"])
    if values["steps"] != steps or steps <= 0:
        raise ValueError("NSTEPS must be a positive integer.")
    if values["dump_frequency"] != dump_frequency or dump_frequency <= 0:
        raise ValueError("DUMP_FREQ must be a positive integer.")
    for name in (
        "temperature_k",
        "timestep_ps",
        "thermostat_time_fs",
        "barostat_time_fs",
    ):
        if values[name] <= 0:
            raise ValueError(f"{name} must be positive.")

    return MDParameters(
        steps=steps,
        temperature_k=values["temperature_k"],
        dump_frequency=dump_frequency,
        timestep_ps=values["timestep_ps"],
        pressure_bar=values["pressure_bar"],
        thermostat_time_fs=values["thermostat_time_fs"],
        barostat_time_fs=values["barostat_time_fs"],
    )

def resolve_seed(command_line_seed: Optional[int] = None) -> int:
    """Resolve the velocity seed from an option or the MD_SEED environment variable."""

    if command_line_seed is not None:
        seed = command_line_seed
    else:
        import os

        raw_seed = os.environ.get("MD_SEED", "42")
        try:
            seed = int(raw_seed)
        except ValueError as exc:
            raise ValueError(f"MD_SEED must be an integer, received: {raw_seed}") from exc
    if seed < 0:
        raise ValueError("The random seed must be non-negative.")
    return seed

def _remove_fresh_output_files(include_charge_files: bool) -> None:
    names = [
        "md.traj",
        "md.log",
        "md.xyz",
        "wrapped_trajectory.traj",
        VIRIAL_TEXT_FILE,
        VIRIAL_ARRAY_FILE,
    ]
    if include_charge_files:
        names.extend(["charge.txt", "restart_charge_guess.txt"])
    for name in names:
        path = Path(name)
        if path.exists():
            path.unlink()

def load_restart_state(
    structure_path: Union[str, Path],
    dump_frequency: int,
    include_charge_files: bool,
) -> RestartState:
    """Load a trajectory restart or initialize a fresh run without silent fallback."""

    trajectory_path = Path("md.traj")
    if trajectory_path.exists():
        try:
            trajectory = Trajectory(trajectory_path, "r")
            saved_frames = len(trajectory)
            if saved_frames == 0:
                trajectory.close()
                raise RuntimeError(f"Restart trajectory contains no frames: {trajectory_path}")
            atoms = trajectory[-1].copy()
            trajectory.close()
        except Exception as exc:
            raise RuntimeError(f"Failed to read restart trajectory: {trajectory_path}") from exc
        return RestartState(
            atoms=atoms,
            saved_frames=saved_frames,
            completed_steps=saved_frames * dump_frequency,
            is_restart=True,
            trajectory_mode="a",
            log_mode="a",
        )

    structure_path = Path(structure_path)
    if not structure_path.is_file():
        raise FileNotFoundError(f"Starting structure not found: {structure_path}")
    _remove_fresh_output_files(include_charge_files=include_charge_files)
    return RestartState(
        atoms=ase.io.read(structure_path),
        saved_frames=0,
        completed_steps=0,
        is_restart=False,
        trajectory_mode="w",
        log_mode="w",
    )

def load_charge_guess(
    atom_count: int,
    is_restart: bool,
    initial_path: Union[str, Path] = "initial_charge_guess.txt",
    restart_path: Union[str, Path] = "restart_charge_guess.txt",
) -> np.ndarray:
    """Load and validate a QEq initial guess, or initialize neutral charges."""

    selected_path = Path(restart_path if is_restart else initial_path)
    if is_restart and not selected_path.is_file():
        raise FileNotFoundError(
            "A DP-QEq restart requires restart_charge_guess.txt. "
            "The charge state cannot be reconstructed safely from md.traj alone."
        )
    if selected_path.is_file():
        charges = np.asarray(np.loadtxt(selected_path), dtype=float)
        if charges.ndim > 1:
            charges = charges[-1]
        charges = charges.reshape(-1)
    else:
        charges = np.zeros(atom_count, dtype=float)

    if charges.shape != (atom_count,):
        raise ValueError(
            f"Charge guess contains {charges.size} values; expected {atom_count}."
        )
    if not np.all(np.isfinite(charges)):
        raise ValueError("Charge guess contains non-finite values.")
    return charges

def stress_to_virial(stress_voigt: np.ndarray, volume: float) -> np.ndarray:
    """Convert ASE Voigt stress to a 3x3 virial tensor."""

    stress = np.asarray(stress_voigt, dtype=float).reshape(6)
    stress_matrix = np.array(
        [
            [stress[0], stress[5], stress[4]],
            [stress[5], stress[1], stress[3]],
            [stress[4], stress[3], stress[2]],
        ]
    )
    return -stress_matrix * volume

def finalize_virial_array(
    text_path: Union[str, Path] = VIRIAL_TEXT_FILE,
    output_path: Union[str, Path] = VIRIAL_ARRAY_FILE,
) -> None:
    """Convert the restart-safe text virial record to a NumPy array."""

    text_path = Path(text_path)
    if not text_path.is_file():
        raise FileNotFoundError(f"Virial record not found: {text_path}")
    data = np.loadtxt(text_path)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != 10:
        raise ValueError(
            f"Virial record must have 10 columns, found {data.shape[1]}."
        )
    np.save(output_path, data[:, 1:])

def write_wrapped_trajectory(
    input_path: Union[str, Path] = "md.traj",
    output_path: Union[str, Path] = "wrapped_trajectory.traj",
) -> None:
    """Write a wrapped copy of the completed ASE trajectory."""

    source = Trajectory(input_path, "r")
    if len(source) == 0:
        source.close()
        raise RuntimeError("No trajectory frames are available for wrapping.")
    target = Trajectory(output_path, "w")
    try:
        for frame in source:
            frame.wrap()
            target.write(frame)
    finally:
        source.close()
        target.close()

def run_npt_simulation(
    state: RestartState,
    calculator: object,
    parameters: MDParameters,
    seed: int,
    charge_getter: Optional[Callable[[], np.ndarray]] = None,
) -> bool:
    """Run or restart an isotropic NPT trajectory and write aligned outputs."""

    atoms = state.atoms
    atoms.calc = calculator
    if not state.is_restart:
        rng = np.random.default_rng(seed)
        MaxwellBoltzmannDistribution(
            atoms,
            temperature_K=parameters.temperature_k,
            rng=rng,
        )

    dynamics = NPTBerendsen(
        atoms,
        timestep=parameters.timestep_ps * 1000.0 * units.fs,
        temperature_K=parameters.temperature_k,
        taut=parameters.thermostat_time_fs * units.fs,
        pressure_au=parameters.pressure_bar * units.bar,
        taup=parameters.barostat_time_fs * units.fs,
        compressibility_au=5.0e-6 / units.bar,
    )
    trajectory = Trajectory("md.traj", state.trajectory_mode, atoms)
    dynamics.attach(
        MDLogger(
            dynamics,
            atoms,
            "md.log",
            header=True,
            stress=False,
            mode=state.log_mode,
        ),
        interval=parameters.dump_frequency,
    )
    dynamics.attach(trajectory.write, interval=parameters.dump_frequency)

    def write_frame_outputs() -> None:
        completed_steps = state.completed_steps + dynamics.nsteps
        wrapped = atoms.copy()
        wrapped.wrap()
        ase.io.write("md.xyz", wrapped, append=Path("md.xyz").exists())

        virial = stress_to_virial(atoms.get_stress(), atoms.get_volume())
        virial_row = np.concatenate(([completed_steps], virial.reshape(-1)))
        with Path(VIRIAL_TEXT_FILE).open("ab") as handle:
            np.savetxt(handle, virial_row.reshape(1, -1), fmt="%.10f")

        if charge_getter is not None:
            charges = np.asarray(charge_getter(), dtype=float).reshape(1, -1)
            with Path("charge.txt").open("ab") as handle:
                np.savetxt(handle, charges, fmt="%.10f")
            np.savetxt("restart_charge_guess.txt", charges.reshape(-1), fmt="%.10f")

    dynamics.attach(write_frame_outputs, interval=parameters.dump_frequency)

    remaining_steps = parameters.steps - state.completed_steps
    try:
        if remaining_steps > 0:
            dynamics.run(remaining_steps)
            if dynamics.nsteps % parameters.dump_frequency != 0:
                trajectory.write()
                write_frame_outputs()
    finally:
        trajectory.close()

    completed = state.completed_steps + dynamics.nsteps >= parameters.steps
    if completed:
        write_wrapped_trajectory()
        finalize_virial_array()
    return completed

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", default="POSCAR", help="Starting structure.")
    parser.add_argument("--model", default="graph-compress.pb", help="Deep Potential model.")
    parser.add_argument("--input", default="input.lammps", help="Simulation-control file.")
    parser.add_argument("--seed", type=int, default=None, help="Velocity seed; overrides MD_SEED.")
    return parser.parse_args()

def main() -> None:
    args = parse_arguments()
    parameters = parse_lammps_input(args.input)
    seed = resolve_seed(args.seed)
    state = load_restart_state(
        args.structure,
        parameters.dump_frequency,
        include_charge_files=False,
    )
    calculator = DPOnlyCalculator(model=args.model)
    completed = run_npt_simulation(state, calculator, parameters, seed)
    if completed:
        print("Simulation completed successfully.")
    else:
        print("Simulation stopped before the target step count; rerun to continue.")

if __name__ == "__main__":
    main()
