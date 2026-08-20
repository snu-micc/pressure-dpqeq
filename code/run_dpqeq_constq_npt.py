#!/usr/bin/env python3
"""Pressure-controlled constant-charge DP-QEq molecular dynamics."""

from __future__ import annotations

import numpy as np
import freud
import jax
import jax.numpy as jnp
import jaxopt
import ase.io
import argparse
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union, Protocol, Callable
from ase.calculators.calculator import Calculator, all_changes
from deepmd.infer import DeepPot
from dataclasses import dataclass
from dmff.admp.pme import energy_pme
from dmff.admp.recip import Ck_1, generate_pme_recip
from dmff.utils import pair_buffer_scales, regularize_pairs
from jax.scipy.special import erfc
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

HARDNESS_BY_SYMBOL = {
    "Li": 10.0241,
    "P": 7.0946,
    "S": 9.0000,
    "Cl": 6.0403,
}

ELECTRONEGATIVITY_BY_SYMBOL = {
    "Li": -3.0000,
    "P": 1.8000,
    "S": 6.5745,
    "Cl": 10.0000,
}

QEQ_RADIUS_BY_SYMBOL = {
    "Li": 1.28,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
}

QEQ_CUTOFF_ANGSTROM = 6.0

PME_KAPPA = 4.38

PME_GRID = (36, 36, 164)

COULOMB_CONVERSION = 1389.35455846

ENERGY_CONVERSION = 96.4869

@dataclass
class EnvironmentResult:
    """Position-dependent QEq parameters and optional external wall terms."""

    electronegativity: np.ndarray
    external_energy: float
    external_forces: np.ndarray
    external_virial: np.ndarray

class ChargeEnvironment(Protocol):
    """Interface supplied by constant-charge and constant-potential modes."""

    def evaluate(
        self,
        positions: np.ndarray,
        box: np.ndarray,
        symbols: Sequence[str],
    ) -> EnvironmentResult:
        """Return electronegativities and any external energy and forces."""

class ConstantChargeEnvironment:
    """Use element-specific electronegativities without electrode bias."""

    def evaluate(
        self,
        positions: np.ndarray,
        box: np.ndarray,
        symbols: Sequence[str],
    ) -> EnvironmentResult:
        del box
        chi = np.array([ELECTRONEGATIVITY_BY_SYMBOL[item] for item in symbols])
        return EnvironmentResult(
            electronegativity=chi,
            external_energy=0.0,
            external_forces=np.zeros_like(positions),
            external_virial=np.zeros((3, 3), dtype=float),
        )

def _build_pme_energy(kappa: float, grid: tuple[int, int, int]):
    reciprocal = generate_pme_recip(
        Ck_fn=Ck_1,
        kappa=kappa / 10.0,
        gamma=False,
        pme_order=6,
        K1=grid[0],
        K2=grid[1],
        K3=grid[2],
        lmax=0,
    )

    def evaluate(positions, box, pairs, charges):
        charge_column = jnp.reshape(charges, (-1, 1))
        return energy_pme(
            positions,
            box,
            pairs,
            charge_column,
            None,
            None,
            None,
            jnp.ones(6),
            None,
            None,
            None,
            reciprocal,
            kappa / 10.0,
            grid[0],
            grid[1],
            grid[2],
            0,
            False,
        )

    return evaluate

_PME_ENERGY = _build_pme_energy(PME_KAPPA, PME_GRID)

class PaddedFreudNeighborList:
    """Construct unique padded pairs in the format expected by DMFF."""

    def __init__(self, cutoff: float, max_shape: int = 0) -> None:
        if cutoff <= 0:
            raise ValueError("Neighbor-list cutoff must be positive.")
        if max_shape < 0:
            raise ValueError("Neighbor-list max_shape cannot be negative.")
        self.cutoff = cutoff
        self.max_shape = max_shape

    def allocate(self, positions: np.ndarray, box: np.ndarray) -> jnp.ndarray:
        positions = np.asarray(positions, dtype=float)
        atom_count = len(positions)
        query = freud.locality.AABBQuery(freud.box.Box.from_matrix(box), positions)
        result = query.query(
            positions,
            {"r_max": self.cutoff, "exclude_ii": True},
        ).toNeighborList()
        pair_array = np.asarray(result[:, :2], dtype=np.int32)
        if pair_array.size == 0:
            pair_array = np.empty((0, 2), dtype=np.int32)
        else:
            pair_array = pair_array[pair_array[:, 0] < pair_array[:, 1]]

        if self.max_shape:
            capacity = self.max_shape
        else:
            capacity = max(len(pair_array), int(np.ceil(len(pair_array) * 1.3)))
        if len(pair_array) > capacity:
            raise ValueError(
                f"Neighbor list contains {len(pair_array)} pairs, exceeding "
                f"the configured capacity of {capacity}."
            )

        pairs = np.zeros((capacity, 3), dtype=np.int32)
        pairs[:, :2] = atom_count
        pairs[: len(pair_array), :2] = pair_array
        jax_pairs = jnp.asarray(pairs)
        regularized = regularize_pairs(jax_pairs[:, :2])
        return jax_pairs.at[:, :2].set(regularized)

@jax.jit
def _pair_distances(positions, box, pairs):
    first = positions[pairs[:, 0].astype(int)]
    second = positions[pairs[:, 1].astype(int)]
    fractional = (first - second).dot(jnp.linalg.inv(box))
    fractional -= jnp.floor(fractional + 0.5)
    return jnp.linalg.norm(fractional.dot(box), axis=1)

@jax.jit
def qeq_energy(charges, positions, box, pairs, radii, chi, hardness):
    """Evaluate the QEq energy for fixed charges and geometry."""

    pme_energy = _PME_ENERGY(positions, box, pairs, charges)
    distances = _pair_distances(positions, box, pairs)
    buffer_scales = pair_buffer_scales(pairs)
    safe_distances = jnp.where(buffer_scales > 0.0, distances, 1.0)
    pair_width = jnp.sqrt(
        2.0 * (radii[pairs[:, 0]] ** 2 + radii[pairs[:, 1]] ** 2)
    )
    pair_correction = (
        charges[pairs[:, 0]]
        * charges[pairs[:, 1]]
        * erfc(safe_distances / pair_width)
        * COULOMB_CONVERSION
        / safe_distances
        * buffer_scales
    )
    self_correction = (
        charges * charges * COULOMB_CONVERSION / (2.0 * jnp.sqrt(jnp.pi) * radii)
    )
    onsite = (chi * charges + 0.5 * hardness * charges * charges) * ENERGY_CONVERSION

    volume = jnp.linalg.det(box)
    dipole = jnp.sum(charges[:, None] * positions, axis=0)
    dipole_correction = (
        2.0 * jnp.pi / volume * COULOMB_CONVERSION * jnp.dot(dipole, dipole)
    )
    return (
        pme_energy
        - jnp.sum(pair_correction)
        + jnp.sum(self_correction)
        + jnp.sum(onsite)
        + dipole_correction
    ) / ENERGY_CONVERSION

def _value_and_projected_gradient(
    charges,
    positions,
    box,
    pairs,
    radii,
    chi,
    hardness,
):
    value, gradient = jax.value_and_grad(qeq_energy)(
        charges,
        positions,
        box,
        pairs,
        radii,
        chi,
        hardness,
    )
    return value, gradient - jnp.mean(gradient)

_QEQ_SOLVER = jaxopt.LBFGS(
    fun=_value_and_projected_gradient,
    value_and_grad=True,
    tol=1.0e-2,
    maxiter=300,
)

@jax.jit
def solve_charges(initial, positions, box, pairs, radii, chi, hardness):
    """Minimize QEq energy while preserving the initial total charge."""

    result = _QEQ_SOLVER.run(
        initial,
        positions,
        box,
        pairs,
        radii,
        chi,
        hardness,
    )
    charges = result.params
    correction = (jnp.sum(charges) - jnp.sum(initial)) / charges.size
    return charges - correction

@jax.jit
def qeq_energy_and_forces(charges, positions, box, pairs, radii, chi, hardness):
    energy, position_gradient = jax.value_and_grad(qeq_energy, argnums=1)(
        charges,
        positions,
        box,
        pairs,
        radii,
        chi,
        hardness,
    )
    return energy, -position_gradient

@jax.jit
def qeq_affine_virial(charges, positions, box, pairs, radii, chi, hardness):
    """Return minus the energy derivative under an affine cell strain."""

    def strained_energy(strain):
        deformation = jnp.eye(3) + strain
        strained_positions = positions.dot(deformation)
        strained_box = box.dot(deformation)
        return qeq_energy(
            charges,
            strained_positions,
            strained_box,
            pairs,
            radii,
            chi,
            hardness,
        )

    derivative = jax.grad(strained_energy)(jnp.zeros((3, 3)))
    virial = -derivative
    return 0.5 * (virial + virial.T)

class DPQEqCalculator(Calculator):
    """Combine a Deep Potential model with QEq electrostatics."""

    name = "DPQEq"
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        model: Union[str, Path],
        initial_charges: np.ndarray,
        environment: ChargeEnvironment,
        pairs_max_shape: int,
        qeq_update_interval: int = 3,
        type_map: Optional[Mapping[str, int]] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        model_path = Path(model).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Deep Potential model not found: {model_path}")
        if qeq_update_interval <= 0:
            raise ValueError("qeq_update_interval must be positive.")
        self.dp = DeepPot(str(model_path))
        self.type_map = dict(type_map or DEFAULT_TYPE_MAP)
        self.environment = environment
        self.pair_builder = PaddedFreudNeighborList(
            cutoff=QEQ_CUTOFF_ANGSTROM,
            max_shape=pairs_max_shape,
        )
        self.qeq_update_interval = qeq_update_interval
        self._charges = np.asarray(initial_charges, dtype=float).reshape(-1)
        self._evaluation_count = 0
        self._cached_qeq_energy: Optional[float] = None
        self._cached_qeq_forces: Optional[np.ndarray] = None
        self._cached_qeq_virial: Optional[np.ndarray] = None

    @property
    def current_charges(self) -> np.ndarray:
        """Return a copy of the latest optimized charge vector."""

        return self._charges.copy()

    def calculate(
        self,
        atoms=None,
        properties: Sequence[str] = ("energy", "forces", "stress"),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        positions_np = np.asarray(self.atoms.get_positions(), dtype=float)
        box_np = np.asarray(self.atoms.cell.array, dtype=float)
        symbols = self.atoms.get_chemical_symbols()
        atom_count = len(symbols)
        if self._charges.shape != (atom_count,):
            raise ValueError(
                f"Charge vector contains {self._charges.size} values; expected {atom_count}."
            )
        try:
            atom_types = [self.type_map[item] for item in symbols]
            hardness = jnp.array([HARDNESS_BY_SYMBOL[item] for item in symbols])
            radii = jnp.array([QEQ_RADIUS_BY_SYMBOL[item] for item in symbols])
        except KeyError as exc:
            raise ValueError(f"Unsupported element in DP-QEq system: {exc.args[0]}") from exc

        dp_energy, dp_forces, dp_virial = self.dp.eval(
            positions_np.reshape(-1),
            box_np.reshape(-1),
            atom_types,
        )
        environment = self.environment.evaluate(positions_np, box_np, symbols)
        if environment.electronegativity.shape != (atom_count,):
            raise ValueError("Environment returned an invalid electronegativity vector.")
        if environment.external_forces.shape != (atom_count, 3):
            raise ValueError("Environment returned an invalid external-force array.")
        if environment.external_virial.shape != (3, 3):
            raise ValueError("Environment returned an invalid external-virial tensor.")

        update_qeq = (
            self._cached_qeq_energy is None
            or self._evaluation_count % self.qeq_update_interval == 0
        )
        if update_qeq:
            pairs = self.pair_builder.allocate(positions_np, box_np)
            positions = jnp.asarray(positions_np)
            box = jnp.asarray(box_np)
            chi = jnp.asarray(environment.electronegativity)
            initial = jnp.asarray(self._charges)
            optimized = solve_charges(
                initial,
                positions,
                box,
                pairs,
                radii,
                chi,
                hardness,
            )
            qeq_value, qeq_forces = qeq_energy_and_forces(
                optimized,
                positions,
                box,
                pairs,
                radii,
                chi,
                hardness,
            )
            qeq_virial = qeq_affine_virial(
                optimized,
                positions,
                box,
                pairs,
                radii,
                chi,
                hardness,
            )
            self._charges = np.asarray(optimized, dtype=float)
            if not np.all(np.isfinite(self._charges)):
                raise FloatingPointError("QEq optimization produced non-finite charges.")
            self._cached_qeq_energy = float(np.asarray(qeq_value))
            self._cached_qeq_forces = np.asarray(qeq_forces, dtype=float)
            self._cached_qeq_virial = np.asarray(qeq_virial, dtype=float)

        self._evaluation_count += 1
        total_energy = (
            float(np.asarray(dp_energy).reshape(-1)[0])
            + float(self._cached_qeq_energy)
            + float(environment.external_energy)
        )
        total_forces = (
            np.asarray(dp_forces, dtype=float).reshape(-1, 3)
            + np.asarray(self._cached_qeq_forces, dtype=float)
            + environment.external_forces
        )
        total_virial = (
            np.asarray(dp_virial, dtype=float).reshape(3, 3)
            + np.asarray(self._cached_qeq_virial, dtype=float)
            + environment.external_virial
        )
        self.results = {
            "energy": total_energy,
            "forces": total_forces,
            "stress": virial_to_ase_stress(total_virial, self.atoms.get_volume()),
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
    parser.add_argument(
        "--initial-charges",
        default="initial_charge_guess.txt",
        help="Optional initial QEq charge vector.",
    )
    parser.add_argument(
        "--pairs-max-shape",
        type=int,
        default=1_800_000,
        help="Padded QEq neighbor-list capacity.",
    )
    parser.add_argument(
        "--qeq-update-interval",
        type=int,
        default=3,
        help="Calculator evaluations between QEq optimizations.",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_arguments()
    parameters = parse_lammps_input(args.input)
    seed = resolve_seed(args.seed)
    state = load_restart_state(
        args.structure,
        parameters.dump_frequency,
        include_charge_files=True,
    )
    initial_charges = load_charge_guess(
        len(state.atoms),
        state.is_restart,
        initial_path=args.initial_charges,
    )
    calculator = DPQEqCalculator(
        model=args.model,
        initial_charges=initial_charges,
        environment=ConstantChargeEnvironment(),
        pairs_max_shape=args.pairs_max_shape,
        qeq_update_interval=args.qeq_update_interval,
    )
    completed = run_npt_simulation(
        state,
        calculator,
        parameters,
        seed,
        charge_getter=lambda: calculator.current_charges,
    )
    if completed:
        print("Simulation completed successfully.")
    else:
        print("Simulation stopped before the target step count; rerun to continue.")

if __name__ == "__main__":
    main()
