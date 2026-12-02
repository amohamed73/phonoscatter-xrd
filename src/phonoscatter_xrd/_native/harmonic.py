"""Prescribed harmonic trajectory code from phonoscatter.trajectory.multimode."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..io.structure import Crystal
from ..modes.base import Mode

def _remove_com(direction: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Project out net (mass-weighted) centre-of-mass translation."""
    disp = direction.reshape(-1, 3)
    com = (masses[:, None] * disp).sum(0) / masses.sum()
    disp = disp - com
    return disp.reshape(-1)


@dataclass
class MultiModeTrajectory:
    """Observable-compatible structures, with explicit multi-mode coordinates.

    ``amplitudes`` is the existing observable frame index: time in ps when
    available, otherwise sequential frame numbers. It is **not** a total
    displacement amplitude. Use ``mode_coordinates`` for physical Q_i values.
    """

    reference: Crystal
    modes: tuple[Mode, ...]
    mode: Mode
    amplitudes: np.ndarray
    frames: list[Crystal]
    directions: np.ndarray
    mode_coordinates: np.ndarray
    times_ps: np.ndarray | None
    mode_weights: tuple[np.ndarray | None, ...]
    mass_matrix: np.ndarray
    provenance: dict = field(default_factory=dict)
    velocities_angstrom_per_ps: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def displacement_field(self) -> np.ndarray:
        return (self.mode_coordinates @ self.directions).reshape(
            len(self), self.reference.n_atoms, 3)

def _mode_weights(modes: Sequence[Mode], weights) -> tuple:
    if weights is None:
        return (None,) * len(modes)
    if len(weights) != len(modes):
        raise ValueError("Provide one partner-weight vector (or None) per mode.")
    result = []
    for mode, value in zip(modes, weights):
        if value is None:
            result.append(None)
            continue
        value = np.asarray(value, float)
        if value.shape != (mode.dim,) or not np.isfinite(value).all():
            raise ValueError(f"Partner weights for {mode.label} must have shape ({mode.dim},) and be finite.")
        result.append(value.copy())
    return tuple(result)


def normalized_directions(reference: Crystal, modes: Sequence[Mode],
                          weights=None, remove_translation: bool = True) -> np.ndarray:
    """Return (n_modes, 3N) Cartesian directions with max-atom normalization.

    ``weights`` is one multiplet partner-weight vector (or None) per mode.
    Atomic ordering cannot be inferred from eigenvectors; the caller must
    supply modes built on ``reference`` or the identical ordered atom basis.
    """
    modes = tuple(modes)
    if not modes:
        raise ValueError("Select at least one displacement mode.")
    masses = np.asarray(reference.masses, float)
    if masses.shape != (reference.n_atoms,) or not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Reference atomic masses must be finite and positive.")
    partner_weights = _mode_weights(modes, weights)
    result = []
    for mode, partner in zip(modes, partner_weights):
        if mode.kind == "strain":
            raise ValueError("Multi-mode coordinates currently support atomic displacement modes, not strain modes.")
        vectors = np.asarray(mode.eigenvectors, float)
        if vectors.ndim != 2 or vectors.shape[0] == 0 or vectors.shape[1] != 3 * reference.n_atoms:
            raise ValueError("Every mode must share the reference cell and ordered atom basis (3N components).")
        if not np.isfinite(vectors).all():
            raise ValueError("Mode displacement vectors must be finite.")
        direction = vectors[0].copy() if partner is None else partner @ vectors
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("Mode direction or partner combination is zero.")
        direction /= norm
        if remove_translation:
            direction = _remove_com(direction, masses*reference.occupancies)
        peak = np.linalg.norm(direction.reshape(-1, 3), axis=1).max()
        if not np.isfinite(peak) or peak < 1e-12:
            raise ValueError("Mode direction is zero after translation removal.")
        result.append(direction / peak)
    return np.asarray(result)


def _time_grid(times_ps, *, integration=False) -> np.ndarray:
    times = np.asarray(times_ps, float)
    minimum = 2 if integration else 1
    if times.ndim != 1 or len(times) < minimum or not np.isfinite(times).all():
        raise ValueError(f"times_ps must be a finite one-dimensional array with at least {minimum} samples.")
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        raise ValueError("times_ps must be strictly increasing.")
    return times.copy()


def _vector(value, n: int, name: str, *, positive=False) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must contain real values, not complex frequencies or coordinates.")
    array = np.asarray(value, float)
    if array.shape != (n,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain {n} finite values.")
    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must be positive real values.")
    return array


def build_multimode_trajectory(reference: Crystal, modes: Sequence[Mode],
                              coordinates, weights=None, times_ps=None,
                              remove_translation: bool = True,
                              provenance: dict | None = None) -> MultiModeTrajectory:
    """Freeze arbitrary simultaneous Q_i coordinates into a common crystal.

    ``coordinates`` has shape (n_frames, n_modes); a vector of n_modes values
    creates one frame. Negative Q values encode reversal of a direction.
    Duplicate/dependent modes are allowed for prescribed superpositions.
    """
    modes = tuple(modes)
    partner_weights = _mode_weights(modes, weights)
    directions = normalized_directions(reference, modes, partner_weights, remove_translation)
    coordinates = np.asarray(coordinates, float)
    if coordinates.ndim == 1:
        coordinates = coordinates[None, :]
    if (coordinates.ndim != 2 or coordinates.shape[1] != len(modes)
            or len(coordinates) == 0 or not np.isfinite(coordinates).all()):
        raise ValueError("coordinates must have finite shape (n_frames, n_modes).")
    coordinates = coordinates.copy()
    times = None if times_ps is None else _time_grid(times_ps)
    if times is not None and len(times) != len(coordinates):
        raise ValueError("times_ps and coordinates must contain the same number of frames.")
    displacements = coordinates @ directions
    if not np.isfinite(displacements).all():
        raise ValueError("Superposition produced non-finite atomic displacements.")
    frames = [reference.displaced(displacement) for displacement in displacements]
    atom_masses = np.repeat(np.asarray(reference.masses, float), 3)
    mass_matrix = (directions * atom_masses) @ directions.T
    metadata = dict(provenance or {})
    metadata.update(
        trajectory_type="multimode", coordinate_units="Angstrom",
        normalization="per-mode maximum atomic displacement after optional COM removal",
        frame_axis="time_ps" if times is not None else "frame_index",
        mode_labels=[mode.label for mode in modes],
        mode_indices=[mode.index for mode in modes],
        remove_translation=bool(remove_translation),
        basis_assumption="all modes share the reference lattice and ordered atom basis",
    )
    combined = Mode(index=-1, eigenvectors=directions.copy(),
                    label=" + ".join(mode.label for mode in modes), kind="multimode",
                    characters={"component_indices": metadata["mode_indices"]})
    return MultiModeTrajectory(
        reference=reference, modes=modes, mode=combined,
        amplitudes=times.copy() if times is not None else np.arange(len(frames), dtype=float),
        frames=frames, directions=directions, mode_coordinates=coordinates,
        times_ps=times, mode_weights=partner_weights, mass_matrix=mass_matrix,
        provenance=metadata,
    )


def build_harmonic_trajectory(reference: Crystal, modes: Sequence[Mode],
                             amplitudes, frequencies_thz, phases_rad, times_ps,
                             weights=None, remove_translation: bool = True) -> MultiModeTrajectory:
    """Prescribe Q_i(t) = A_i cos(2 pi f_i t + phi_i), t in ps and f in THz.

    This is coherent kinematics, not evidence of anharmonic interactions.
    Relative phase is constant for equal frequencies; different frequencies
    accumulate relative phase even if their initial phases are specified.
    The independent-oscillator interpretation requires actual mass-orthogonal
    normal modes. Symmetry-adapted patterns alone do not establish that.
    """
    modes = tuple(modes)
    n_modes = len(modes)
    amplitudes = _vector(amplitudes, n_modes, "amplitudes")
    frequencies = _vector(frequencies_thz, n_modes, "frequencies_thz", positive=True)
    phases = _vector(phases_rad, n_modes, "phases_rad")
    times = _time_grid(times_ps)
    arguments = times[:, None] * (2 * np.pi * frequencies) + phases
    coordinates = amplitudes * np.cos(arguments)
    trajectory = build_multimode_trajectory(
        reference, modes, coordinates, weights, times, remove_translation,
        provenance={"dynamics": "prescribed_harmonic", "frequencies_thz": frequencies.tolist(),
                    "phases_rad": phases.tolist(), "amplitudes_angstrom": amplitudes.tolist(),
                    "coupling": "none; prescribed coherent coordinates"},
    )
    trajectory.velocities_angstrom_per_ps = -amplitudes * (2 * np.pi * frequencies) * np.sin(arguments)
    return trajectory
