from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..io.structure import Crystal
from ..modes.base import Mode


@dataclass
class Trajectory:
    """A set of structures frozen along one mode direction, indexed by amplitude."""

    reference: Crystal
    mode: Mode
    amplitudes: np.ndarray          # (n_amp,) max atomic displacement [Angstrom]
    frames: list[Crystal]           # (n_amp,) distorted structures
    direction: np.ndarray           # (3N,) unit Cartesian displacement used
    weights: np.ndarray | None      # multiplet combination, if degenerate

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def displacement_field(self) -> np.ndarray:
        """(n_amp, N, 3) Cartesian displacements of every frame from reference."""
        ref = self.reference.cart_coords
        return np.array([f.cart_coords - ref for f in self.frames])


def _remove_com(direction: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Project out net (mass-weighted) centre-of-mass translation."""
    disp = direction.reshape(-1, 3)
    com = (masses[:, None] * disp).sum(0) / masses.sum()
    disp = disp - com
    return disp.reshape(-1)


def mode_direction(reference: Crystal, mode: Mode, partner=0) -> np.ndarray:
    """PhonoScatter normalization: max site displacement of one Å at Q = 1 Å."""
    if not 0 <= partner < mode.dim:
        raise ValueError(f"Partner must be between 0 and {mode.dim - 1}.")
    direction = _remove_com(mode.eigenvectors[partner], reference.masses * reference.occupancies)
    lengths = np.linalg.norm(direction.reshape(-1, 3), axis=1)
    if lengths.max() < 1e-12:
        raise ValueError("Mode direction is zero after translation removal.")
    return (direction / lengths.max()).reshape(-1, 3)


def harmonic_trajectory(reference, mode, amplitude, frequency, times_ps, partner=0):
    """Single-mode branch of PhonoScatter's prescribed harmonic trajectory."""
    coordinate = amplitude * np.cos(2 * np.pi * frequency * times_ps)
    direction = mode_direction(reference, mode, partner)
    frames = [reference.displaced(q * direction) for q in coordinate]
    return Trajectory(reference, mode, coordinate, frames, direction.ravel(), None)
