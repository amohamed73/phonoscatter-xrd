from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..io.structure import Crystal
from ..modes.base import Mode

try:
    from phonoscatter.trajectory.multimode import build_harmonic_trajectory, normalized_directions
except ModuleNotFoundError as error:
    if error.name != "phonoscatter":
        raise
    from .._native.harmonic import build_harmonic_trajectory, normalized_directions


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


def _weights(mode, partner):
    if not 0 <= partner < mode.dim:
        raise ValueError(f"Partner must be between 0 and {mode.dim - 1}.")
    return [np.eye(mode.dim)[partner]]


def mode_direction(reference: Crystal, mode: Mode, partner=0) -> np.ndarray:
    direction, = normalized_directions(reference, [mode], _weights(mode, partner))
    return direction.reshape(-1, 3)


def harmonic_trajectory(reference, mode, amplitude, frequency, times_ps, partner=0):
    """Expose one coordinate of the desktop harmonic trajectory to the XRD CLI."""
    result = build_harmonic_trajectory(reference, [mode], [amplitude], [frequency],
                                       [0.0], times_ps, weights=_weights(mode, partner))
    return Trajectory(reference, mode, result.mode_coordinates[:, 0], result.frames,
                      result.directions[0], result.mode_weights[0])
