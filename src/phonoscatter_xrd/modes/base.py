"""Zone-centre displacement multiplets from PhonoScatter."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..io.structure import Crystal


@dataclass
class Mode:
    """A zone-centre distortion mode (possibly degenerate).

    Attributes
    ----------
    index : int
        Sequential index within the provider's output.
    eigenvectors : np.ndarray
        (dim, 3N) orthonormal Cartesian displacement vectors, atom-major.
        ``dim`` is the degeneracy of the mode.
    label : str
        Human-readable label (irrep name when known, else a signature).
    frequency : float | None
        Phonon frequency [THz] if the provider computed one, else ``None``
        (symmetry-adapted modes carry no energetics).
    kind : str
        "optic", "acoustic", or "strain".
    characters : dict
        Optional character values keyed by operation index, for irrep matching.
    """

    index: int
    eigenvectors: np.ndarray
    label: str
    frequency: float | None = None
    kind: str = "optic"
    characters: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return self.eigenvectors.shape[0]

    def direction(self, weights: np.ndarray | None = None) -> np.ndarray:
        """A single normalized (3N,) displacement direction within the multiplet.

        For a degenerate mode the physical distortion depends on the chosen
        order-parameter direction; ``weights`` selects a combination of the
        partner functions (default: the first partner).
        """
        if weights is None:
            vec = self.eigenvectors[0]
        else:
            weights = np.asarray(weights, float)
            vec = weights @ self.eigenvectors
        return vec / np.linalg.norm(vec)


class ModeProvider:
    """Abstract base class for zone-centre mode providers."""

    def get_modes(self, crystal: Crystal) -> list[Mode]:  # pragma: no cover
        raise NotImplementedError
