"""Space-group symmetry analysis via spglib.

Provides the symmetry operations (in the *given* cell's basis) that the
symmetry-adapted mode provider turns into the zone-centre distortion basis, plus
a human-readable summary of the structure's symmetry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import spglib

from ..io.structure import Crystal


@dataclass
class SymmetryData:
    """Symmetry information for a crystal, in its own (input) cell basis."""

    international: str          # e.g. "Pm-3m"
    number: int                # space-group number
    hall_number: int
    rotations: np.ndarray      # (n_ops, 3, 3) integer, fractional basis
    translations: np.ndarray   # (n_ops, 3), fractional
    wyckoffs: list[str]
    equivalent_atoms: np.ndarray

    @property
    def n_ops(self) -> int:
        return len(self.rotations)

    def summary(self) -> str:
        return (
            f"Space group: {self.international} (No. {self.number}), "
            f"{self.n_ops} symmetry operations; "
            f"Wyckoff sites: {', '.join(self.wyckoffs)}"
        )


def analyze(crystal: Crystal, symprec: float = 1e-4) -> SymmetryData:
    """Run spglib on a :class:`Crystal` and return :class:`SymmetryData`."""
    cell = crystal.spglib_cell()
    dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if dataset is None:
        raise ValueError(
            'Symmetry analysis could not identify a valid periodic structure. '
            'Check for coincident duplicate sites, a singular unit cell, or inconsistent '
            'split-site coordinates in the CIF. Partial occupancy alone is supported.')
    # spglib >=2.5 returns a dataclass; older returns a dict. Support both.
    get = (lambda k: getattr(dataset, k)) if not isinstance(dataset, dict) else dataset.__getitem__
    return SymmetryData(
        international=get("international"),
        number=int(get("number")),
        hall_number=int(get("hall_number")),
        rotations=np.array(get("rotations"), int),
        translations=np.array(get("translations"), float),
        wyckoffs=list(get("wyckoffs")),
        equivalent_atoms=np.array(get("equivalent_atoms"), int),
    )
