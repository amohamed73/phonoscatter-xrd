"""Kinematic single-crystal X-ray structure factors from PhonoScatter."""
from __future__ import annotations

import json
import os

import numpy as np

from ..io.structure import Crystal


def _load_scattering_params() -> dict:
    import pymatgen.analysis.diffraction as diff
    path = os.path.join(os.path.dirname(diff.__file__), "atomic_scattering_params.json")
    with open(path) as fh:
        return json.load(fh)


_SCATTER = _load_scattering_params()
# constant in the International-Tables analytic form factor, as used by pymatgen
_ITAL_CONST = 41.78214
_WORK_ENTRIES = 2_000_000  # bounded reflection × atom (× time) temporaries
BRAGG_DOMAIN_TOL = 64 * np.finfo(float).eps  # dimensionless lambda*s roundoff


def bragg_geometry(s, wavelength: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(two_theta_degrees, physically_accessible)`` for each ``s``.

    ``s = |G_hkl|/2`` is finite and nonnegative, in inverse Angstrom;
    ``wavelength`` is a positive finite scalar in Angstrom. Invalid inputs
    raise ``ValueError``. The returned arrays have the shape of ``s``.

    Bragg's law requires ``wavelength*s <= 1``. An excess no larger than
    ``BRAGG_DOMAIN_TOL`` is treated as floating-point roundoff at the exact
    backscattering boundary (180 degrees). Larger excesses return a NaN angle
    and False mask, without dropping reciprocal-space reflection identities.
    This mask expresses wavelength accessibility only, not detector coverage
    or systematic absences. ``s == 0`` returns zero degrees (the direct beam).
    """
    if np.iscomplexobj(wavelength):
        raise ValueError('Wavelength must be a positive finite scalar.')
    wave = np.asarray(wavelength, dtype=float)
    if wave.ndim != 0 or not np.isfinite(wave) or wave <= 0:
        raise ValueError('Wavelength must be a positive finite scalar.')
    if np.iscomplexobj(s):
        raise ValueError('s must contain only finite nonnegative real values.')
    spacing = np.asarray(s, dtype=float)
    if not np.isfinite(spacing).all() or np.any(spacing < 0):
        raise ValueError('s must contain only finite nonnegative values.')
    with np.errstate(over="ignore"):
        argument = wave * spacing
    physically_accessible = argument <= 1.0 + BRAGG_DOMAIN_TOL
    bounded = np.where(physically_accessible, np.minimum(argument, 1.0), np.nan)
    two_theta = np.degrees(2.0 * np.arcsin(bounded))
    return np.asarray(two_theta), np.asarray(physically_accessible)


def _atomic_number(symbol: str) -> int:
    from pymatgen.core.periodic_table import Element
    return Element(symbol).Z


def form_factor(symbol: str, s: np.ndarray) -> np.ndarray:
    """X-ray atomic form factor f(s), s = sin(theta)/lambda [1/Angstrom].

    Uses the same analytic expression as pymatgen's ``XRDCalculator`` so results
    validate against it:  f = Z - 41.78214 * s^2 * sum_n a_n exp(-b_n s^2).
    """
    coeffs = _SCATTER[symbol]
    s2 = s ** 2
    correction = np.zeros_like(s, dtype=float)
    for a, b in coeffs:
        correction += a * np.exp(-b * s2)
    return _atomic_number(symbol) - _ITAL_CONST * s2 * correction


def generate_reflections(lattice: np.ndarray, sthl_max: float,
                         exclude_000: bool = True) -> np.ndarray:
    """All integer hkl with sin(theta)/lambda = |G_hkl|/2 <= ``sthl_max``."""
    recip = np.linalg.inv(lattice).T                 # rows b1,b2,b3 [1/Angstrom]
    g_max = 2.0 * sthl_max
    # h_i = G . a_i, so Cauchy-Schwarz bounds each index independently,
    # including skew cells. A cube based on the longest cell direction wastes
    # most candidates for layered crystals (and builds them one Python tuple
    # at a time). Preserve lexicographic h,k,l order with an integer grid.
    limits = np.ceil(g_max * np.linalg.norm(lattice, axis=1)).astype(int) + 1
    hkl = np.indices(tuple(2*limits+1), dtype=int).reshape(3,-1).T - limits
    g = hkl @ recip
    gnorm = np.linalg.norm(g, axis=1)
    keep = gnorm <= g_max
    if exclude_000:
        keep &= gnorm > 1e-8
    return hkl[keep]


class DiffractionObservable:
    """Neutral-atom X-ray form factors and occupancy-weighted kinematic scattering."""
    def __init__(self, wavelength: float = 1.5406):
        bragg_geometry(0.0, wavelength)
        self.wavelength = float(wavelength)

    def frame_frame(self, frame: Crystal, hkl: np.ndarray):
        """(F, g) for one frame using that frame's own lattice geometry.

        Fractional phases use the input CIF setting and site occupancies.
        """
        g = hkl @ frame.reciprocal
        s = np.linalg.norm(g, axis=1) / 2.0
        # Sum by element: form factors need one vector per element, not a
        # reflection × atom table. A large boundary cell used to allocate
        # several multi-GB arrays here, multiplied by every frame worker.
        total = np.zeros(len(hkl), complex)
        symbols = np.asarray(frame.symbols)
        for symbol in dict.fromkeys(frame.symbols):
            atoms = np.flatnonzero(symbols == symbol)
            chunk = max(1, _WORK_ENTRIES//max(1,len(atoms)))
            weighted_sum = np.empty(len(hkl), complex)
            for first in range(0,len(hkl),chunk):
                last = min(first+chunk,len(hkl))
                phase = np.exp(2j*np.pi*(hkl[first:last] @ frame.frac_coords[atoms].T))
                weighted_sum[first:last] = phase @ frame.occupancies[atoms]
            total += form_factor(symbol,s)*weighted_sum
        return total,g
