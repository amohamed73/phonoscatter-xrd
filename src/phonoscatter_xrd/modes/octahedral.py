"""Symmetry-adapted octahedral *distortion coordinates*, without a force model.

A seed rotates one metal--ligand cage infinitesimally. Shared ligands have one
periodic displacement: conflicting cage requests are reconciled by least
squares (their mean), not by duplicating atoms. The resulting rotation-seeded
space is decomposed under the reference crystal's symmetry. These are useful
geometric coordinates, not computed phonons or reproductions of published
normal modes. Their finite-amplitude straight-line paths need not be rigid.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..io.structure import Crystal, disorder_compatible
from ..symmetry.analysis import analyze
from .base import Mode, ModeProvider
from .mulliken import mulliken_label
from .symmetry_adapted import (_atom_permutations, _cartesian_rotations,
                               _cluster, _refine_multiplet)


@dataclass(frozen=True)
class OctahedralCage:
    center: int
    ligands: tuple[int, ...]
    images: np.ndarray
    bonds: np.ndarray                 # ligand image minus center, Angstrom


def _species(crystal, center, ligand):
    present = set(crystal.symbols)
    if center is None:
        center = next((x for x in ('Pb', 'Sn', 'Ti', 'Mn', 'Fe', 'Ni', 'Co',
                                   'Zr', 'Hf', 'V', 'Cr', 'Nb', 'Ta') if x in present), None)
    if ligand is None:
        ligand = next((x for x in ('I', 'Br', 'Cl', 'F', 'O') if x in present), None)
    if center not in present or ligand not in present or center == ligand:
        raise ValueError('Octahedral distortions need a metal center and a distinct '
                         'ligand species present in the structure (for example Pb and I).')
    return center, ligand


def _has_opposite_pairs(unit):
    """Loose octahedral geometry gate; rejects planar sixfold coordination."""
    def match(indices):
        if not indices:
            return True
        first, *rest = indices
        return any(np.linalg.norm(unit[first] + unit[j]) < .85 and
                   match([k for k in rest if k != j]) for j in rest)
    return (np.linalg.svd(unit, compute_uv=False)[-1] > .6 and
            match(list(range(6))))


def find_octahedra(crystal: Crystal, center=None, ligand=None,
                    cutoff: float | None = None) -> list[OctahedralCage]:
    """Find isolated sixfold first shells, including periodic ligand images.

    With no cutoff the nearest six ligands must have comparable bond lengths,
    three approximate opposite pairs, and be separated from the seventh.
    The automatic search radius is 6 Angstrom. A supplied cutoff selects the
    first shell explicitly and must contain exactly six ligand neighbors.
    Explicit CIF disorder assemblies are respected: each alternative metal
    coordinates its own group and any common ligands. All alternatives remain
    separate, occupancy-weighted scattering sites; no ordered realization is
    inferred. Atom ordering, cell and occupancies are never changed.
    """
    from pymatgen.core import Structure
    center, ligand = _species(crystal, center, ligand)
    if cutoff is not None and (not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError('Octahedral neighbor cutoff must be finite and positive.')
    radius = float(cutoff) if cutoff is not None else 6.
    structure = Structure(crystal.lattice, crystal.symbols, crystal.frac_coords)
    cages = []
    failed = []
    for i, symbol in enumerate(crystal.symbols):
        if symbol != center:
            continue
        candidates = sorted((n for n in structure.get_neighbors(structure[i], radius)
                             if crystal.symbols[int(n.index)] == ligand
                             and disorder_compatible(crystal, i, int(n.index))),
                            key=lambda n: (round(float(n.nn_distance), 10), int(n.index), tuple(n.image)))
        if len(candidates) < 6 or (cutoff is not None and len(candidates) != 6):
            failed.append(i)
            continue
        distances = np.array([n.nn_distance for n in candidates])
        if (distances[0] < .1 or distances[5] > 1.5 * distances[0] or
                (len(distances) > 6 and distances[6] < 1.12 * distances[5])):
            failed.append(i)
            continue
        shell = candidates[:6]
        images = np.asarray([n.image for n in shell], int)
        indices = tuple(int(n.index) for n in shell)
        bonds = (crystal.frac_coords[list(indices)] + images - crystal.frac_coords[i]) @ crystal.lattice
        if not _has_opposite_pairs(bonds / np.linalg.norm(bonds, axis=1)[:, None]):
            failed.append(i)
            continue
        cages.append(OctahedralCage(i, indices, images, bonds))
    if not cages:
        raise ValueError(f'No sixfold {center}{ligand}6 cages found. Check the CIF geometry '
                         'or specify a first-shell neighbor cutoff. Split alternatives need '
                         'CIF disorder assembly/group tags to identify compatible cages; '
                         'do not fill all split positions. No force model was run.')
    if failed:
        raise ValueError(f'{center}{ligand}6 cages could not be identified at atom indices '
                         f'{failed}. A consistent complete cage set is needed for symmetry projection.')
    return cages


def describe_octahedral_motion(crystal: Crystal, displacement, cages=None,
                                center=None, ligand=None) -> dict:
    """Fit infinitesimal rotations to metal-relative bond displacements.

    ``displacement`` is a Cartesian N-by-3 (or 3N) field in Angstrom. The fitted
    rotation vectors are in radians. ``rotation_fit_fraction`` is the fraction
    of summed bond-displacement squared explained by cage rotations;
    ``rigidity_residual`` is the unexplained RMS fraction (0 means tangent to
    a rigid rotation). These describe the field, not an energy or frequency.
    """
    u = np.asarray(displacement, float)
    if u.size != 3 * crystal.n_atoms or not np.isfinite(u).all():
        raise ValueError('Octahedral motion requires one finite Cartesian displacement per atom.')
    u = u.reshape(crystal.n_atoms, 3)
    cages = find_octahedra(crystal, center, ligand) if cages is None else cages
    if not cages:
        raise ValueError('At least one octahedral cage is needed to describe its motion.')
    rotations, residual, fitted, total, radial = [], 0., 0., 0., 0.
    for cage in cages:
        # A @ omega = omega cross r, with one 3-vector per bond.
        a = np.stack([np.cross(axis, cage.bonds).reshape(-1) for axis in np.eye(3)], axis=1)
        relative = u[list(cage.ligands)] - u[cage.center]
        omega = np.linalg.lstsq(a, relative.reshape(-1), rcond=None)[0]
        fit = (a @ omega).reshape(-1, 3)
        rotations.append(omega)
        residual += float(np.sum((relative - fit)**2))
        fitted += float(np.sum(fit**2))
        total += float(np.sum(relative**2))
        unit = cage.bonds / np.linalg.norm(cage.bonds, axis=1)[:, None]
        radial += float(np.sum(np.sum(relative * unit, axis=1)**2))
    rotations = np.asarray(rotations)
    axes = crystal.lattice / np.linalg.norm(crystal.lattice, axis=1)[:, None]
    overlap = np.sum((rotations @ axes.T)**2, axis=0)
    fractions = overlap / overlap.sum() if overlap.sum() > 1e-28 else np.zeros(3)
    centers = [c.center for c in cages]
    ligand_indices = sorted({j for c in cages for j in c.ligands})
    organic = np.array([s in ('C', 'N', 'H') for s in crystal.symbols])
    norm = float(np.sum(u**2))
    return {'cage_count': len(cages), 'center_indices': centers,
            'ligand_indices': ligand_indices,
            'rotation_vectors_rad': rotations.tolist(),
            'rotation_fit_fraction': float(np.clip(fitted / total, 0, 1)) if total > 1e-28 else 0.,
            'rigidity_residual': float(np.sqrt(max(0, residual / total))) if total > 1e-28 else 0.,
            'radial_fraction': float(radial / total) if total > 1e-28 else 0.,
            'axis_fractions': dict(zip(('a', 'b', 'c'), map(float, fractions))),
            'organic_displacement_fraction': float(np.sum(u[organic]**2) / norm) if norm else 0.,
            'description': 'Infinitesimal cage-rotation least-squares fit to relative bond motion; '
                           'not a force-derived phonon or finite-angle rigidity guarantee.'}


def _apply(vectors, permutation, rotation):
    # vectors has rows of atom-major displacement patterns.
    fields = vectors.reshape(len(vectors), -1, 3)
    moved = np.empty_like(fields)
    moved[:, permutation] = fields @ rotation.T
    return moved.reshape(vectors.shape)


def _canonical_rows(vectors):
    """Stable signs, never interpreted as physical polarization phases."""
    vectors = vectors.copy()
    for v in vectors:
        pivot = int(np.argmax(abs(v)))
        if v[pivot] < 0:
            v *= -1
    return vectors


class OctahedralModeProvider(ModeProvider):
    """A geometry-only, symmetry-verified rotation-like octahedral basis.

    Defaults prefer Pb/I when present, then other common octahedral metals and
    halides/oxygen. Frequencies must be supplied phenomenologically by the user
    or obtained from an actual dynamical matrix. Same-irrep copies may mix.
    """
    def __init__(self, center=None, ligand=None, cutoff=None, symprec=1e-4):
        self.center, self.ligand = center, ligand
        self.cutoff, self.symprec = cutoff, symprec

    def get_modes(self, crystal: Crystal) -> list[Mode]:
        center, ligand = _species(crystal, self.center, self.ligand)
        cages = find_octahedra(crystal, center, ligand, self.cutoff)
        sym = analyze(crystal, symprec=self.symprec)
        permutations = _atom_permutations(sym, crystal.frac_coords, crystal.symmetry_types)
        rotations = _cartesian_rotations(sym, crystal.lattice)
        n, c = crystal.n_atoms, len(cages)
        counts = np.zeros(n)
        for cage in cages:
            np.add.at(counts, list(cage.ligands), crystal.occupancies[cage.center])
        moving = counts > 0
        seeds = np.zeros((3*c, n, 3))
        axes = crystal.lattice / np.linalg.norm(crystal.lattice, axis=1)[:, None]
        for j, cage in enumerate(cages):
            for axis in range(3):
                np.add.at(seeds[3*j+axis], list(cage.ligands),
                          crystal.occupancies[cage.center] * np.cross(axes[axis], cage.bonds))
        # One displacement for every shared ligand minimizes the summed squared
        # disagreement with all cage requests, including each periodic image.
        seeds[:, moving] /= counts[moving][None, :, None]
        # Keep the whole-cell center of mass fixed without moving the organic
        # atoms or metal centers. Projection commutes with crystal symmetry.
        weights = crystal.masses[moving] * crystal.occupancies[moving]
        seeds[:, moving] -= (np.sum(seeds[:, moving] * weights[None, :, None], axis=1)
                             / weights.sum())[:, None, :]
        seeds = seeds.reshape(3*c, 3*n)
        _, singular, basis = np.linalg.svd(seeds, full_matrices=False)
        rank = int(np.sum(singular > max(float(singular[0]), 1.) * 1e-9))
        if rank == 0:
            raise ValueError('This cell has no nonzero periodic octahedral rotation-like coordinate. '
                             'Shared corners can forbid Gamma tilts; use a suitable larger cell.')
        basis = basis[:rank]
        transformed = np.asarray([_apply(basis, p, r) for p, r in zip(permutations, rotations)])
        sub = np.einsum('ik,gjk->gij', basis, transformed)
        # D action on basis rows is sub.T @ basis.
        closure = float(np.max(np.linalg.norm(transformed - np.einsum('gji,jk->gik', sub, basis), axis=2)))
        if closure > 1e-6:
            raise ValueError(f'The detected cage basis is not closed under crystal symmetry '
                             f'(residual {closure:.3g}). Check symmetry tolerance and neighbor shells.')
        # The positive seed covariance keeps lattice-axis character when the
        # symmetry allows it; group averaging produces invariant eigenspaces.
        coordinates = seeds @ basis.T
        preference = np.tile([1., 2., 4.], c) * np.repeat(1 + .017*np.arange(c), 3)
        m0 = (coordinates.T * preference) @ coordinates
        avg = np.einsum('gik,kl,gjl->ij', sub, m0, sub) / len(sub)
        values, vectors = np.linalg.eigh((avg + avg.T)/2)
        multiplets = []
        rng = np.random.default_rng(0)
        for indices in _cluster(values, max(np.ptp(values), 1.) * 1e-8):
            multiplets.extend(_refine_multiplet(vectors[:, indices].T, sub, rng, 1e-8))
        modes = []
        chi_vec = np.trace(rotations, axis1=1, axis2=2)
        chi_raman = np.array([.5*(np.trace(r)**2+np.trace(r@r)) for r in rotations])
        pure_translations = [i for i, (r, t) in enumerate(zip(sym.rotations, sym.translations))
                             if np.array_equal(r, np.eye(3, dtype=int)) and
                             np.linalg.norm(t - np.round(t)) > 1e-6]
        for piece in multiplets:
            displacement = _canonical_rows(piece @ basis)
            chi = np.array([np.trace(piece @ d @ piece.T) for d in sub])
            folded = any(abs(chi[i] - len(piece)) > 1e-5 for i in pure_translations)
            irrep = (f'{len(piece)}d folded' if folded else
                     mulliken_label(chi, rotations, len(piece), axes=crystal.lattice) or f'{len(piece)}d')
            summaries = [describe_octahedral_motion(crystal, v, cages) for v in displacement]
            fractions = {a: float(np.mean([s['axis_fractions'][a] for s in summaries])) for a in 'abc'}
            dominant = [a for a in 'abc' if fractions[a] >= .18]
            axis_label = '/'.join(dominant) or 'mixed'
            residual = float(np.mean([s['rigidity_residual'] for s in summaries]))
            rotational = float(np.mean([s['rotation_fit_fraction'] for s in summaries]))
            geometry_label = (f'{axis_label}-axis rotation-like' if rotational >= .8 else
                              f'{axis_label}-axis rotation + cage deformation')
            projected = np.array([_apply(displacement, p, r) for p, r in zip(permutations, rotations)])
            leakage = max(float(np.linalg.norm(v - (v @ displacement.T) @ displacement)) for v in projected)
            if leakage > 1e-6:
                raise ValueError('An octahedral distortion multiplet failed the symmetry-closure check.')
            modes.append(Mode(len(modes), displacement,
                f'{center}{ligand}6 {irrep} · {geometry_label}', None, 'optic',
                {'source': 'octahedral', 'irrep': irrep, 'species': ligand,
                 'center_species': center, 'ligand_species': ligand,
                 'chi': chi.tolist(), 'is_polar': bool(not folded and np.mean(chi*chi_vec) > .5),
                 'is_raman': bool(not folded and np.mean(chi*chi_raman) > .5),
                 'folded_from_primitive_cell': folded,
                 'symmetry_verified': True, 'symmetry_residual': leakage,
                 'cage_count': len(cages), 'center_indices': [v.center for v in cages],
                 'average_structure': bool(np.any(np.abs(crystal.occupancies - 1.) > 1e-7)),
                 'disorder_groups_retained': bool(any(crystal.disorder_groups)),
                 'axis_fractions': fractions, 'rigidity_residual': residual,
                 'rotation_fit_fraction': rotational,
                 'partner_labels': [f'{axis_label}-axis component {j+1} of {len(piece)}' for j in range(len(piece))],
                 'octahedral_motion': summaries,
                 'frequency_provenance': 'Not calculated; geometry and symmetry only.',
                 'model_note': 'Organic atoms and metal centers fixed. Shared-ligand requests are '
                               'occupancy-weighted and averaged, so cages can deform. Explicit '
                               'CIF disorder alternatives are retained, not simultaneously occupied '
                               'atoms in an ordered crystal. This is a symmetry-adapted geometric '
                               'basis, not a calculated phonon or a published-mode reproduction.'}))
        modes.sort(key=lambda m: (not m.characters['is_raman'], m.characters['irrep'],
                                  m.label, m.characters['rigidity_residual']))
        from collections import Counter
        totals = Counter(m.label for m in modes)
        seen = Counter()
        for index, mode in enumerate(modes):
            mode.index = index
            seen[mode.label] += 1
            if totals[mode.label] > 1:
                mode.label += f' #{seen[mode.label]}'
        return modes
