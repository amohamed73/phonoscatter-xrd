"""Symmetry-adapted zone-centre modes by numerical group projection.

Approach (projection-operator / Burnside averaging, done numerically so no
hard-coded character tables are required), decomposed **per Wyckoff orbit** --
the same notion of "symmetry-adapted displacement modes" used by ISODISTORT and
AMPLIMODES:

1. Build the 3N-dimensional mechanical representation of the space group at the
   Gamma point.  Each operation ``g = {R|t}`` acts on displacements by permuting
   atoms it maps together and rotating each displacement by the Cartesian
   rotation ``R_cart``.

2. For each Wyckoff orbit (a set of symmetry-equivalent atoms) the displacement
   subspace is invariant under the group.  Average a random symmetric operator
   over the group *within that orbit's subspace*; by Schur's lemma its
   eigenspaces are the orbit's irrep multiplets.  Doing this per orbit separates
   copies of the same irrep that live on different sites (e.g. the La, Mn and O
   T-type modes of a perovskite), which whole-cell averaging cannot do.

3. Each resulting multiplet is a symmetry-adapted *mode*, labelled by its
   Wyckoff site and degeneracy.  Its overlap with the uniform-translation
   subspace is recorded as ``acoustic_content`` so downstream code can remove
   rigid-translation admixture (the trajectory generator does this by default,
   keeping every distortion centre-of-mass preserving).

Caveat, stated honestly: when a single orbit carries an irrep with multiplicity
> 1, symmetry alone cannot fix a unique basis inside that block -- that requires
the dynamical matrix.  Such cases are flagged (``multiplicity``); the phonon
provider resolves them.
"""
from __future__ import annotations

import numpy as np

from ..io.structure import Crystal
from ..symmetry.analysis import SymmetryData, analyze
from .base import Mode, ModeProvider
from .mulliken import mulliken_label


def _atom_permutations(sym: SymmetryData, frac: np.ndarray, numbers: np.ndarray,
                       tol: float = 1e-3, occupancies=None) -> np.ndarray:
    """Permutation table: perm[g, i] = j means op g maps atom i onto atom j."""
    n_ops, n_atoms = sym.n_ops, len(frac)
    perm = np.full((n_ops, n_atoms), -1, int)
    from scipy.spatial import cKDTree
    # The mechanical representation is a sparse permutation of vector blocks.
    # Repeated all-atom sorting used to dominate large commensurate cells.
    frac = np.asarray(frac, float)
    labels = [(int(z), float(round(occ, 7))) for z, occ in zip(
        numbers, np.ones(n_atoms) if occupancies is None else occupancies)]
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    searches = [(np.asarray(indices), cKDTree(np.mod(frac[indices], 1.), boxsize=1.))
                for indices in groups.values()]
    for g in range(n_ops):
        moved = frac @ sym.rotations[g].T + sym.translations[g]
        # nearest-match with bijectivity: disordered structures can carry
        # split sites only ~0.001 A apart, so a naive "first atom within tol"
        # can map two atoms onto the same target and break the representation.
        taken = np.zeros(n_atoms, bool)
        # assign in order of match quality so ambiguous pairs resolve cleanly
        cand: list[tuple[float, int, int]] = []
        for indices, tree in searches:
            k = min(4, len(indices))
            distances, neighbors = tree.query(np.mod(moved[indices], 1.), k=k,
                                               distance_upper_bound=tol)
            distances = distances.reshape(len(indices), k)
            neighbors = neighbors.reshape(len(indices), k)
            rows, cols = np.where(np.isfinite(distances))
            cand.extend((float(distances[i, j]), int(indices[i]),
                         int(indices[neighbors[i, j]])) for i, j in zip(rows, cols))
        for _, i, j in sorted(cand):
            if perm[g, i] == -1 and not taken[j]:
                perm[g, i] = j
                taken[j] = True
        if (perm[g] == -1).any():
            missing = int(np.where(perm[g] == -1)[0][0])
            raise ValueError(f"Operation {g} maps atom {missing} onto no atom "
                             "(symprec too tight or structure not symmetric).")
    return perm


def _sparse_group_average(matrix, permutations, rotations):
    """Exact Reynolds average, without allocating dense D(g) matrices.

    Each D(g) has only one 3×3 rotation per source atom. Exploiting this
    structure avoids the old O(|G| (3n)^4) unoptimized einsum contraction.
    """
    n = permutations.shape[1]
    blocks = np.asarray(matrix).reshape(n, 3, n, 3)
    average = np.zeros_like(matrix)
    for perm, rotation in zip(permutations, rotations):
        rotated = np.einsum('ab,ibjc,dc->iajd', rotation, blocks, rotation,
                            optimize=True).reshape(3*n, 3*n)
        indices = (3*perm[:, None] + np.arange(3)).reshape(-1)
        average[np.ix_(indices, indices)] += rotated
    return average / len(permutations)


def _restricted_actions(vectors, permutations, rotations):
    """D(g) restricted to a candidate row basis; no full representation."""
    count, n = len(vectors), permutations.shape[1]
    vec = vectors.reshape(count, n, 3)
    actions = np.empty((len(permutations), count, count))
    for g, (perm, rotation) in enumerate(zip(permutations, rotations)):
        moved = np.empty_like(vec)
        moved[:, perm, :] = vec @ rotation.T
        actions[g] = vectors @ moved.reshape(count, -1).T
    return actions


def _refine_sparse(vecs, permutations, rotations, rng, tol, depth=0):
    """The same Schur decomposition refinement with sparse group actions."""
    m = len(vecs)
    if m == 1 or depth >= 4:
        return [vecs]
    actions = _restricted_actions(vecs, permutations, rotations)
    r0 = rng.standard_normal((m, m))
    r0 = .5*(r0+r0.T)
    average = np.einsum('gik,kl,gjl->ij', actions, r0, actions, optimize=True)/len(actions)
    vals, vec = np.linalg.eigh(.5*(average+average.T))
    groups = _cluster(vals, tol*max(np.ptp(vals), 1.))
    if len(groups) == 1:
        return [vecs]
    return [piece for group in groups for piece in _refine_sparse(
        vec[:, group].T @ vecs, permutations, rotations, rng, tol, depth+1)]


def _cartesian_rotations(sym: SymmetryData, lattice: np.ndarray) -> np.ndarray:
    """Cartesian rotation matrices for every symmetry operation."""
    Lt = lattice.T
    Lt_inv = np.linalg.inv(Lt)
    return np.array([Lt @ r @ Lt_inv for r in sym.rotations])


def _representation_matrices(sym: SymmetryData, lattice: np.ndarray,
                             perm: np.ndarray) -> np.ndarray:
    """The 3N x 3N Gamma representation matrices D(g), atom-major ordering."""
    n_ops = sym.n_ops
    n_atoms = perm.shape[1]
    dim = 3 * n_atoms
    r_cart_all = _cartesian_rotations(sym, lattice)
    D = np.zeros((n_ops, dim, dim))
    for g in range(n_ops):
        # u_cart' = L^T R L^{-T} u_cart  (fractional rotation -> Cartesian)
        r_cart = r_cart_all[g]
        for i in range(n_atoms):
            j = perm[g, i]
            D[g, 3 * j:3 * j + 3, 3 * i:3 * i + 3] = r_cart
    return D


def _translation_subspace(n_atoms: int) -> np.ndarray:
    """Orthonormal basis (3, 3N) of the three rigid Cartesian translations."""
    dim = 3 * n_atoms
    basis = np.zeros((3, dim))
    for a in range(3):
        basis[a, a::3] = 1.0
    return basis / np.sqrt(n_atoms)


def _label_from_dim(dim: int) -> str:
    return {1: "A/B (1d)", 2: "E (2d)", 3: "T (3d)"}.get(dim, f"{dim}d")


def _refine_multiplet(vecs: np.ndarray, sub: np.ndarray, rng,
                      tol: float, depth: int = 0) -> list[np.ndarray]:
    """Split accidental eigenvalue-degenerate merges of distinct irreps.

    A group-averaged random operator restricted to a TRUE irrep multiplet is a
    multiple of the identity (Schur), so its eigenvalues cannot split it.  But
    two different irreps can collide in eigenvalue by chance and get clustered
    together.  Averaging a fresh random operator *within* the candidate
    subspace splits such accidental mergers while leaving true multiplets
    intact.  Recurses until stable.
    """
    m = vecs.shape[0]
    if m == 1 or depth >= 4:
        return [vecs]
    # group action restricted to the candidate subspace (m x m orthogonal)
    Dg_sub = np.einsum("ik,gkl,jl->gij", vecs, sub, vecs)
    r0 = rng.standard_normal((m, m))
    r0 = 0.5 * (r0 + r0.T)
    avg = np.einsum("gik,kl,gjl->ij", Dg_sub, r0, Dg_sub) / len(Dg_sub)
    avg = 0.5 * (avg + avg.T)
    evals, evecs = np.linalg.eigh(avg)
    scale = max(np.ptp(evals), 1.0)
    groups = _cluster(evals, tol * scale)
    if len(groups) == 1:
        return [vecs]
    out: list[np.ndarray] = []
    for grp in groups:
        piece = evecs[:, grp].T @ vecs
        out.extend(_refine_multiplet(piece, sub, rng, tol, depth + 1))
    return out


def _cluster(sorted_vals: np.ndarray, tol: float) -> list[list[int]]:
    """Cluster indices of a sorted array into groups within ``tol``."""
    groups: list[list[int]] = []
    current = [0]
    for i in range(1, len(sorted_vals)):
        if sorted_vals[i] - sorted_vals[current[-1]] <= tol:
            current.append(i)
        else:
            groups.append(current)
            current = [i]
    groups.append(current)
    return groups


class SymmetryAdaptedModeProvider(ModeProvider):
    """Generate zone-centre symmetry-adapted distortion modes from group theory.

    Parameters
    ----------
    symprec : float
        Symmetry tolerance passed to spglib.
    degeneracy_tol : float
        Relative eigenvalue gap below which eigenvectors are treated as one
        degenerate multiplet.
    seed : int
        Seed for the random symmetric operator.
    drop_pure_acoustic : bool
        If True, discard any mode that is essentially a rigid translation
        (``acoustic_content`` ~ 1). Per-orbit modes are rarely fully acoustic;
        residual admixture is handled by the trajectory generator instead.
    """

    def __init__(self, symprec: float = 1e-4, degeneracy_tol: float = 1e-4,
                 seed: int = 0, drop_pure_acoustic: bool = True,
                 character_filter=None):
        self.symprec = symprec
        self.degeneracy_tol = degeneracy_tol
        self.seed = seed
        self.drop_pure_acoustic = drop_pure_acoustic
        self.character_filter = character_filter

    def get_modes(self, crystal: Crystal) -> list[Mode]:
        sym = analyze(crystal, symprec=self.symprec)
        perm = _atom_permutations(sym, crystal.frac_coords, crystal.numbers,
                                  occupancies=crystal.occupancies)
        # NOTE: the full 3N x 3N representation is NEVER built -- for a
        # 200-atom cell with 48 ops that is ~1.4 GB and crashes laptops.
        # Each orbit's small random operator is averaged using sparse atom
        # permutations and 3x3 rotations, with no dense D(g) even per orbit.
        r_cart_all = _cartesian_rotations(sym, crystal.lattice)
        n_ops = sym.n_ops
        dim = 3 * crystal.n_atoms
        trans = _translation_subspace(crystal.n_atoms)
        rng = np.random.default_rng(self.seed)
        # character of the polar vector (T1u-like) irrep, for IR-activity test
        chi_vec = np.array([np.trace(r) for r in _cartesian_rotations(sym, crystal.lattice)])

        # pure-translation ops (centred, non-primitive cells): a multiplet with
        # chi(t) != dim under these carries a NONZERO wavevector of the
        # primitive cell -- it only looks like Gamma in the folded setting.
        eye3 = np.eye(3, dtype=int)
        pure_trans = [g for g in range(n_ops)
                      if np.array_equal(sym.rotations[g], eye3)
                      and np.linalg.norm(sym.translations[g]
                                         - np.round(sym.translations[g])) > 1e-6]

        modes: list[Mode] = []
        idx = 0
        for orbit in _orbits(sym.equivalent_atoms):
            dofs = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in orbit])
            # Sparse orbit-restricted atom permutation, shape (n_ops, n_orb).
            pos_in_orbit = {a: t for t, a in enumerate(orbit)}
            n_orb = len(orbit)
            orbit_perm = np.array([[pos_in_orbit[j] for j in row]
                                   for row in perm[:, orbit]])
            m0 = rng.standard_normal((3*n_orb, 3*n_orb))
            m0 = 0.5 * (m0 + m0.T)
            m_sym = _sparse_group_average(m0, orbit_perm, r_cart_all)
            m_sym = 0.5 * (m_sym + m_sym.T)
            evals, evecs = np.linalg.eigh(m_sym)
            scale = max(np.ptp(evals), 1.0)
            multiplets: list[np.ndarray] = []
            for grp in _cluster(evals, self.degeneracy_tol * scale):
                cand = evecs[:, grp].T                        # (mult, 3n_orbit)
                multiplets.extend(
                    _refine_sparse(cand, orbit_perm, r_cart_all, rng, self.degeneracy_tol))
            for sub_vecs in multiplets:
                chi = np.trace(_restricted_actions(sub_vecs, orbit_perm, r_cart_all),
                               axis1=1, axis2=2)
                # A selected q is rejected BEFORE embedding its unused folded
                # partners into large dense full-cell displacement arrays.
                if self.character_filter is not None and not self.character_filter(chi, sym):
                    continue
                # embed back into the full 3N Cartesian space
                vecs = np.zeros((sub_vecs.shape[0], dim))
                vecs[:, dofs] = sub_vecs
                acoustic = float(np.sum((trans @ vecs.T) ** 2) / vecs.shape[0])
                if self.drop_pure_acoustic and acoustic > 0.999:
                    continue
                wy = sym.wyckoffs[orbit[0]]
                sp = crystal.symbols[orbit[0]]
                # characters from the orbit block (identical to the full-space
                # trace since the eigenvectors vanish outside this orbit)
                # folded (q != 0 in the primitive cell)?
                folded = any(abs(chi[g] - vecs.shape[0]) > 1e-3
                             for g in pure_trans)
                # IR-active iff the multiplet's irrep occurs in the polar vector
                # rep: character inner product <chi_mode, chi_vec> >= 1.
                # (Catches A2u/E1u in hexagonal, T1u in cubic, etc.)
                chi_raman = np.array([.5*(np.trace(r)**2+np.trace(r@r)) for r in r_cart_all])
                is_raman = (not folded) and float(np.mean(chi * chi_raman)) > .5
                is_polar = (not folded) and float(np.mean(chi * chi_vec)) > 0.5
                if folded:
                    irrep = f"{vecs.shape[0]}d folded (q≠0 in prim. cell)"
                else:
                    irrep = (mulliken_label(chi, r_cart_all, vecs.shape[0], axes=crystal.lattice)
                             or _label_from_dim(vecs.shape[0]))
                    if is_polar:
                        irrep += " polar/IR"
                modes.append(Mode(
                    index=idx,
                    eigenvectors=vecs,
                    label=f"{sp}({wy}) {irrep}",
                    frequency=None,
                    kind="optic",
                    characters={"chi": chi.round(3).tolist(),
                                "acoustic_content": acoustic,
                                "is_polar": bool(is_polar), "is_raman": bool(is_raman),
                                "irrep": irrep,
                                "wyckoff": wy, "species": sp},
                ))
                idx += 1

        # number repeated (site, irrep) copies so they can be told apart:
        # same-irrep copies on one orbit mix under the dynamical matrix, but as
        # symmetry-adapted basis vectors they are distinct patterns (#1, #2...)
        from collections import Counter
        totals = Counter(m.label for m in modes)
        seen: Counter = Counter()
        for m in modes:
            if totals[m.label] > 1:
                seen[m.label] += 1
                m.label = f"{m.label} #{seen[m.label]}"
        return modes


def _orbits(equivalent_atoms: np.ndarray) -> list[list[int]]:
    """Group atom indices by their symmetry-equivalence representative."""
    orbits: dict[int, list[int]] = {}
    for i, rep in enumerate(equivalent_atoms):
        orbits.setdefault(int(rep), []).append(i)
    return [orbits[k] for k in sorted(orbits)]
