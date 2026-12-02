"""Read the primitive crystal and analytic Γ phonons from one saved Phonopy model."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from ..io.structure import Crystal
from ..symmetry.analysis import analyze
from .base import Mode
from .mulliken import mulliken_label
from .symmetry_adapted import (_atom_permutations, _cartesian_rotations,
                               _representation_matrices, _refine_multiplet)

_MAX_MODEL_BYTES = 128 * 1024 * 1024
THZ_TO_CM1 = 33.35641

def _same_order(first, second):
    """Compare cells in their native units, allowing only periodic wrapping."""
    if first is None or second is None or len(first) != len(second):
        return False
    if list(first.symbols) != list(second.symbols):
        return False
    if not np.allclose(first.cell, second.cell, rtol=1.e-9, atol=1.e-8):
        return False
    if not np.allclose(first.masses, second.masses, rtol=1.e-6, atol=1.e-6):
        return False
    delta = first.scaled_positions-second.scaled_positions
    delta -= np.round(delta)
    return bool(np.allclose(delta, 0., rtol=0, atol=1.e-8))


def _reconstruct_phonopy_bytes(raw, *, source_name):
    """Reconstruct only this frozen YAML and validate its native atom basis."""
    if not isinstance(raw, bytes):
        raise ValueError('Phonopy source must be frozen YAML bytes.')
    if len(raw) > _MAX_MODEL_BYTES:
        raise ValueError('Phonopy file exceeds 128 MB; use a smaller self-contained model.')
    import yaml
    try:
        document = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError('Invalid Phonopy YAML: '+str(exc)) from exc
    if not isinstance(document, dict) or not document.get('unit_cell'):
        raise ValueError('Import a phonopy_params.yaml containing the crystal and embedded force constants. '
                         'qpoints.yaml alone lacks the atom identities/order needed for a safe import.')
    if not isinstance(document.get('force_constants'), dict):
        raise ValueError('This YAML has no embedded force constants. Export the completed Phonopy model '
                         'with phonon.save(filename="phonopy_params.yaml", settings={"force_constants": True}). '
                         'This importer does not calculate forces or guess a FORCE_CONSTANTS file.')
    # Read the YAML itself, never phonopy.load's fallback FORCE_SETS/BORN files
    # from the current directory. No force calculator or FC projection is run.
    from phonopy import Phonopy
    from phonopy.interface.phonopy_yaml import PhonopyYaml
    with tempfile.TemporaryDirectory(prefix='phonoscatter-phonopy-') as folder:
        isolated = Path(folder)/'phonopy_params.yaml'
        isolated.write_bytes(raw)
        saved = PhonopyYaml()
        saved.read(isolated)
    if saved.unitcell is None or saved.force_constants is None:
        raise ValueError('Phonopy YAML must contain its own unit cell and force constants.')
    if not np.isfinite(saved.force_constants).all():
        raise ValueError('Phonopy force constants are nonfinite.')
    if saved.primitive is None or saved.supercell is None:
        raise ValueError('The YAML must include primitive_cell and supercell coordinates so force-constant atom ordering can be verified.')
    tolerance=float(document.get('phonopy', {}).get('symmetry_tolerance', 1.e-5))
    if not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError('Invalid Phonopy symmetry tolerance.')
    ph = None
    for snf in (False, True):
        candidate = Phonopy(saved.unitcell, supercell_matrix=saved.supercell_matrix,
            primitive_matrix=saved.primitive_matrix, calculator=saved.calculator,
            symprec=tolerance, use_SNF_supercell=snf)
        if _same_order(saved.primitive, candidate.primitive) and _same_order(saved.supercell, candidate.supercell):
            ph = candidate
            break
    if ph is None:
        raise ValueError('Saved Phonopy primitive/supercell atom ordering differs from the reconstructed model. '
                         'Re-export a self-contained model with this Phonopy version; no force constants were applied to mismatched atoms.')
    shape=saved.force_constants.shape
    full=(len(ph.supercell),len(ph.supercell),3,3)
    compact=(len(ph.primitive),len(ph.supercell),3,3)
    if shape not in (full,compact):
        raise ValueError(f'Force constants have shape {shape}; expected {full} or {compact} for the saved atom ordering.')
    if saved.frequency_unit_conversion_factor is not None:
        factor=float(saved.frequency_unit_conversion_factor)
        if not np.isfinite(factor) or factor<=0:
            raise ValueError('Invalid Phonopy frequency conversion factor.')
        ph.unit_conversion_factor=factor
    ph.force_constants=saved.force_constants
    if ph.force_constants is None or not np.isfinite(ph.force_constants).all():
        raise ValueError('Phonopy force constants are missing or nonfinite.')
    primitive = ph.primitive
    from pymatgen.core.periodic_table import Element
    from phonopy.interface.calculator import get_calculator_physical_units
    units = saved.physical_units or get_calculator_physical_units(saved.calculator)
    length_to_angstrom = float(units.distance_to_A)
    if not np.isfinite(length_to_angstrom) or length_to_angstrom<=0:
        raise ValueError('Unsupported Phonopy native length conversion; the model cannot be interpreted in Å.')
    crystal = Crystal(np.array(primitive.cell)*length_to_angstrom, np.array(primitive.scaled_positions),
        np.array([Element(s).Z for s in primitive.symbols]), list(primitive.symbols),
        np.array(primitive.masses), name=Path(source_name).stem+' · imported Phonopy primitive')
    return crystal, ph


def gamma_modes(crystal: Crystal, freqs, eigvecs, symprec) -> list[Mode]:
    """Describe Γ eigenspaces without merging unrelated nearby branches."""
    freqs = np.asarray(freqs, float)
    eigvecs = np.asarray(eigvecs, complex)
    size = 3*crystal.n_atoms
    if freqs.shape != (size,) or eigvecs.shape != (size, size) or not np.isfinite(freqs).all() or not np.isfinite(eigvecs).all():
        raise ValueError('Γ phonons require 3N finite frequencies and a finite (3N, 3N) eigenvector matrix.')
    inv_sqrt_m = 1.0 / np.sqrt(np.repeat(crystal.masses, 3))
    sym = analyze(crystal, symprec=symprec)
    perm = _atom_permutations(sym, crystal.frac_coords, crystal.numbers)
    D = _representation_matrices(sym, crystal.lattice, perm)
    r_cart = _cartesian_rotations(sym, crystal.lattice)
    chi_vec = np.array([np.trace(r) for r in r_cart])
    chi_raman = np.array([.5*(np.trace(r)**2+np.trace(r@r)) for r in r_cart])
    # Atomic eigenvectors are orthonormal in mass-weighted coordinates.
    E = []
    for column in eigvecs.T:
        phase = np.exp(-1j*np.angle(column[np.argmax(np.abs(column))]))
        real = column*phase
        if np.linalg.norm(real.imag) > 1.e-6*max(np.linalg.norm(real), 1.e-30):
            raise ValueError('Γ eigenvectors are not real up to phase. Supply a real Γ eigensystem or resolve the complex degenerate basis before labelling modes.')
        E.append(real.real)
    E = np.asarray(E)
    if not np.allclose(E@E.T, np.eye(size), atol=1.e-5, rtol=0):
        raise ValueError('Γ mass-weighted eigenvectors must be orthonormal.')
    translations = np.zeros((3, size))
    for axis in range(3):
        translations[axis, axis::3] = np.sqrt(crystal.masses/sum(crystal.masses))
    acoustic = np.sum((E@translations.T)**2, axis=1)
    drop = (acoustic > .98) & (np.abs(freqs) < 0.2)
    order = np.argsort(freqs)
    order = order[~drop[order]]
    modes = []
    if not len(order):
        return modes
    windows = []
    for i, branch in enumerate(order):
        if not windows or freqs[branch]-freqs[order[windows[-1][0]]] > 0.02:
            windows.append([i])
        else:
            windows[-1].append(i)
    for window in windows:
        candidate = order[window]
        # Matrix elements of symmetry operations connect partners. Merely
        # sharing a rounded frequency never connects two unrelated irreps.
        vectors = E[candidate]
        action = np.einsum('ia,gab,jb->gij', vectors, D, vectors, optimize=True)
        adjacency = np.max(np.abs(action), axis=0) > 1.e-4
        remaining = set(range(len(candidate)))
        connected = []
        while remaining:
            pending = [min(remaining)]; found = set()
            while pending:
                i = pending.pop()
                if i in found:
                    continue
                found.add(i)
                pending.extend(j for j in remaining if adjacency[i,j] or adjacency[j,i])
            remaining -= found
            connected.append(sorted(found))
        for component in connected:
            cols = candidate[component]
            basis = E[cols]
            projector_error = max(float(np.linalg.norm(basis@op-(basis@op@basis.T)@basis)/np.linalg.norm(basis)) for op in D)
            # An exactly degenerate numerical eigenspace can mix unrelated
            # irreps arbitrarily. Split its symmetry-invariant subspaces.
            if len(cols)>1 and np.ptp(freqs[cols]) < 1.e-7 and projector_error < 1.e-3:
                pieces = _refine_multiplet(basis, D, np.random.default_rng(9401), 1.e-7)
            else:
                pieces = [basis]
            for piece in pieces:
                f = float(freqs[cols].mean())
                displacement = piece*inv_sqrt_m
                V = np.linalg.qr(displacement.T)[0].T
                chi = np.array([np.trace(V@op@V.T) for op in D])
                closure = max(float(np.linalg.norm(V@op-(V@op@V.T)@V)/np.linalg.norm(V)) for op in D)
                verified = closure < 1.e-3
                # Character norm 1 verifies irreducibility as well as closure.
                irreducible = verified and abs(float(np.mean(chi**2))-1.) < 1.e-3
                irrep = (mulliken_label(chi, r_cart, len(V), axes=crystal.lattice) or f'{len(V)}d') if irreducible else 'Γ subspace · symmetry unresolved'
                polar = bool(float(np.mean(chi*chi_vec)) > .5) if irreducible else None
                raman = bool(float(np.mean(chi*chi_raman)) > .5) if irreducible else None
                # Sum squares is a participation fraction, unlike the old
                # norm-sum label which overweighted numerous light atoms.
                disp_share, mass_share = {}, {}
                per_atom = np.sum(V.reshape(len(V), -1, 3)**2, axis=(0,2))
                per_mass = np.sum(piece.reshape(len(piece), -1, 3)**2, axis=(0,2))
                for symbol, d, m in zip(crystal.symbols, per_atom, per_mass):
                    disp_share[symbol] = disp_share.get(symbol, 0.)+float(d)
                    mass_share[symbol] = mass_share.get(symbol, 0.)+float(m)
                disp_share = {s:v/sum(disp_share.values()) for s,v in disp_share.items()}
                mass_share = {s:v/sum(mass_share.values()) for s,v in mass_share.items()}
                movers = [s for s,v in sorted(disp_share.items(), key=lambda x:-x[1]) if v>.15]
                f_label = f'{abs(f):.2f}i THz' if f<0 else f'{f:.2f} THz'
                label = f_label+' · '+irrep+(' polar/IR' if polar else '')+'  ('+'+'.join(movers)+')'
                chars = dict(
                    irrep=irrep, is_polar=polar, is_raman=raman,
                    symmetry_verified=irreducible, symmetry_closure_error=closure,
                    freq_thz=f, freq_cm1=f*THZ_TO_CM1, movers=movers,
                    chi=chi.round(6).tolist(), source_branch_indices=cols.tolist(),
                    frequency_spread_thz=float(np.ptp(freqs[cols])),
                    imaginary_frequency=bool(f<0),
                    acoustic_content=float(np.sum((piece@translations.T)**2)/len(piece)),
                    species_displacement_participation=disp_share,
                    species_mass_weighted_participation=mass_share,
                    participation_convention='Fraction of squared Cartesian displacement, summed over atoms and partners; mass-weighted fraction is also supplied.',
                    acoustic_branches_removed=int(drop.sum()))
                if f<0:
                    chars['imaginary_frequency_caution']='Negative curvature of this force model at this geometry; not automatically a verified material instability.'
                modes.append(Mode(index=len(modes), eigenvectors=V, label=label,
                    frequency=f, kind='phonon', characters=chars))
    return modes

def load_phonons(path, symprec):
    try:
        import phonopy
    except ImportError as exc:
        raise ValueError("Install the optional Phonopy reader with pip install '.[phonons]'.") from exc
    with path.open("rb") as stream:
        raw = stream.read(_MAX_MODEL_BYTES + 1)
    crystal, model = _reconstruct_phonopy_bytes(raw, source_name=path.name)
    model.run_qpoints([[0., 0., 0.]], with_eigenvectors=True)
    return crystal, gamma_modes(crystal, model.qpoints.frequencies[0],
                                model.qpoints.eigenvectors[0], symprec)
