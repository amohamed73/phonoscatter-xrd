"""Export symmetry coordinates and resolve a measured same-cell distortion."""
import csv
import hashlib
import json

import numpy as np
from pymatgen.core import Lattice
from pymatgen.util.coord import pbc_shortest_vectors
from scipy.optimize import linear_sum_assignment

from .io.structure import load_cif


def match_sites(parent, target):
    if parent.n_atoms != target.n_atoms or not np.allclose(
        parent.lattice @ parent.lattice.T, target.lattice @ target.lattice.T, atol=1e-5, rtol=1e-6
    ):
        raise ValueError("Use the same unit cell and number of expanded sites in both CIFs.")
    def groups(crystal):
        result = {}
        for i, (z, occupancy) in enumerate(zip(crystal.numbers, crystal.occupancies)):
            result.setdefault((z, round(float(occupancy), 7)), []).append(i)
        return result

    source, dest = groups(parent), groups(target)
    if {k: len(v) for k,v in source.items()} != {k: len(v) for k,v in dest.items()}:
        raise ValueError("Element and occupancy counts differ between the two CIFs.")
    order = np.empty(parent.n_atoms, int)
    displacement = np.empty((parent.n_atoms, 3))
    lattice = Lattice(parent.lattice)
    for key, indices in source.items():
        candidates = dest[key]
        vectors, d2 = pbc_shortest_vectors(lattice, parent.frac_coords[indices],
                                           target.frac_coords[candidates], return_d2=True)
        rows, cols = linear_sum_assignment(d2)
        best = d2[rows, cols]
        # An unresolved site permutation makes mode coefficients ambiguous.
        ties = np.isclose(d2, best[:, None], rtol=1e-8, atol=1e-12)
        if np.any(ties.sum(axis=1) > 1) or np.any(best > d2.min(axis=1) + 1e-10):
            raise ValueError("Ambiguous periodic site correspondence. Align the origins and use a nearby distortion.")
        order[indices] = np.asarray(candidates)[cols]
        displacement[indices] = vectors[rows, cols]
    return order, displacement


def extract(args, crystal, catalog, symmetry, out):
    if not catalog:
        raise ValueError("No displacement modes are available for this structure and basis.")
    vectors = np.vstack([m.eigenvectors for m in catalog]).reshape(-1, crystal.n_atoms, 3)
    pairs = [(m, p) for m in catalog for p in range(m.dim)]
    np.savez_compressed(out / "basis.npz", vectors_cartesian=vectors, lattice_A=crystal.lattice,
                        fractional=crystal.frac_coords, symbols=crystal.symbols, labels=crystal.site_labels,
                        occupancies=crystal.occupancies, masses_amu=crystal.masses,
                        mode=[m.index for m,p in pairs], partner=[p for m,p in pairs])
    with (out / "modes.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row","mode","partner","dimension","label","irrep","IR_allowed","Raman_allowed","frequency_THz"])
        for row,(m,p) in enumerate(pairs):
            c = m.characters
            writer.writerow([row,m.index,p,m.dim,m.label,c.get("irrep"),c.get("is_polar"),c.get("is_raman"),m.frequency])
    metadata = {"structure": args.cif.name, "sha256": hashlib.sha256(args.cif.read_bytes()).hexdigest(),
                "basis": args.basis, "space_group": symmetry.international, "symprec_A": args.symprec,
                "normalization": "Each Cartesian partner has Euclidean norm one.",
                "multiplets": len(catalog), "partner_vectors": len(pairs)}
    if args.distorted:
        from .figures import save_decomposition
        target = load_cif(args.distorted)
        order, observed = match_sites(crystal, target)
        translation = np.average(observed, axis=0, weights=crystal.masses*crystal.occupancies)
        observed -= translation
        matrix = vectors.reshape(len(pairs), -1).T
        coeff, _, rank, _ = np.linalg.lstsq(matrix, observed.ravel(), rcond=None)
        fitted = (matrix @ coeff).reshape(-1, 3)
        residual = observed - fitted
        with (out / "amplitudes.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["mode","partner","label","coefficient_A"])
            for (m,p), q in zip(pairs, coeff):
                writer.writerow([m.index,p,m.label,q])
        np.savez_compressed(out / "reconstruction.npz", matched_target_index=order, observed_A=observed,
                            fitted_A=fitted, residual_A=residual, translation_A=translation)
        metadata.update(distorted=args.distorted.name, distorted_sha256=hashlib.sha256(args.distorted.read_bytes()).hexdigest(),
                        fitted_rank=int(rank), removed_translation_A=translation.tolist(),
                        residual_rms_per_atom_A=float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))))
        save_decomposition(out / "decomposition.png", crystal, observed, pairs, coeff,
                           metadata["residual_rms_per_atom_A"])
    (out / "summary.json").write_text(json.dumps(metadata, indent=2)+"\n")
