"""Rebuild the Si Γ example with ASE, the 1988 Tersoff potential and Phonopy."""
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.tersoff import Tersoff, TersoffParameters
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

from phonoscatter_xrd.io.structure import load_cif

folder = Path(__file__).parent
reference = load_cif(folder / "Si-primitive.cif")
unit = PhonopyAtoms(symbols=reference.symbols, cell=reference.lattice,
                    scaled_positions=reference.frac_coords, masses=reference.masses)
model = Phonopy(unit, supercell_matrix=[2,2,2], primitive_matrix=np.eye(3))
# J. Tersoff, Phys. Rev. B 37, 6991 (1988). Parameters in LAMMPS Si.tersoff.
params = TersoffParameters(m=3, gamma=1, lambda3=1.3258, c=4.8381, d=2.0417, h=0,
                          n=22.956, beta=.33675, lambda2=1.3258, B=95.373,
                          R=3.0, D=.2, lambda1=3.2394, A=3264.7)
model.generate_displacements(distance=.01, is_plusminus=True)
forces = []
for sc in model.supercells_with_displacements:
    atoms = Atoms(sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
    atoms.calc = Tersoff(parameters={("Si","Si","Si"): params})
    forces.append(atoms.get_forces())
model.forces = np.asarray(forces)
model.produce_force_constants()
model.save(filename=folder / "Si-Tersoff.yaml", settings={"force_constants": True})
