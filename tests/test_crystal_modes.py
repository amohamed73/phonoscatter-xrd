"""Regression checks on a two-site primitive and the layered-crystal example."""
import csv
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from phonoscatter_xrd.cli import main
from phonoscatter_xrd.extract import match_sites
from phonoscatter_xrd.io.structure import load_cif
from phonoscatter_xrd.modes.symmetry_adapted import SymmetryAdaptedModeProvider
from phonoscatter_xrd.trajectory.generate import mode_direction

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class CrystalModes(unittest.TestCase):
    def test_multiplet_partners(self):
        ref = load_cif(EXAMPLES / "Si-primitive.cif")
        mode, = SymmetryAdaptedModeProvider().get_modes(ref)
        self.assertEqual(mode.dim, 3)
        directions = [mode_direction(ref, mode, j) for j in range(3)]
        for u in directions:
            np.testing.assert_allclose(u[0], -u[1], atol=1e-10)
            self.assertAlmostEqual(np.linalg.norm(u, axis=1).max(), 1.0)
        matrix = np.reshape(directions,(3,6))
        np.testing.assert_allclose(matrix@matrix.T, 2*np.eye(3), atol=1e-8)
        with self.assertRaises(ValueError):
            mode_direction(ref, mode, 3)

    def test_skew_cell_periodic_permutation(self):
        ref = load_cif(EXAMPLES / "Si-primitive.cif")
        changes = np.array([[.04,-.01,.08],[-.04,.01,-.08]])
        target = ref.displaced(changes)
        target.frac_coords = (target.frac_coords[::-1] + [2,-3,1]) % 1
        order, recovered = match_sites(ref,target)
        np.testing.assert_array_equal(order,[1,0])
        np.testing.assert_allclose(recovered, changes, atol=1e-12)
        target.lattice *= 1.01
        with self.assertRaisesRegex(ValueError,"same unit cell"):
            match_sites(ref,target)

    def test_perovskite_distortion_recovers_selected_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "fit"
            main(["extract",str(EXAMPLES/"BA2PbI4-100K.cif"),"--basis","tilt","--distorted",
                  str(EXAMPLES/"tilt/positive.cif"),"--out",str(out)])
            with (out/"amplitudes.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(int(max(rows,key=lambda r: abs(float(r["coefficient_A"])))["mode"]),3)
            self.assertLess(json.loads((out/"summary.json").read_text())["residual_rms_per_atom_A"],1e-8)
            with np.load(out/"basis.npz") as model:
                self.assertEqual(model["vectors_cartesian"].shape,(12,156,3))

    @unittest.skipUnless(find_spec("phonopy"), "optional Phonopy dependency")
    def test_force_model_gamma(self):
        from phonoscatter_xrd.modes.phonopy_import import load_phonons
        crystal, modes = load_phonons(EXAMPLES/"Si-Tersoff.yaml",1e-4)
        self.assertEqual(crystal.n_atoms,2)
        self.assertEqual(len(modes),1)
        self.assertEqual(modes[0].dim,3)
        self.assertEqual(modes[0].characters["irrep"],"T2g")
        self.assertAlmostEqual(modes[0].frequency,16.67688,places=3)
