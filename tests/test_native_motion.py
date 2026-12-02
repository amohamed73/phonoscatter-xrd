"""Geometry and background contracts for figures exported by the CLI."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import plotly.io as pio

from phonoscatter_xrd.figures import save_traces
from phonoscatter_xrd.io.structure import load_cif
from phonoscatter_xrd.modes.symmetry_adapted import SymmetryAdaptedModeProvider
from phonoscatter_xrd.structure_view import ARROW_SCALE, StructureView
from phonoscatter_xrd.trajectory.generate import harmonic_trajectory

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class NativeMotion(unittest.TestCase):
    def test_mesh_sites_and_arrows_follow_the_applied_partner(self):
        crystal = load_cif(EXAMPLES / "Si-primitive.cif")
        mode, = SymmetryAdaptedModeProvider().get_modes(crystal)
        traj = harmonic_trajectory(crystal, mode, .06, 1, [0, .25, .5], partner=1)
        view = StructureView(crystal, traj.frames, traj.displacement_field, "cell")
        previous = pio.templates.default
        try:
            pio.templates.default = "plotly_dark"
            for i in (0, 1, 2):
                fig = view.figure(i)
                self.assertEqual(fig.layout.scene.bgcolor, "white")
                self.assertEqual(fig.layout.paper_bgcolor, "white")
                scene = fig.layout.meta["studio_scene"]
                positions = []
                for atom in scene["atoms"]:
                    xyz = [atom[key] for key in "xyz"]
                    site = atom["site_index"]
                    expected = traj.frames[i].cart_coords[site] + atom["image"] @ crystal.lattice
                    np.testing.assert_allclose(xyz, expected, atol=1e-12)
                    positions.append(xyz)
                arrows = [a for a in scene["arrows"] if a["kind"] == "displacement"]
                self.assertEqual(len(arrows), 0 if i == 1 else len(positions))
                for arrow in arrows:
                    j = arrow["atom_id"]
                    np.testing.assert_allclose(arrow["start"], positions[j], atol=1e-12)
                    site = scene["atoms"][j]["site_index"]
                    vector = np.subtract(arrow["end"], arrow["start"])
                    np.testing.assert_allclose(vector, ARROW_SCALE * traj.displacement_field[i, site], atol=1e-12)
        finally:
            pio.templates.default = previous

    def test_traces_are_opaque_white_under_a_dark_user_style(self):
        with TemporaryDirectory() as folder, plt.style.context("dark_background"):
            path = Path(folder) / "trace.png"
            times = np.linspace(0, 1, 9)
            signal = np.cos(2 * np.pi * times)
            with plt.rc_context({"savefig.transparent": True, "savefig.facecolor": "black"}):
                save_traces(path, "Silicon", "Optical mode", times, signal, [(1, 0, 0)], signal[:, None])
            with Image.open(path) as png:
                self.assertEqual(png.convert("RGBA").getpixel((0, 0)), (255, 255, 255, 255))
                self.assertEqual(png.convert("RGBA").getchannel("A").getextrema(), (255, 255))
