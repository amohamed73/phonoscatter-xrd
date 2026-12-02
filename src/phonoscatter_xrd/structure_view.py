"""Render the same atom meshes and displacement arrows as PhonoScatter's GIF export."""
import asyncio
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import kaleido
import numpy as np
from choreographer.browsers.chromium import ChromeNotFoundError
from PIL import Image, ImageChops, ImageColor

from .modes.octahedral import find_octahedra

try:
    from phonoscatter.viz import plotly3d
except ModuleNotFoundError as error:
    if error.name != "phonoscatter":
        raise
    from ._native import plotly3d

ARROW_SCALE = 12.0


def element_color(symbol):
    """Convert the desktop renderer's CSS colours for Matplotlib."""
    return np.asarray(ImageColor.getrgb(plotly3d.element_color(symbol))) / 255


def _display_sites(crystal, displacement, view):
    if view == "auto":
        try:
            cages = find_octahedra(crystal)
        except ValueError:
            cages = []
        if cages:
            ids = sorted({i for cage in cages for i in (cage.center, *cage.ligands)})
            lengths = np.linalg.norm(displacement, axis=1)
            if lengths[ids].max() >= .5 * lengths.max():
                cage = cages[0]
                pair = (crystal.symbols[cage.center], crystal.symbols[cage.ligands[0]])
                return ids, pair, f"{pair[0]}–{pair[1]} framework"
    return list(range(crystal.n_atoms)), None, "Crystal structure"


class StructureView:
    """Frame positions and displacements come directly from the applied trajectory."""

    def __init__(self, crystal, frames, displacements, view):
        ids, self.polyhedra, self.title = _display_sites(crystal, displacements[0], view)
        self.reference = replace(crystal, frac_coords=crystal.frac_coords[ids],
            symbols=[crystal.symbols[i] for i in ids], numbers=crystal.numbers[ids],
            masses=crystal.masses[ids], occupancies=crystal.occupancies[ids],
            site_labels=[crystal.site_labels[i] for i in ids],
            disorder_assemblies=[crystal.disorder_assemblies[i] for i in ids],
            disorder_groups=[crystal.disorder_groups[i] for i in ids])
        self.frames = [self.reference.with_frac(frame.frac_coords[ids]) for frame in frames]
        self.displacements = displacements[:, ids, :]
        self.elements = list(dict.fromkeys(self.reference.symbols))
        self.supercell = (2, 2, 2) if crystal.n_atoms <= 8 else (1, 1, 1)
        displayed = SimpleNamespace(reference=self.reference, frames=self.frames,
                                    displacement_field=self.displacements)
        self.bounds = plotly3d.trajectory_scene_bounds(displayed, self.supercell,
                                                       ARROW_SCALE, polyhedra=self.polyhedra)

    def figure(self, i):
        ref = self.reference
        frame = self.frames[i]
        figure = plotly3d.structure_figure(frame.lattice, frame.frac_coords, frame.symbols,
            self.displacements[i], supercell=self.supercell, arrow_scale=ARROW_SCALE,
            scene_bounds=self.bounds, polyhedra=self.polyhedra, ref_frac=ref.frac_coords,
            ref_lattice=ref.lattice, site_labels=ref.site_labels, occupancies=ref.occupancies,
            disorder_assemblies=ref.disorder_assemblies, disorder_groups=ref.disorder_groups)
        figure.update_layout(template="none", paper_bgcolor="white", plot_bgcolor="white",
                             scene_bgcolor="white", margin=dict(l=0, r=0, t=0, b=0),
                             showlegend=False, title_text="")
        # Give an elongated cell the full width of the structure panel.
        lengths = np.linalg.norm(ref.lattice, axis=1) * self.supercell
        if max(lengths) > 2 * np.median(lengths):
            eye = dict(x=1.6, y=-1.25, z=.9)
            up = np.cross(ref.lattice[np.argmax(lengths)], list(eye.values()))
            if np.linalg.norm(up) > 1e-8:
                up /= np.linalg.norm(up)
                figure.update_layout(scene_camera=dict(eye=eye, up=dict(zip("xyz", up))))
        return figure

    async def _render(self, scale):
        images = []
        try:
            async with kaleido.Kaleido(page_generator=kaleido.PageGenerator(mathjax=False)) as renderer:
                for i in range(len(self.frames)):
                    data = await renderer.calc_fig(self.figure(i), opts=dict(format="png", width=560, height=430, scale=scale))
                    with Image.open(BytesIO(data)) as png:
                        images.append(png.convert("RGB"))
        except ChromeNotFoundError as error:
            raise ValueError("Rendering PhonoScatter figures requires Chrome or Chromium. "
                             "Install it or run plotly_get_chrome.") from error
        # Trim empty margins using one bounding box for the entire trajectory.
        background = Image.new("RGB", images[0].size, "white")
        boxes = [ImageChops.difference(im, background).getbbox() for im in images]
        if not all(boxes):
            raise ValueError("PhonoScatter returned an empty structure image.")
        left, top, right, bottom = zip(*boxes)
        box = (max(0, min(left)-8), max(0, min(top)-8),
               min(background.width, max(right)+8), min(background.height, max(bottom)+8))
        return [np.asarray(im.crop(box)) for im in images]

    def render(self, *, scale=1.5):
        return asyncio.run(self._render(scale))
