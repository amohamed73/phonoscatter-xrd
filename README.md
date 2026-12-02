# PhonoScatter XRD

A command-line edition of PhonoScatter for following a single structural mode through its X-ray diffraction pattern. It reads a CIF, generates symmetry-adapted displacements, and calculates the kinematic intensity of each selected Bragg reflection as the atoms move.

## One octahedral tilt, two diffraction frequencies

Why can two Bragg peaks oscillate at different frequencies when the lattice follows a single mode? The animation below uses the 100 K structure of (BA)₂PbI₄ and an *a*-axis rotation-like mode of B₁g symmetry. The imposed motion completes one cycle per picosecond. The (2 2 0) intensity rises for one sign of the tilt and falls for the other. The parent-forbidden (0 3 8) peak gains intensity for either sign, giving two maxima per cycle.

![Animation of a PbI6 tilt, its 0kl X-ray difference pattern, and synchronized intensity traces](examples/tilt/motion.gif)

The outline marks the reference iodide positions. Atomic displacements are magnified fivefold in the drawing. All 156 atoms enter the diffraction calculation at their actual coordinates. Blue spots gain intensity and orange spots lose intensity relative to the parent structure. The lower panel follows the two selected reflections, each scaled by its own maximum absolute intensity change. The static plot below retains their different signal sizes.

![Two periods showing the input coordinate, the predominantly 1 THz response of (2 2 0), and the 2 THz response of (0 3 8)](examples/tilt/oscillations.png)

```sh
phonoscatter-xrd run examples/BA2PbI4-100K.cif --basis tilt --mode 3 \
  --frequency 1 --amplitude 0.12 --plane 0kl \
  --hkl 2 2 0 --hkl 0 3 8 --out runs/tilt
```

[Intensity data](examples/tilt/traces.csv) · [Displaced structure](examples/tilt/positive.cif) · [Mode vectors](examples/tilt/mode.csv) · [Run parameters](examples/tilt/run.json)

## An inversion-odd iodine displacement

The second example uses an Aᵤ displacement of an iodine site in the same crystal. Inversion exchanges the structures at +Q and −Q. With real X-ray form factors, those two structures give the same intensity at each reflection. Both (4 4 4) and (0 3 1) therefore repeat after half a displacement cycle. An allowed peak can also carry the doubled frequency.

![An inversion-odd iodine displacement and its simulated X-ray diffraction response](examples/iodine/motion.gif)

![Calculated displacement and intensity traces for iodine mode 396](examples/iodine/oscillations.png)

```sh
phonoscatter-xrd run examples/BA2PbI4-100K.cif --basis site --mode 396 \
  --frequency 1 --amplitude 0.12 --plane 0kl \
  --hkl 4 4 4 --hkl 0 3 1 --out runs/iodine
```

[Intensity data](examples/iodine/traces.csv) · [Displaced structure](examples/iodine/positive.cif) · [Mode vectors](examples/iodine/mode.csv) · [Run parameters](examples/iodine/run.json)

## Run it

From a checkout of this repository, with Python 3.11 or newer:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
phonoscatter-xrd modes examples/BA2PbI4-100K.cif --basis tilt
sh examples/reproduce.sh
```

The last command writes both examples to `runs/examples/`. To use another crystal, pass its CIF to `modes`, select an index, and use the same CIF and basis with `run`. The `site` basis resolves displacements by Wyckoff orbit. The `tilt` basis projects rotation-like motions of neighboring octahedra onto the crystal symmetry. Each index identifies a mode for that particular input and basis. The first partner is used for a degenerate multiplet.

## Calculation

Both examples prescribe **Q(t) = A cos(2πft)** with A = 0.12 Å and f = 1 THz. A is the largest single-atom displacement after center-of-mass translation is removed. Symmetry supplies the displacement direction. Frequency and amplitude are inputs.

At each frame PhonoScatter sums the occupancy-weighted neutral-atom X-ray form factors with their fractional-coordinate phases and evaluates **I(hkl) = |F(hkl)|²**. The lattice stays fixed. The examples use a wavelength of 1.5406 Å and zero thermal factors. Each map is a reciprocal-space section through the origin. Reflections chosen for individual traces can lie outside that section.

The NPZ in each example contains the Miller indices, reciprocal vectors, Bragg angles, parent intensities, time axis, imposed coordinate and full intensity array. The CSV files contain the plotted traces and normalized Cartesian displacement vectors. The CIF records the frame at +A.

## Experimental structure

The starting coordinates are from M. Menahem and coauthors, *Strongly Anharmonic Octahedral Tilting in Two-Dimensional Hybrid Halide Perovskites*, ACS Nano (2021), 100 K, CCDC 2018893. The bundled CIF extracts the unit cell, symmetry operations, composition, site coordinates and occupancies from the deposited refinement. The supplement is licensed under CC BY-NC 4.0. The animations and traces are simulations using those coordinates. [Article](https://doi.org/10.1021/acsnano.1c02022) · [Original CIF](https://doi.org/10.1021/acsnano.1c02022.s002) · [Data license](https://creativecommons.org/licenses/by-nc/4.0/)
