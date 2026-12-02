# PhonoScatter XRD

PhonoScatter XRD takes a crystal structure, extracts symmetry-adapted atomic displacement patterns, and shows how each pattern changes single-crystal X-ray diffraction. Supply a CIF to explore symmetry, a parent and distorted CIF to measure mode amplitudes, or a Phonopy force-constant model to animate a calculated Γ-point vibration.

| Input | Command | Result |
| --- | --- | --- |
| Crystal CIF | `modes` | Space group, mode IDs, symmetry labels and number of partner directions |
| Crystal CIF | `extract` | All symmetry-adapted Cartesian vectors with site identities |
| Parent CIF and distorted CIF | `extract --distorted` | Signed coefficients, reconstructed atomic displacements and fit residual |
| CIF and a chosen frequency | `run` | Animated displacement pattern, reciprocal-space section and reflection traces |
| Phonopy YAML with force constants | `modes`, `extract`, `run` | Calculated zone-centre frequencies and eigenvectors in the saved primitive cell |

[Install and run](#run-it) · [Extract a distortion](#extract-a-distortion) · [Silicon optical vibration](#silicon-optical-vibration)

## One octahedral tilt, two diffraction frequencies

Why can two Bragg peaks oscillate at different frequencies when the lattice follows a single mode? The animation below uses the 100 K structure of (BA)₂PbI₄ and an *a*-axis rotation-like mode of B₁g symmetry. The imposed motion completes one cycle per picosecond. The (2 2 0) intensity rises for one sign of the tilt and falls for the other. The parent-forbidden (0 3 8) peak gains intensity for either sign, giving two maxima per cycle.

![Animation of a PbI6 tilt, its 0kl X-ray difference pattern, and synchronized intensity traces](examples/tilt/motion.gif)

The structure panel shows the Pb–I framework. The atoms move at the calculated amplitude. Gold arrows show each displacement from equilibrium at twelve times its length. Bonds and octahedra keep their parent connectivity throughout the cycle. All 156 atoms enter the diffraction calculation. Blue spots gain intensity and orange spots lose intensity relative to the parent structure. The lower panel follows the two selected reflections, each scaled by its own maximum absolute intensity change. The static plot below retains their different signal sizes.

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

## Silicon optical vibration

In diamond silicon, the two interpenetrating sublattices move against one another in a triply degenerate T₂g optical mode. The example selects partner 1. The frequency of **16.68 THz** comes from the bundled interatomic force constants. The displayed network repeats the two-atom primitive cell along all three lattice vectors. Reflection indices use that primitive setting.

![Calculated diamond-silicon optical vibration with time-synchronized X-ray difference pattern and reflection traces](examples/silicon/motion.gif)

```sh
phonoscatter-xrd modes examples/Si-Tersoff.yaml
phonoscatter-xrd run examples/Si-Tersoff.yaml --mode 0 --partner 1 \
  --amplitude 0.06 --smax .55 --hkl 1 0 0 --hkl 1 1 0 --out runs/silicon
```

The model uses diamond Si with a conventional cubic edge of 5.43 Å. Finite differences of ±0.01 Å in a 2 × 2 × 2 supercell give the force constants for the 1988 Tersoff potential. The result is a model frequency at this fixed geometry. The YAML stores its primitive and supercell atom ordering with the force constants. The CLI reads this self-contained file and solves the analytic Γ dynamical matrix. [Tersoff potential](https://doi.org/10.1103/PhysRevB.37.6991) · [Potential parameters](https://github.com/lammps/lammps/blob/develop/potentials/Si.tersoff) · [Generation script](examples/make_si_model.py) · [Phonopy file format](https://phonopy.github.io/phonopy/phonopy-yaml.html)

[Intensity plot](examples/silicon/oscillations.png) · [Intensity data](examples/silicon/traces.csv) · [Run parameters](examples/silicon/run.json) · [Silicon CIF](examples/Si-primitive.cif)

## Extract a distortion

![Perovskite distortion and signed coefficients for all 12 tilt modes. Only mode 3 rises visibly above zero.](examples/tilt-fit/decomposition.png)

```sh
phonoscatter-xrd extract examples/Si-primitive.cif --out runs/si-basis
phonoscatter-xrd extract examples/BA2PbI4-100K.cif --basis tilt \
  --distorted examples/tilt/positive.cif --out runs/tilt-fit
```

The first command exports all three silicon T₂g partners. Each row of `modes.csv` identifies one vector in `basis.npz`. The archive contains the vectors in **(partner row, atom, Cartesian component)** order together with the parent atom labels, fractional coordinates, masses, occupancies and lattice.

The second command fits the known perovskite distortion. The two CIFs must use the same cell, axis setting and origin, with corresponding species and occupancies. Small distortions may cross periodic boundaries, and atom rows may be reordered. PhonoScatter matches sites by shortest periodic distance, removes the mass- and occupancy-weighted uniform translation, and fits the remaining Cartesian displacement to the chosen basis by least squares.

`amplitudes.csv` gives the signed coefficient in Å for each Euclidean-unit partner vector. `reconstruction.npz` contains the observed, fitted and residual displacement for every parent site. `summary.json` records the removed translation, fit rank, parent and target hashes, and RMS residual. For the bundled tilt pair, mode 3 (B₁g) has a coefficient of **+0.392 Å**. The other eleven coefficients are below 1.1 × 10⁻⁹ Å in magnitude. The per-atom RMS residual is 1.9 × 10⁻¹⁰ Å. The run amplitude of 0.12 Å is the *largest single-atom displacement*. The fitted coefficient scales the *whole normalized vector*. Individual coefficients and their signs depend on the chosen basis within a multiplet. [Fitted coefficients](examples/tilt-fit/amplitudes.csv) · [Partner catalog](examples/tilt-fit/modes.csv) · [Reconstruction summary](examples/tilt-fit/summary.json)

## Run it

From a checkout of this repository, with Python 3.11 or newer:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ".[phonons]"
phonoscatter-xrd modes examples/BA2PbI4-100K.cif --basis tilt
sh examples/reproduce.sh
```

Rendering a new movie or distortion figure requires Chrome or Chromium for the headless image export. If neither is installed, run `plotly_get_chrome` after installing the package. The examples embedded above play directly on GitHub. [Plotly image export](https://plotly.com/python/static-image-export/)

The base install `python -m pip install .` covers all CIF workflows. The optional `phonons` extra enables self-contained Phonopy YAML files with embedded force constants.

The last command writes the three simulation examples to `runs/examples/`. To use another crystal, pass its CIF to `modes`, select an index, and use the same CIF and basis with `run`. The `site` basis resolves displacements by Wyckoff orbit. The `tilt` basis projects rotation-like motions of neighboring octahedra onto the crystal symmetry. Each index identifies a mode for that particular input and basis. Select a degenerate partner with `--partner` (zero-based, default 0). The `site` basis also works on crystals without octahedra. Use `--view cell` to display the full input cell for a framework mode. Small cells are tiled for visibility.

## Calculation

Motion uses PhonoScatter’s `trajectory.multimode.build_harmonic_trajectory`. The crystal panel uses `viz.plotly3d.structure_figure`, the same 3D meshes and arrows used by the desktop GIF exporter. The CLI imports these modules from `phonoscatter` when the desktop package is on the Python path. The standalone distribution bundles their harmonic-motion and structure-rendering code. Each `run.json` records which modules produced the example. All exported figures use an opaque white background.

The two perovskite examples prescribe **Q(t) = A cos(2πft)** with A = 0.12 Å and f = 1 THz. A is the largest single-atom displacement after center-of-mass translation is removed. For CIF inputs symmetry supplies the displacement direction and the frequency is prescribed. For Phonopy inputs the mode and its frequency come from the saved force constants. Amplitude is chosen in both workflows.

At each frame PhonoScatter sums the occupancy-weighted neutral-atom X-ray form factors with their fractional-coordinate phases and evaluates **I(hkl) = |F(hkl)|²**. The lattice stays fixed. The examples use a wavelength of 1.5406 Å and zero thermal factors. Each map is a reciprocal-space section through the origin. Reflections chosen for individual traces can lie outside that section.

The NPZ in each example contains the Miller indices, reciprocal vectors, Bragg angles, parent intensities, time axis, imposed coordinate and full intensity array. The CSV files contain the plotted traces and normalized Cartesian displacement vectors. The CIF records the frame at +A.

## Experimental structure

The perovskite starting coordinates are from M. Menahem and coauthors, *Strongly Anharmonic Octahedral Tilting in Two-Dimensional Hybrid Halide Perovskites*, ACS Nano (2021), 100 K, CCDC 2018893. The bundled CIF extracts the unit cell, symmetry operations, composition, site coordinates and occupancies from the deposited refinement. The supplement is licensed under CC BY-NC 4.0. The animations and traces are simulations using those coordinates. [Article](https://doi.org/10.1021/acsnano.1c02022) · [Original CIF](https://doi.org/10.1021/acsnano.1c02022.s002) · [Data license](https://creativecommons.org/licenses/by-nc/4.0/)
