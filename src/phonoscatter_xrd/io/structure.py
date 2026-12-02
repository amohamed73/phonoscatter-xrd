"""Structure I/O and the core ``Crystal`` object.

``Crystal`` is the lightweight structure representation that flows through the
whole pipeline.  It intentionally does *not* subclass any pymatgen/ASE object so
the rest of the code stays decoupled from those libraries -- they are only
touched here (CIF reading/writing) and in the optional ASE bridge used by
calculator-based mode providers and future EXAFS observables.

Conventions used everywhere downstream:
  * ``lattice``      : (3, 3) array, ROWS are the lattice vectors a, b, c [Angstrom]
  * ``frac_coords``  : (N, 3) fractional coordinates
  * ``cart_coords``  : frac_coords @ lattice
  * displacement vectors are stacked ATOM-MAJOR: index ``3*i + a`` is the
    Cartesian ``a`` component of atom ``i``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


@dataclass
class Crystal:
    """Minimal crystal structure shared across the pipeline."""

    lattice: np.ndarray          # (3, 3) rows = lattice vectors [Angstrom]
    frac_coords: np.ndarray      # (N, 3)
    numbers: np.ndarray          # (N,) atomic numbers
    symbols: list[str]           # (N,) element symbols
    masses: np.ndarray           # (N,) atomic masses [amu]
    occupancies: np.ndarray | None = None   # (N,) site occupancies (default 1)
    name: str = "crystal"
    site_labels: list[str] | None = None
    disorder_assemblies: list[str] | None = None
    disorder_groups: list[str] | None = None

    def __post_init__(self):
        if self.occupancies is None:
            self.occupancies = np.ones(len(self.numbers), float)
        for key in ('site_labels', 'disorder_assemblies', 'disorder_groups'):
            value = getattr(self, key)
            if value is None:
                setattr(self, key, [''] * len(self.numbers))
            elif len(value) != len(self.numbers):
                raise ValueError(f'{key} needs one entry per expanded atom site.')

    @property
    def symmetry_types(self):
        """spglib types include occupancy, so unequal populations cannot swap.

        Disorder-group names are bookkeeping, not chemical species: symmetry
        may exchange equal-weight alternatives. Atomic numbers remain physical.
        """
        if np.allclose(self.occupancies, 1., atol=1.e-8, rtol=0):
            return self.numbers
        keys = [(int(z), round(float(o), 8)) for z, o in zip(self.numbers, self.occupancies)]
        types = {key: i + 1 for i, key in enumerate(sorted(set(keys)))}
        return np.asarray([types[key] for key in keys], int)

    # -- basic geometry ---------------------------------------------------
    @property
    def n_atoms(self) -> int:
        return len(self.numbers)

    @property
    def cart_coords(self) -> np.ndarray:
        return self.frac_coords @ self.lattice

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.lattice)))

    @property
    def reciprocal(self) -> np.ndarray:
        """Reciprocal lattice (rows = b1, b2, b3) in 1/Angstrom, no 2*pi factor.

        Defined so that ``G_hkl = [h, k, l] @ reciprocal`` and
        ``|G_hkl| = 1 / d_hkl``.
        """
        return np.linalg.inv(self.lattice).T

    def spglib_cell(self):
        """Tuple accepted by spglib: (lattice, frac_coords, numbers)."""
        return (self.lattice, self.frac_coords, self.symmetry_types)

    def with_frac(self, frac_coords: np.ndarray) -> "Crystal":
        """Return a copy with new fractional coordinates (same cell/species)."""
        return Crystal(
            lattice=self.lattice.copy(),
            frac_coords=np.asarray(frac_coords, float),
            numbers=self.numbers.copy(),
            symbols=list(self.symbols),
            masses=self.masses.copy(),
            occupancies=self.occupancies.copy(),
            name=self.name,
            site_labels=list(self.site_labels),
            disorder_assemblies=list(self.disorder_assemblies),
            disorder_groups=list(self.disorder_groups),
        )

    def with_lattice(self, lattice: np.ndarray) -> "Crystal":
        """Return a copy with a deformed lattice (fractional coords unchanged)."""
        out = self.with_frac(self.frac_coords.copy())
        out.lattice = np.asarray(lattice, float)
        return out

    def displaced(self, cart_disp: np.ndarray) -> "Crystal":
        """Return a copy displaced by a Cartesian displacement field.

        ``cart_disp`` may be (N, 3) or a flat atom-major (3N,) vector.
        """
        cart_disp = np.asarray(cart_disp, float).reshape(self.n_atoms, 3)
        new_cart = self.cart_coords + cart_disp
        new_frac = new_cart @ np.linalg.inv(self.lattice)
        return self.with_frac(new_frac)


def _cif_error_hint(path: Path, exc: Exception) -> str:
    """Turn a pymatgen parse failure into something actionable.

    The raw messages ("Invalid CIF file with no structures!", a bare
    ``KeyError: '_atom_site_label'``) say nothing about *why* a file the user
    can plainly see in Finder did not open.
    """
    msg = str(exc)
    if isinstance(exc, KeyError) or "_atom_site" in msg:
        return (f"{path.name}: no atom site list — this CIF has a cell and "
                f"symmetry but no coordinates (a structure-factor or powder "
                f"CIF, not a structure). [{msg}]")
    if "no structures" in msg:
        head = ""
        try:
            head = path.read_text(errors="ignore")[:400].lower()
        except OSError:
            pass
        if "_atom_site" not in head and len(head) < 200:
            return (f"{path.name}: file is empty or truncated "
                    f"({path.stat().st_size} bytes) — if it came from iCloud "
                    f"or OneDrive it may not have finished downloading.")
        return (f"{path.name}: pymatgen found no structure — it may be a "
                f"template, a molecule-only CIF, or use a non-standard "
                f"symmetry block. [{msg}]")
    return f"{path.name}: {msg}"


def structure_cif_text(text: str) -> str:
    """Select coordinate blocks without parsing unrelated publication forms.

    Legacy deposits can contain malformed, empty publication ``loop_`` items
    before a perfectly valid structure block (for example 647.cif). Split only
    at real data headers outside semicolon text fields; never repair atom rows.
    """
    blocks, current, in_text = [], [], False
    for line in text.splitlines(keepends=True):
        if line.startswith(';'):
            in_text = not in_text
        if not in_text and re.match(r'^\s*data_\S+', line, re.I):
            if current:
                blocks.append(''.join(current))
            current = []
        current.append(line)
    if current:
        blocks.append(''.join(current))
    selected = [b for b in blocks if re.search(r'^\s*_atom_site_fract_x\b', b, re.M | re.I)
                and re.search(r'^\s*_cell_length_a\b', b, re.M | re.I)]
    if not selected:
        raise ValueError('No fractional-coordinate structure block was found.')
    if len(selected) != 1:
        raise ValueError('This CIF contains multiple structures; choose one coordinate block.')
    return selected[0]


def disorder_compatible(crystal: Crystal, first: int, second: int) -> bool:
    """Whether two sites can coexist according to explicit CIF group tags.

    Untagged/common sites can belong to either configuration. Distinct groups
    in the same assembly are alternatives; no correlation between independent
    assemblies is inferred from coordinates or matching occupancy values.
    """
    a, b = crystal.disorder_assemblies[first], crystal.disorder_assemblies[second]
    g, h = crystal.disorder_groups[first], crystal.disorder_groups[second]
    # The assembly field is optional for a single disordered cluster.
    return not (a == b and g and h and g != h)


def load_cif(path: str | Path) -> Crystal:
    from pymatgen.core.periodic_table import Element
    from pymatgen.io.cif import CifParser

    path = Path(path)
    try:
        parser = CifParser.from_str(structure_cif_text(path.read_text()),
                                    frac_tolerance=0, check_cif=False)
        structure = parser.parse_structures(primitive=False, check_occu=False, on_error='raise')[0]
        # check_occu=False preserves original populations, but bypasses
        # pymatgen's final sort. Restore its usual import ordering so existing
        # saved mode indices and element/Wyckoff selections do not change.
        structure = structure.get_sorted_structure()
    except Exception as exc:
        raise ValueError(_cif_error_hint(path, exc)) from exc
    lattice = np.array(structure.lattice.matrix, float)
    frac = np.array(structure.frac_coords, float)

    raw = next(v for v in parser.as_dict().values() if '_atom_site_fract_x' in v)
    labels = raw['_atom_site_label']
    def tags(key):
        values = raw.get(key, [''] * len(labels))
        return {label: ('' if str(v) in ('?', '.', '') else str(v)) for label, v in zip(labels, values)}
    assemblies = tags('_atom_site_disorder_assembly')
    groups = tags('_atom_site_disorder_group')
    numbers, symbols, masses, occupancies = [], [], [], []
    for site in structure:
        comp = site.species                       # a Composition (handles disorder)
        if len(comp) != 1:
            raise ValueError(f'{path.name}: site {site.label} has mixed chemical species ({comp}). '
                             'This importer cannot assign it to one element without changing the '
                             'scattering. Supply explicit species-resolved split sites or an ordered model.')
        specie = next(iter(comp))
        element = Element(getattr(specie, "symbol", str(specie)))
        numbers.append(element.Z)
        symbols.append(element.symbol)
        masses.append(element.atomic_mass.real)
        occupancies.append(float(sum(comp.values())))   # total site occupancy
    return Crystal(lattice, frac, np.array(numbers, int), symbols,
                   np.array(masses, float), np.array(occupancies, float),
                   name=path.stem, site_labels=[s.label for s in structure],
                   disorder_assemblies=[assemblies.get(s.label, '') for s in structure],
                   disorder_groups=[groups.get(s.label, '') for s in structure])


def to_pymatgen(crystal: Crystal):
    """Convert a :class:`Crystal` to a pymatgen ``Structure``."""
    from pymatgen.core import Lattice, Structure

    return Structure(
        Lattice(crystal.lattice),
        [{s: float(o)} for s, o in zip(crystal.symbols, crystal.occupancies)],
        crystal.frac_coords,
        coords_are_cartesian=False,
        labels=[label or f'{symbol}{i + 1}' for i, (label, symbol) in
                enumerate(zip(crystal.site_labels, crystal.symbols))],
    )


def write_cif(crystal: Crystal, path: str | Path) -> None:
    """Write a :class:`Crystal` to a CIF (used to export distorted frames)."""
    from pymatgen.io.cif import CifWriter
    structure = to_pymatgen(crystal)
    # Expanded equivalent sites need unique labels in the exported P1 block.
    seen = set()
    for i, site in enumerate(structure):
        label = site.label
        if label in seen:
            label = f'{label}_p{i + 1}'
        site.label = label
        seen.add(label)
    writer = CifWriter(structure, significant_figures=10)
    block = next(iter(writer.cif_file.data.values()))
    atom_loop = next(loop for loop in block.loops if '_atom_site_label' in loop)
    for name, values in (('disorder_assembly', crystal.disorder_assemblies),
                         ('disorder_group', crystal.disorder_groups)):
        key = '_atom_site_' + name
        block.data[key] = [v or '.' for v in values]
        atom_loop.append(key)
    writer.write_file(path)
