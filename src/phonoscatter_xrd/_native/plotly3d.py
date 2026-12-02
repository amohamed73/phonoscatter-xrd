"""Crystal meshes, periodic topology and camera bounds from phonoscatter.viz.plotly3d."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import plotly.graph_objects as go

PLOT_BG = "#ffffff"
PLOT_FG = "#232936"
GRID = "rgba(70,85,115,0.16)"
FONT_STACK = ("-apple-system, BlinkMacSystemFont, 'Segoe UI', "
              "Helvetica Neue, Arial, sans-serif")

# Jmol-ish CPK colours; anything missing falls back to pymatgen's table.
_EL_COLORS = {
    "H": "#ECECEC", "C": "#5A5A5A", "N": "#3050F8", "O": "#FF3B30",
    "F": "#90E050", "Na": "#AB5CF2", "Mg": "#8AFF00", "Al": "#BFA6A6",
    "Si": "#F0C8A0", "P": "#FF8000", "S": "#FFFF30", "Cl": "#1FF01F",
    "K": "#8F40D4", "Ca": "#3DFF00", "Ti": "#BFC2C7", "V": "#A6A6AB",
    "Cr": "#8A99C7", "Mn": "#9C7AC7", "Fe": "#E06633", "Co": "#F090A0",
    "Ni": "#50D050", "Cu": "#C88033", "Zn": "#7D80B0", "Sr": "#00FF00",
    "Y": "#94FFFF", "Zr": "#94E0E0", "Nb": "#73C2C9", "Mo": "#54B5B5",
    "Ba": "#00C900", "La": "#70D4FF", "Ce": "#FFFFC7", "Pb": "#575961",
    "Bi": "#9E4FB5", "Ta": "#4DA6FF", "W": "#2194D6",
}


def element_color(symbol: str) -> str:
    if symbol in _EL_COLORS:
        return _EL_COLORS[symbol]
    try:
        from pymatgen.vis.structure_vtk import EL_COLORS
        r, g, b = EL_COLORS["Jmol"][symbol]
        return f"rgb({r},{g},{b})"
    except Exception:
        return "#B8B8B8"


def _covalent_radius(symbol: str) -> float:
    try:
        from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
        return float(CovalentRadius.radius[symbol])
    except Exception:
        return 1.2


def display_radius(symbol: str) -> float:
    return float(np.clip(0.34 * _covalent_radius(symbol), 0.28, 0.62))


# ---------------------------------------------------------------- meshes
def _unit_sphere(nu: int = 13, nv: int = 8):
    u = np.linspace(0, 2 * np.pi, nu)
    v = np.linspace(0, np.pi, nv)
    uu, vv = np.meshgrid(u, v)
    x = (np.sin(vv) * np.cos(uu)).ravel()
    y = (np.sin(vv) * np.sin(uu)).ravel()
    z = np.cos(vv).ravel()
    faces = []
    for i in range(nv - 1):
        for j in range(nu - 1):
            a = i * nu + j
            faces.append((a, a + 1, a + nu))
            faces.append((a + 1, a + nu + 1, a + nu))
    return np.column_stack([x, y, z]), np.array(faces)


_SPH_V, _SPH_F = _unit_sphere()


def _cylinder(p0, p1, radius, nsides: int = 8):
    """Vertices/faces of a cylinder between two points."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    axis = p1 - p0
    length = np.linalg.norm(axis)
    if length < 1e-9:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    axis = axis / length
    ref = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    n1 = np.cross(axis, ref); n1 /= np.linalg.norm(n1)
    n2 = np.cross(axis, n1)
    th = np.linspace(0, 2 * np.pi, nsides, endpoint=False)
    ring = radius * (np.outer(np.cos(th), n1) + np.outer(np.sin(th), n2))
    verts = np.vstack([p0 + ring, p1 + ring])
    faces = []
    for j in range(nsides):
        k = (j + 1) % nsides
        faces.append((j, k, j + nsides))
        faces.append((k, k + nsides, j + nsides))
    return verts, np.array(faces)


def _cone(tip, base_center, radius, nsides: int = 12):
    tip, base_center = np.asarray(tip, float), np.asarray(base_center, float)
    axis = tip - base_center
    length = np.linalg.norm(axis)
    if length < 1e-9:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    axis = axis / length
    ref = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    n1 = np.cross(axis, ref); n1 /= np.linalg.norm(n1)
    n2 = np.cross(axis, n1)
    th = np.linspace(0, 2 * np.pi, nsides, endpoint=False)
    ring = base_center + radius * (np.outer(np.cos(th), n1) + np.outer(np.sin(th), n2))
    verts = np.vstack([ring, tip[None, :], base_center[None, :]])
    faces = []
    for j in range(nsides):
        k = (j + 1) % nsides
        faces.append((j, k, nsides))          # side
        faces.append((k, j, nsides + 1))      # base
    return verts, np.array(faces)


def _merge(meshes):
    """Merge (verts, faces) pairs into single arrays."""
    all_v, all_f, off = [], [], 0
    for v, f in meshes:
        if len(v) == 0:
            continue
        all_v.append(v)
        all_f.append(f + off)
        off += len(v)
    if not all_v:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.vstack(all_v), np.vstack(all_f)


def _mesh_trace(verts, faces, color, name, opacity=1.0):
    return go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=color, opacity=opacity, name=name, showlegend=False,
        hoverinfo="skip", flatshading=False,
        lighting=dict(ambient=0.42, diffuse=0.85, specular=0.35,
                      roughness=0.45, fresnel=0.12),
        lightposition=dict(x=2000, y=1200, z=2500),
    )


# ---------------------------------------------------------- structure view
def _replicated_atoms(reference_frac, supercell):
    """Reference atom/image membership shared by meshes and scene bounds."""
    box = np.asarray(supercell, float)
    atom_idx, offsets = [], []
    for na in range(-1, int(box[0]) + 1):
        for nb in range(-1, int(box[1]) + 1):
            for nc in range(-1, int(box[2]) + 1):
                shift = np.array([na, nb, nc], float)
                inside = np.all(((reference_frac + shift) > -0.06) &
                                ((reference_frac + shift) < box + 0.06), axis=1)
                sel = np.where(inside)[0]
                if len(sel):
                    atom_idx.append(sel)
                    offsets.append(np.repeat(shift[None, :], len(sel), axis=0))
    if not atom_idx:
        if len(reference_frac) == 0:
            return np.empty(0, dtype=int), np.empty((0, 3), dtype=float)
        raise ValueError("no atoms inside the requested display supercell")
    return np.concatenate(atom_idx), np.vstack(offsets)



def structure_topology(reference_frac, lattice, symbols, supercell=(2, 2, 2),
                       polyhedra=None, bond_cutoff=None, *,
                       disorder_assemblies=None, disorder_groups=None):
    """Fixed display geometry, including full periodic coordination shells.

    Only ligand images missing around already displayed centers are appended.
    This is a rendering map into the original atoms, never a larger physical
    crystal. It is shared by Python snapshots, movie bounds and JS playback.
    """
    ref = np.ascontiguousarray(reference_frac, dtype=float).reshape(-1, 3)
    cell = np.ascontiguousarray(lattice, dtype=float).reshape(3, 3)
    return _cached_structure_topology(ref.tobytes(), cell.tobytes(), tuple(symbols),
                                     tuple(supercell), tuple(polyhedra) if polyhedra else None,
                                     bond_cutoff, tuple(disorder_assemblies or ('',) * len(symbols)),
                                     tuple(disorder_groups or ('',) * len(symbols)))


@lru_cache(maxsize=16)
def _cached_structure_topology(ref_bytes, cell_bytes, symbols, supercell, polyhedra, bond_cutoff,
                               assemblies, groups):
    from itertools import product
    from scipy.spatial import ConvexHull, cKDTree

    ref = np.frombuffer(ref_bytes, dtype=float).reshape(-1, 3)
    cell = np.frombuffer(cell_bytes, dtype=float).reshape(3, 3)
    atom_ids, offsets = _replicated_atoms(ref, supercell)
    ids, shifts = atom_ids.tolist(), offsets.tolist()
    membership = {(i, *map(int, offset)): j for j, (i, offset) in enumerate(zip(ids, shifts))}
    cov = {symbol: _covalent_radius(symbol) for symbol in set(symbols)}
    shells, poly_faces, cage_bonds = [], [], []
    def compatible(i, j):
        return not (assemblies[i] == assemblies[j]
                    and groups[i] and groups[j] and groups[i] != groups[j])
    if polyhedra and all(el in symbols for el in polyhedra):
        central, ligand = polyhedra
        centers = [j for j, i in enumerate(ids) if symbols[i] == central]
        ligands = np.flatnonzero(np.asarray(symbols) == ligand)
        cut = min(3.5, 1.25 * (cov[central] + cov[ligand]))
        # Reuse the same scientifically checked periodic sixfold shells as
        # the geometry provider. Split-site alternatives must never become a
        # fictitious 10-vertex cage; shared untagged ligands remain shared.
        octahedra = {}
        try:
            from ..io.structure import Crystal
            from ..modes.octahedral import find_octahedra
            reference = Crystal(cell, ref, np.zeros(len(symbols), int), list(symbols),
                                np.ones(len(symbols)), disorder_assemblies=list(assemblies),
                                disorder_groups=list(groups))
            octahedra = {c.center: c for c in find_octahedra(reference, central, ligand)}
        except ValueError:
            pass  # Other coordination polyhedra retain the general shell view.
        if octahedra:
            for center_index in centers:
                atom = ids[center_index]
                cage = octahedra[atom]
                shell = []
                for neighbor, relative_offset in zip(cage.ligands, cage.images):
                    offset = relative_offset + shifts[center_index]
                    key = (neighbor, *map(int, offset))
                    if key not in membership:
                        membership[key] = len(ids)
                        ids.append(neighbor)
                        shifts.append(offset.tolist())
                    shell.append(membership[key])
                    cage_bonds.append(tuple(sorted((center_index, membership[key]))))
                shells.append(np.asarray(shell, dtype=int))
                poly_faces.append(ConvexHull(cage.bonds).simplices)
        elif centers and len(ligands):
            center_frac = ref[np.asarray(ids)[centers]] + np.asarray(shifts)[centers]
            # A Cartesian ball of radius cut projects onto fractional axis k
            # with half-width cut*||inv(cell)[:, k]||, also for skew cells.
            extent = cut * np.linalg.norm(np.linalg.inv(cell), axis=0)
            lower = np.ceil(center_frac.min(0) - ref[ligands].max(0) - extent).astype(int)
            upper = np.floor(center_frac.max(0) - ref[ligands].min(0) + extent).astype(int)
            candidate_ids, candidate_offsets = [], []
            for offset in product(*(range(a, b + 1) for a, b in zip(lower, upper))):
                candidate_ids.extend(ligands)
                candidate_offsets.extend([offset] * len(ligands))
            candidate_ids = np.asarray(candidate_ids, dtype=int)
            candidate_offsets = np.asarray(candidate_offsets, dtype=float).reshape(-1, 3)
            candidate_pos = (ref[candidate_ids] + candidate_offsets) @ cell
            tree = cKDTree(candidate_pos)
            for center_index, center in zip(centers, center_frac @ cell):
                near = sorted(k for k in tree.query_ball_point(center, cut)
                              if compatible(ids[center_index], int(candidate_ids[k])))
                # Unlabelled/independent alternatives cannot be inferred just
                # by drawing a convex hull through mutually exclusive sites.
                if any(not compatible(int(candidate_ids[a]), int(candidate_ids[b]))
                       for a in near for b in near):
                    continue
                if len(near) < 4:
                    continue
                try:
                    hull = ConvexHull(candidate_pos[near])
                except Exception:
                    continue
                shell = []
                for index in near:
                    atom, offset = int(candidate_ids[index]), candidate_offsets[index]
                    key = (atom, *map(int, offset))
                    if key not in membership:
                        membership[key] = len(ids)
                        ids.append(atom)
                        shifts.append(offset.tolist())
                    shell.append(membership[key])
                shells.append(np.asarray(shell, dtype=int))
                poly_faces.append(hull.simplices)
    ids, shifts = np.asarray(ids, dtype=int), np.asarray(shifts, dtype=float).reshape(-1, 3)
    pos = (ref[ids] + shifts) @ cell
    syms = [symbols[i] for i in ids]
    radius = bond_cutoff if bond_cutoff else min(3.5, 2.4 * max(cov.values(), default=0.0))
    pairs = [(i, j) for i, j in sorted(cKDTree(pos).query_pairs(radius))
             if compatible(ids[i], ids[j])
             and np.linalg.norm(pos[i] - pos[j]) < min(3.5, 1.2 * (cov[syms[i]] + cov[syms[j]]))]
    pairs = sorted(set(pairs).union(cage_bonds))
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    # Prevent one caller accidentally changing every subsequent movie.
    for array in (ids, shifts, pairs, *shells, *poly_faces):
        array.setflags(write=False)
    return dict(atom_ids=ids, offsets=shifts, bonds=pairs,
                polyhedra=tuple(shells), poly_faces=tuple(poly_faces))


def structure_figure(lattice: np.ndarray, frac: np.ndarray, symbols: list[str],
                     disp: np.ndarray, supercell=(2, 2, 2), arrow_scale: float = 6.0,
                     bond_cutoff: float | None = None, title: str = "",
                     scene_bounds: tuple | None = None,
                     polyhedra: tuple | None = None,
                     zone_axis: tuple | None = None,
                     ref_frac: np.ndarray | None = None,
                     ref_lattice: np.ndarray | None = None,
                     disorder_assemblies=None, disorder_groups=None,
                     occupancies=None, site_labels=None, studio_envelope=None) -> go.Figure:
    """Lit 3D crystal view with bonds, cell edges and displacement arrows.

    ``scene_bounds`` = (center(3,), radius) fixes the 3D axis ranges so the view
    does not rescale ("breathe") frame-to-frame during an animation.  Pass the
    output of :func:`trajectory_scene_bounds` for a stable movie.
    ``zone_axis`` = [u,v,w] draws the diffraction viewing direction as a bold
    green arrow (the real-space direction the detector looks DOWN), so the
    abstract 'zone axis' control is visible on the crystal.

    ``ref_frac`` = the UNDISTORTED fractional coordinates.  Everything that
    decides *what is drawn* -- which boundary images are included, which atom
    pairs are bonded, which ligands make up a polyhedron -- is derived from the
    reference and then held fixed, while only the *positions* follow the frame.
    Pass ``ref_lattice`` as well for strain trajectories so bond and polyhedron
    connectivity do not change as the cell dimensions evolve.
    Deciding those per frame instead makes atoms, bonds and whole polyhedra
    blink in and out as distances drift across a cutoff during playback.
    """
    lattice = np.asarray(lattice, float)
    frac = np.asarray(frac, float)
    disp = np.asarray(disp, float)
    ref = frac if ref_frac is None else np.asarray(ref_frac, float)

    # Replicate over the supercell INCLUDING boundary images (atoms whose
    # fractional coordinates land within eps of the box faces). Without
    # them, face/edge atoms show dangling bonds or float bond-less outside
    # the box. Gamma modes displace every image identically, so boundary
    # duplicates are exact copies -- safe to draw.
    # Membership is decided on the REFERENCE cell so the atom set is identical
    # in every frame (an atom sitting on a face must not drop out when the
    # distortion nudges it across the boundary).
    n1, n2, n3 = supercell
    disp = disp.reshape(len(frac), 3)
    ref_cell = lattice if ref_lattice is None else np.asarray(ref_lattice, float)
    topology = structure_topology(ref, ref_cell, symbols, supercell, polyhedra, bond_cutoff,
                                  disorder_assemblies=disorder_assemblies, disorder_groups=disorder_groups)
    atom_idx, offsets = topology['atom_ids'], topology['offsets']
    pos = (frac[atom_idx] + offsets) @ lattice        # this frame
    dsp = disp[atom_idx]
    syms = [symbols[j] for j in atom_idx]

    fig = go.Figure()

    # atoms: one merged mesh per element
    for el in sorted(set(syms)):
        idx = [i for i, s in enumerate(syms) if s == el]
        r = display_radius(el)
        meshes = [(_SPH_V * r + pos[i], _SPH_F) for i in idx]
        v, f = _merge(meshes)
        fig.add_trace(_mesh_trace(v, f, element_color(el), el))
        fig.add_trace(go.Scatter3d(               # invisible hover anchors
            x=pos[idx, 0], y=pos[idx, 1], z=pos[idx, 2],
            mode="markers", marker=dict(size=1, opacity=0.0),
            name=el, showlegend=True,
            customdata=[[site_labels[atom_idx[i]] if site_labels is not None else '',
                         float(occupancies[atom_idx[i]]) if occupancies is not None else 1.,
                         disorder_assemblies[atom_idx[i]] if disorder_assemblies is not None else '',
                         disorder_groups[atom_idx[i]] if disorder_groups is not None else ''] for i in idx],
            hovertemplate=f"<b>{el}</b><br>x=%{{x:.2f}} y=%{{y:.2f}} z=%{{z:.2f}} Å"
                          "<br>site %{customdata[0]} · occupancy %{customdata[1]:.4f}"
                          "<br>disorder assembly %{customdata[2]} / group %{customdata[3]}"
                          "<extra></extra>",
        ))

    # bonds: merged grey cylinders (KD-tree neighbour search, not O(n^2)).
    # Element-pair cutoff 1.2 x (sum of covalent radii), capped at 3.5 A --
    # a fixed 2.6 A cap silently dropped Pb-I (~3.2 A) and other halide bonds.
    # Which pairs are bonded is decided ONCE on the reference geometry; the
    # cylinders are then drawn between the moving atoms, so a bond stretches
    # with the distortion instead of vanishing when it passes the cutoff.
    n = len(pos)
    bond_meshes = [_cylinder(pos[i], pos[j], 0.09) for i, j in topology['bonds']]
    if bond_meshes:
        v, f = _merge(bond_meshes)
        bond_trace = _mesh_trace(v, f, "#78808f", "bonds", opacity=1.0)
        # matte lighting: specular highlights were washing far-side bonds
        # out to near-white, which read as broken sticks
        bond_trace.update(lighting=dict(ambient=0.6, diffuse=0.55,
                                        specular=0.03, roughness=0.9,
                                        fresnel=0.0))
        fig.add_trace(bond_trace)

    # coordination polyhedra, e.g. ("Pb", "I") -> PbI6 octahedra
    if topology['polyhedra']:
        c_el, l_el = polyhedra
        v, f = _merge([(pos[ids], faces) for ids, faces in
                       zip(topology['polyhedra'], topology['poly_faces'])])
        fig.add_trace(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color=element_color(c_el), opacity=0.32,
            flatshading=True, hoverinfo="skip", showlegend=False,
            name=f"{c_el}-{l_el} polyhedra",
            lighting=dict(ambient=0.55, diffuse=0.7, specular=0.15),
        ))

    # displacement arrows (shaft + cone), merged
    arrow_meshes = []
    for i in range(n):
        vec = dsp[i] * arrow_scale
        ln = np.linalg.norm(vec)
        if ln < 0.05:
            continue
        tip = pos[i] + vec
        shaft_end = pos[i] + vec * 0.72
        arrow_meshes.append(_cylinder(pos[i], shaft_end, 0.055))
        arrow_meshes.append(_cone(tip, shaft_end, 0.14))
    # Keep the arrow trace present at Q=0. Removing it shifts all subsequent
    # trace indices, which makes Plotly reuse unrelated WebGL trace state.
    v, f = _merge(arrow_meshes)
    fig.add_trace(_mesh_trace(v, f, "#d97706", "displacements"))

    # box edges: outer supercell boundary (solid) + one parent cell (faint)
    def _box_lines(va, vb, vc):
        corners = [np.zeros(3), va, vb, vc, va + vb, va + vc, vb + vc,
                   va + vb + vc]
        edges = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 4), (2, 6),
                 (3, 5), (3, 6), (4, 7), (5, 7), (6, 7)]
        ex, ey, ez = [], [], []
        for p, q in edges:
            ex += [corners[p][0], corners[q][0], None]
            ey += [corners[p][1], corners[q][1], None]
            ez += [corners[p][2], corners[q][2], None]
        return ex, ey, ez

    a, b, c = lattice
    ex, ey, ez = _box_lines(n1 * a, n2 * b, n3 * c)
    fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines",
                               line=dict(color="rgba(55,66,88,0.8)", width=4),
                               hoverinfo="skip", showlegend=False))
    if (n1, n2, n3) != (1, 1, 1):
        ex, ey, ez = _box_lines(a, b, c)
        fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines",
                                   line=dict(color="rgba(55,66,88,0.25)",
                                             width=2),
                                   hoverinfo="skip", showlegend=False))

    # crystal-axis triad (a,b,c) anchored at the origin, labelled
    span = (np.linalg.norm(n1 * a) + np.linalg.norm(n2 * b)
            + np.linalg.norm(n3 * c)) / 3
    tri_len = 0.32 * span
    for vec, lab, col in ((a, "a", "#e03b3b"), (b, "b", "#1f9d3b"),
                          (c, "c", "#2f6fe0")):
        u = vec / np.linalg.norm(vec) * tri_len
        origin = np.array([-0.28 * span, -0.28 * span, -0.28 * span])
        fig.add_trace(go.Scatter3d(
            x=[origin[0], origin[0] + u[0]], y=[origin[1], origin[1] + u[1]],
            z=[origin[2], origin[2] + u[2]], mode="lines+text",
            line=dict(color=col, width=6), text=["", lab],
            textposition="top center",
            textfont=dict(color=col, size=13), hoverinfo="skip",
            showlegend=False))

    # diffraction zone axis: the real-space direction [uvw] the detector looks
    # down (t = u a + v b + w c), drawn through the cell centre as a bold arrow
    if zone_axis is not None and any(zone_axis):
        centre = 0.5 * (n1 * a + n2 * b + n3 * c)
        t = np.array(zone_axis, float) @ lattice
        t = t / np.linalg.norm(t) * span * 0.85
        p0, p1 = centre - t, centre + t
        av, af = _cylinder(p0, p1, 0.05)
        cv, cf = _cone(p1 + (p1 - p0) / np.linalg.norm(p1 - p0) * 0.3, p1, 0.14)
        v, f = _merge([(av, af), (cv, cf)])
        fig.add_trace(_mesh_trace(v, f, "#0f9d58", "zone axis", opacity=0.9))
        fig.add_trace(go.Scatter3d(
            x=[p1[0]], y=[p1[1]], z=[p1[2]], mode="text",
            text=[f"[{zone_axis[0]} {zone_axis[1]} {zone_axis[2]}] →detector"],
            textfont=dict(color="#0f9d58", size=12), hoverinfo="skip",
            showlegend=False))

    if scene_bounds is not None:
        c, r = scene_bounds
        c = np.asarray(c, float)
        axis_x = dict(visible=False, range=[c[0] - r, c[0] + r])
        axis_y = dict(visible=False, range=[c[1] - r, c[1] + r])
        axis_z = dict(visible=False, range=[c[2] - r, c[2] + r])
        scene = dict(xaxis=axis_x, yaxis=axis_y, zaxis=axis_z,
                     aspectmode="cube", bgcolor=PLOT_BG,
                     camera=dict(eye=dict(x=1.6, y=1.25, z=0.9)))
    else:
        axis = dict(visible=False)
        scene = dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="data",
                     bgcolor=PLOT_BG, camera=dict(eye=dict(x=1.6, y=1.25, z=0.9)))
    fig.update_layout(
        scene=scene,
        paper_bgcolor=PLOT_BG,
        font=dict(color=PLOT_FG, family=FONT_STACK),
        title=dict(text=title, x=0.5, font=dict(size=14, color=PLOT_FG)),
        margin=dict(l=0, r=0, t=34, b=0), autosize=True,
        legend=dict(orientation="h", y=0.02, x=0.02,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
        uirevision="structure",           # keep camera on updates
    )
    for index, trace in enumerate(fig.data):
        trace.uid = f"structure-{index}-{trace.type}"
    from .studio_scene import studio_scene
    fig.update_layout(meta=dict(studio_scene=studio_scene(
        lattice, ref_cell, ref, pos, dsp, symbols, topology, supercell,
        arrow_scale, title, scene_bounds, polyhedra, zone_axis,
        occupancies, site_labels, disorder_assemblies, disorder_groups)))
    if studio_envelope is not None:
        fig.layout.meta['studio_scene']['fit_points'] = studio_envelope
    return fig


def trajectory_scene_bounds(traj, supercell=(2, 2, 2), arrow_scale: float = 6.0,
                             zone_axis: tuple | None = None,
                             polyhedra: tuple | None = None):
    """(center, radius) enclosing every frame of a trajectory's supercell +
    arrows, so all frames share one fixed 3D box (no per-frame rescaling)."""
    topology = structure_topology(traj.reference.frac_coords, traj.reference.lattice,
                                  traj.reference.symbols, supercell, polyhedra,
                                  disorder_assemblies=traj.reference.disorder_assemblies,
                                  disorder_groups=traj.reference.disorder_groups)
    atom_idx, offsets = topology['atom_ids'], topology['offsets']
    atom_pad = max((display_radius(s) for s in traj.reference.symbols), default=0.0)
    corners = np.array([(i, j, k) for i in (0, supercell[0])
                        for j in (0, supercell[1])
                        for k in (0, supercell[2])], float)
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for frame, dcart in zip(traj.frames, traj.displacement_field):
        p = (frame.frac_coords[atom_idx] + offsets) @ frame.lattice
        cell = np.asarray(supercell)[:, None] * frame.lattice
        span = np.linalg.norm(cell, axis=1).mean()
        origin = np.full(3, -0.28 * span)
        triad = (origin + frame.lattice / np.linalg.norm(
            frame.lattice, axis=1)[:, None] * 0.32 * span)
        pts = [p, p + dcart[atom_idx] * arrow_scale,
               corners @ frame.lattice, origin[None, :], triad]
        if zone_axis is not None and any(zone_axis):
            direction = np.asarray(zone_axis) @ frame.lattice
            direction = direction / np.linalg.norm(direction)
            centre = cell.sum(axis=0) / 2
            pts.append(np.vstack([centre - direction * span * 0.85,
                                  centre + direction * (span * 0.85 + 0.3)]))
        pts = np.vstack(pts)
        lo = np.minimum(lo, pts.min(0) - atom_pad)
        hi = np.maximum(hi, pts.max(0) + atom_pad)
    center = 0.5 * (lo + hi)
    radius = max(0.5 * float((hi - lo).max()) * 1.08, 1e-3)
    return center, radius
