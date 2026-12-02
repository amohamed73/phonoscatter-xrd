"""Portable presentation geometry from the exact Plotly display topology.

No new neighbor search or coordinate wrapping occurs here. IDs refer to the
same periodic images as the original view; source-site metadata is retained.
"""
import hashlib
import numpy as np


def studio_scene(lattice, ref_cell, ref, pos, dsp, symbols, topology, supercell,
                 arrow_scale, title, bounds, polyhedra, zone_axis,
                 occupancies=None, site_labels=None, disorder_assemblies=None,
                 disorder_groups=None):
    from .plotly3d import element_color, _covalent_radius

    source_ids = topology['atom_ids']
    atoms = []
    for index, (source, position) in enumerate(zip(source_ids, pos)):
        symbol = symbols[source]
        atoms.append(dict(id=index, site_index=int(source), element=symbol,
            x=float(position[0]), y=float(position[1]), z=float(position[2]),
            color=element_color(symbol), covalent_radius=_covalent_radius(symbol),
            image=topology['offsets'][index].astype(int).tolist(),
            label=str(site_labels[source]) if site_labels is not None else f'{symbol} {source}',
            occupancy=float(occupancies[source]) if occupancies is not None else 1.,
            disorder_assembly=str(disorder_assemblies[source]) if disorder_assemblies is not None else '',
            disorder_group=str(disorder_groups[source]) if disorder_groups is not None else ''))
    a, b, c = np.asarray(lattice) * np.asarray(supercell)[:, None]
    corners = np.array([np.zeros(3), a, b, c, a+b, a+c, b+c, a+b+c])
    pairs = [(0,1),(0,2),(0,3),(1,4),(1,5),(2,4),(2,6),(3,5),(3,6),(4,7),(5,7),(6,7)]
    arrows = [dict(start=p.tolist(), end=(p+d*arrow_scale).tolist(), color='#d97706',
                   atom_id=i, kind='displacement')
              for i, (p, d) in enumerate(zip(pos, dsp)) if np.linalg.norm(d*arrow_scale) >= .05]
    labels = []
    span = float(np.linalg.norm([a,b,c], axis=1).mean())
    origin = np.full(3, -.28*span)
    for axis, lab, color in zip(lattice, 'abc', ('#e03b3b','#1f9d3b','#2f6fe0')):
        end = origin + axis / np.linalg.norm(axis) * .32 * span
        arrows.append(dict(start=origin.tolist(),end=end.tolist(),color=color,kind='axis'))
        labels.append(dict(position=end.tolist(),text=lab,color=color))
    if zone_axis is not None and any(zone_axis):
        center = .5*(a+b+c)
        direction = np.asarray(zone_axis) @ lattice
        direction = direction / np.linalg.norm(direction) * span * .85
        arrows.append(dict(start=(center-direction).tolist(),end=(center+direction).tolist(),
                           color='#0f9d58',kind='zone'))
        labels.append(dict(position=(center+direction).tolist(),text=f'{list(zone_axis)} → detector',color='#0f9d58'))
    identity = hashlib.sha256()
    for array in (ref, ref_cell, topology['atom_ids'], topology['offsets']):
        identity.update(np.asarray(array).tobytes())
    identity.update(repr((symbols,supercell,polyhedra,zone_axis)).encode())
    scene = dict(schema='studio.structure.v1', kind='crystal', title=title or 'Atomic structure',
        identity=identity.hexdigest(), atoms=atoms,
        contacts=[dict(start=int(i),end=int(j)) for i,j in topology['bonds']],
        polyhedra=[dict(vertices=pos[ids].tolist(),faces=faces.tolist(),atom_ids=ids.tolist(),
                       color='#7aa9b5', edge_color='#3e7180')
                   for ids,faces in zip(topology['polyhedra'],topology['poly_faces'])],
        cell_edges=[dict(start=corners[i].tolist(),end=corners[j].tolist()) for i,j in pairs],
        arrows=arrows, annotations=labels,
        note=f'Display contacts use the original reference topology. Displacement arrows ×{arrow_scale:g}.',
        defaults=dict(show_polyhedra=bool(topology['polyhedra'])))
    if bounds is not None:
        center, radius = bounds
        scene['bounds'] = dict(center=np.asarray(center).tolist(),radius=float(radius))
    return scene
