"""Orthographic, depth-sorted crystal drawings for the headless movie writer."""
from itertools import product
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from pymatgen.analysis.molecule_structure_comparator import CovalentRadius

from .io.structure import to_pymatgen, disorder_compatible
from .modes.octahedral import find_octahedra


COLORS = {"Pb": "#e1ad70", "I": "#ac90e3", "Si": "#7acacd", "Br": "#db9166",
          "Cl": "#83c681", "H": "#d6dfe4", "C": "#929fa7", "O": "#e98a82",
          "N": "#88a9e1", "Sn": "#aab9ca", "S": "#ddc267"}
BACK = (21, 39, 49)


def element_color(symbol):
    from matplotlib.colors import to_hex
    if symbol in COLORS:
        return COLORS[symbol]
    from pymatgen.vis.structure_vtk import EL_COLORS
    rgb = EL_COLORS["Jmol"].get(symbol, [160, 175, 188])
    return to_hex(np.clip(np.asarray(rgb)/255., 0, 1))


def framework(crystal, displacement):
    try:
        cages = find_octahedra(crystal)
    except ValueError:
        return None
    members = {i for c in cages for i in [c.center, *c.ligands]}
    if np.max(np.linalg.norm(displacement[list(members)], axis=1)) < .5*np.max(np.linalg.norm(displacement,axis=1)):
        return None
    anchor = max(cages, key=lambda c: np.linalg.norm(displacement[list(c.ligands)]-displacement[c.center]))
    selected = {(anchor.center, (0, 0, 0)): anchor}
    # Include each neighboring cage sharing a physical periodic ligand image.
    for other in cages:
        for i, shift in zip(anchor.ligands, anchor.images):
            for j, image in zip(other.ligands, other.images):
                if i == j:
                    selected[(other.center, tuple(shift-image))] = other
    sites, edges, faces = {}, set(), []
    def site(key):
        return sites.setdefault(key, len(sites))
    for (center, shift), cage in selected.items():
        origin = site((center, shift))
        ends = [site((i, tuple(np.add(image,shift)))) for i,image in zip(cage.ligands,cage.images)]
        edges.update((origin, end) for end in ends)
        faces.extend(tuple(ends[j] for j in face) for face in ConvexHull(cage.bonds).simplices)
    return list(sites), sorted(edges), faces, [], f"{len(selected)} connected cages" if len(selected)>1 else "Coordination octahedron"


def cell_network(crystal):
    repeats = 2 if crystal.n_atoms <= 8 else 1
    sites = []
    images_by_atom = []
    for i, frac in enumerate(crystal.frac_coords):
        wrapped = np.where(np.isclose(frac, np.rint(frac), atol=1e-8, rtol=0), np.rint(frac), frac)
        origin = -np.floor(wrapped).astype(int)
        # Include periodic images on the far faces to complete boundary bonds.
        upper = origin + repeats + (wrapped == np.floor(wrapped))
        shifts = list(product(*(range(lo, hi) for lo, hi in zip(origin, upper))))
        sites.extend((i, shift) for shift in shifts)
        images_by_atom.append(shifts)
    index = {key:n for n,key in enumerate(sites)}
    structure = to_pymatgen(crystal)
    src, dst, images, lengths = structure.get_neighbor_list(5.0)
    near = np.full(crystal.n_atoms, np.inf)
    compatible = np.array([d > 0.45 and disorder_compatible(crystal,int(i),int(j))
                           for i,j,d in zip(src,dst,lengths)], dtype=bool)
    np.minimum.at(near, src[compatible], lengths[compatible])
    edges = set()
    first_shell = compatible & (lengths <= 1.18*np.minimum(near[src], near[dst]))
    for i,j,image in zip(src[first_shell], dst[first_shell], images[first_shell]):
        for shift in images_by_atom[i]:
            a = index[(i,shift)]
            b = index.get((j,tuple(image+shift)))
            if b is not None and a != b:
                edges.add(tuple(sorted((a,b))))
    box = []
    for corner in product((0,repeats), repeat=3):
        for k in range(3):
            if corner[k]==0:
                end = list(corner)
                end[k] = repeats
                box.append(np.array([corner,end]) @ crystal.lattice)
    title = "2 × 2 × 2 cells" if repeats == 2 else "Unit cell"
    return sites, sorted(edges), [], box, title


@lru_cache(maxsize=256)
def sphere(symbol, radius):
    from PIL import ImageColor
    color = np.array(ImageColor.getrgb(element_color(symbol)))
    y,x = np.mgrid[-radius:radius+1,-radius:radius+1]/radius
    z = np.sqrt(np.maximum(0,1-x*x-y*y))
    light = np.maximum(0, -.48*x - .62*y + .62*z)
    rgb = color*(.45+.55*light[...,None]) + 65*light[...,None]**12
    rgba = np.zeros((*x.shape,4), dtype=np.uint8)
    rgba[:,:,:3] = np.clip(rgb,0,255)
    rgba[:,:,3] = 255*(x*x+y*y<=1)
    return Image.fromarray(rgba)


class StructureView:
    def __init__(self, crystal, displacement, view):
        result = framework(crystal,displacement) if view=="auto" else None
        sites,self.edges,self.faces,box,self.title = result or cell_network(crystal)
        ids = [i for i,shift in sites]
        coords = np.array([crystal.cart_coords[i]+np.array(shift)@crystal.lattice for i,shift in sites])
        self.elements = [crystal.symbols[i] for i in ids]
        # Orthographic projection retains true distances within the view plane.
        look = np.array([.54,-.83,.97])
        look /= np.linalg.norm(look)
        right = np.cross([0,0,1],look)
        right /= np.linalg.norm(right)
        axes = np.stack([right,-np.cross(look,right),look],axis=1)
        self.ref = coords @ axes
        self.motion = displacement[ids] @ axes * 5
        self.box = [edge @ axes for edge in box]
        points = np.vstack([self.ref-self.motion,self.ref+self.motion,*self.box])
        self.size = (960,600)
        self.scale = min((self.size[0]-90)/max(2,np.ptp(points[:,0])),
                         (self.size[1]-100)/max(2,np.ptp(points[:,1])))
        self.center = (points.max(axis=0)+points.min(axis=0))/2
        self.radii = [max(6,min(26,round(self.scale*.28*CovalentRadius.radius.get(s,1.2))))
                      for s in self.elements]

    def draw(self,fraction):
        canvas = Image.new("RGB", self.size, BACK)
        draw = ImageDraw.Draw(canvas,"RGBA")
        def screen(v):
            x,y = (v[:2]-self.center[:2])*self.scale
            return (round(x+self.size[0]/2),round(y+self.size[1]/2))
        points = self.ref+fraction*self.motion
        xy = [screen(p) for p in points]
        for a,b in self.box:
            draw.line((screen(a),screen(b)),fill="#46606b",width=2)
        # Fixed equilibrium bonds make the direction and scale of motion visible.
        for i,j in self.edges:
            draw.line((screen(self.ref[i]),screen(self.ref[j])),fill="#51616b",width=2)
        items = [(points[i,2],2,i) for i in range(len(xy))]
        items += [(points[[i,j],2].mean(),1,(i,j)) for i,j in self.edges]
        items += [(points[list(f),2].mean(),0,f) for f in self.faces]
        for depth, kind, obj in sorted(items):
            if kind==0:
                triangle = [xy[i] for i in obj]
                # Faces are drawn translucently so interior metal sites remain visible.
                draw.polygon(triangle, fill=(97,170,177,35))
                draw.line(triangle+[triangle[0]], fill=(122,189,193,110), width=2)
            elif kind==1:
                i,j = obj
                draw.line((xy[i],xy[j]),fill="#8faeb4",width=4)
            else:
                x,y = xy[obj]
                r = self.radii[obj]
                sprite = sphere(self.elements[obj],r)
                canvas.paste(sprite,(x-r,y-r),sprite)
        return np.asarray(canvas.resize((480,300),Image.Resampling.LANCZOS))
