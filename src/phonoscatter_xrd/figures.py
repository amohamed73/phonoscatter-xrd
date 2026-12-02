"""Headless single-mode figures for the PhonoScatter X-ray workflow."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator
import numpy as np

from .modes.octahedral import find_octahedra

INK = "#24353f"
COLORS = ("#216a92", "#b05232", "#61723b", "#725595")
STYLE = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
         "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": "#94a2aa"}


def reflection_label(hkl):
    return "(" + " ".join(str(h) for h in hkl) + ")"


def save_traces(path, label, times, q, hkl, delta):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(hkl)+1, 1, figsize=(7.4, 1.55*(len(hkl)+1)+0.55),
                                 sharex=True, layout="constrained")
        fig.suptitle(label.replace("PbI6", "PbI₆"), fontsize=13)
        series = [(q, "Q (Å)", "Imposed displacement", INK)]
        for col, reflection in enumerate(hkl):
            series.append((delta[:, col]/1000, "ΔI (10³ e²)", reflection_label(reflection),
                           COLORS[col % len(COLORS)]))
        for ax, (y, unit, title, color) in zip(axes, series):
            ax.axhline(0, color="#c1c9cc", lw=0.8)
            ax.plot(times, y, color=color, lw=2.1)
            ax.set_title(title, fontsize=10, loc="left", pad=3)
            ax.set_ylabel(unit)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.margins(x=0, y=0.18)
        axes[-1].set_xlabel("Time (ps)")
        fig.savefig(path, dpi=155)
        plt.close(fig)


def structure_panel(ax, crystal, displacement):
    # Draw the same cage and periodic ligand images in every frame. All atoms
    # in the cell still enter the structure-factor calculation.
    try:
        cages = find_octahedra(crystal)
    except ValueError:
        cages = []
    edges = []
    if cages:
        # Choose the cage with the largest relative motion, including shared ligands.
        cage = max(cages, key=lambda c: np.linalg.norm(displacement[list(c.ligands)] -
                                                       displacement[c.center]))
        indices = [cage.center, *cage.ligands]
        origin = crystal.cart_coords[cage.center]
        coords = np.vstack([origin, crystal.cart_coords[list(cage.ligands)] + cage.images @ crystal.lattice])
        edges = [(0, i) for i in range(1, 7)]
        title = f"One {crystal.symbols[cage.center]}{crystal.symbols[cage.ligands[0]]}₆ cage"
    else:
        indices = list(range(crystal.n_atoms))
        coords = crystal.cart_coords
        title = "Unit cell"
    # View slightly off a, so that overlapping sites in a straight projection separate.
    view = np.array([1., .38, .28])
    view /= np.linalg.norm(view)
    x = np.cross([0., 0., 1.], view)
    x /= np.linalg.norm(x)
    axes = np.stack([x, np.cross(view, x)], axis=1)
    ref = (coords-coords.mean(axis=0)) @ axes
    motion = (displacement[indices] @ axes)
    elements = np.array(crystal.symbols)[indices]
    colors = {"Pb": "#485d70", "I": "#9777ac", "Br": "#a75a36", "Cl": "#578561",
              "C": "#64757c", "H": "#ccd2d6", "N": "#4a83ac"}
    extent = max(np.max(np.abs(ref)), 1.) * 1.35 + 5 * np.max(np.abs(motion))
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal")
    ax.set_axis_off()
    ax.set_title(title + "  ·  displacement ×5", fontsize=11)
    ax.scatter(*ref.T, s=72, facecolors="none", edgecolors="#a8afb6", linewidths=1)
    bonds = LineCollection([], colors="#8b969d", linewidths=1.5, zorder=1)
    ax.add_collection(bonds)
    layers = []
    for el in dict.fromkeys(elements):
        mask = elements == el
        size = 145 if el == "Pb" else 85 if cages else 25
        dots = ax.scatter(*ref[mask].T, s=size, color=colors.get(el, "#73818c"),
                          edgecolors="white", linewidths=0.65, label=el, zorder=3)
        layers.append((mask, dots))
    ax.legend(loc="lower center", ncol=min(5, len(layers)), fontsize=8, frameon=False,
              handletextpad=0.2, columnspacing=0.7)

    def update(fraction):
        points = ref + 5 * fraction * motion
        bonds.set_segments([[points[i], points[j]] for i, j in edges])
        for mask, dots in layers:
            dots.set_offsets(points[mask])
    return update


def save_movie(path, trajectory, times, samples, plane, g, values, parent, hkl, tracks):
    # The driving coordinate is strictly periodic; one full cycle loops exactly.
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(8, 5.8))
        grid = fig.add_gridspec(2, 2, height_ratios=[2.6, 1], wspace=.32, hspace=.61,
                                left=.10, right=.94, bottom=.12, top=.80)
        structure = fig.add_subplot(grid[0, 0])
        pattern = fig.add_subplot(grid[0, 1])
        trace = fig.add_subplot(grid[1, :])
        fig.suptitle(trajectory.mode.label.replace("PbI6", "PbI₆"), fontsize=13, y=.975)
        amplitude = trajectory.amplitudes[0]
        set_structure = structure_panel(structure, trajectory.reference,
                                        amplitude * trajectory.direction.reshape(-1, 3))
        rows = [i for i, letter in enumerate(plane) if letter != "0"]
        a, b = trajectory.reference.reciprocal[rows]
        e1 = a / np.linalg.norm(a)
        e2 = b - np.dot(b, e1)*e1
        e2 /= np.linalg.norm(e2)
        xy = g @ np.stack([e1, e2], axis=1)
        delta = values - parent
        norm = max(float(np.abs(delta).max()), 1e-12)
        pattern.scatter(*xy.T, s=2, color="#d3dadd")
        spots = pattern.scatter(*xy.T, s=np.ones(len(g)), linewidths=0)
        pattern.set_title(plane + "   ·   change in X-ray intensity", fontsize=11)
        pattern.set_aspect("equal", adjustable="datalim")
        pattern.set_xlabel("g₁ (Å⁻¹)", fontsize=9)
        pattern.set_ylabel("g₂ (Å⁻¹)", fontsize=9)
        pattern.tick_params(labelsize=8)
        # Absolute intensity changes can have very different scales across reflections.
        for j, track in enumerate(tracks.T):
            scale = np.max(abs(track)) or 1.
            trace.plot(times[:samples+1], track[:samples+1]/scale, lw=1.8,
                       color=COLORS[j % len(COLORS)], label=reflection_label(hkl[j]))
        trace.set(xlim=(0, times[samples]), ylim=(-1.16, 1.16),
                  xlabel="Time (ps)", ylabel="ΔI / max|ΔI|")
        trace.set_yticks([-1, 0, 1])
        trace.legend(loc="upper center", bbox_to_anchor=(0.24, 1.32), ncol=min(4, len(hkl)),
                     fontsize=8, frameon=False)
        cursor = trace.axvline(0, color=INK, lw=1, ls="--")
        fig.text(.73, .895, "Blue gain   /   Orange loss   ·   spot area ∝ |ΔI|",
                 ha="center", fontsize=8, color=INK)
        writer = PillowWriter(fps=12)
        with writer.saving(fig, path, dpi=100):
            for i in range(samples):
                set_structure(trajectory.amplitudes[i]/amplitude)
                spots.set_sizes(200 * abs(delta[i]) / norm)
                spots.set_facecolors(np.where(delta[i, :, None] >= 0, "#216a92", "#b05232").ravel().tolist())
                cursor.set_xdata([times[i], times[i]])
                writer.grab_frame()
        plt.close(fig)
