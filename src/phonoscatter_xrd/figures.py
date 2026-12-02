"""Headless figures for atomic motion, single-crystal XRD and reflection traces."""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .structure_view import ARROW_SCALE, StructureView, element_color

INK = "#1d3544"
MUTED = "#526974"
GAIN, LOSS = "#11768b", "#bd653d"
COLORS = (GAIN, LOSS, "#76629e", "#536f38")
STYLE = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
         "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": "#adbabe",
         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelsize": 9,
         "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.facecolor": "white",
         "axes.facecolor": "white", "figure.edgecolor": "white", "savefig.facecolor": "white",
         "savefig.edgecolor": "white", "savefig.transparent": False}


def reflection_label(hkl):
    return "(" + " ".join(str(h) for h in hkl) + ")"


def heading(fig, crystal_name, mode_label):
    name = crystal_name.split(" · ")[0].replace("PbI4", "PbI₄")
    if name == "BA2PbI₄-100K":
        name = "(BA)₂PbI₄  ·  100 K"
    fig.text(.075,.965, name, fontsize=17, weight="bold", va="top")
    fig.text(.075,.914, mode_label.replace("PbI6","PbI₆"), fontsize=11, color=MUTED, va="top")


# Static exports use print-sized type and a common black axis style.
PRINT_STYLE = {
    **STYLE, "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11,
    "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
    "axes.titlecolor": "black", "axes.linewidth": .65, "axes.labelsize": 11,
    "axes.grid": False, "xtick.color": "black", "ytick.color": "black",
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": .65, "ytick.major.width": .65,
}


def _specimen(name):
    name = name.split(" · ")[0]
    if name == "BA2PbI4-100K":
        return r"$(\mathrm{BA})_2\mathrm{PbI}_4$ (100 K)"
    return name


def _mode_text(label):
    """Typeset conventional Mulliken labels while retaining other mode names."""
    label = re.sub(r"\b([ABETF])([123]?[gu]|[123])\b", r"$\1_{\2}$", label)
    return label.replace("PbI6", r"$\mathrm{PbI}_6$").replace(" · ", ", ")


def save_traces(path, name, label, times, q, hkl, delta):
    """Plot the mode coordinate and individual reflections on a shared time axis."""
    scale = 1000 if np.max(np.abs(delta)) >= 1000 else 1
    intensity_unit = r"$\Delta I$ ($10^3\,e^2$)" if scale == 1000 else r"$\Delta I$ ($e^2$)"
    with plt.rc_context(PRINT_STYLE):
        rows = len(hkl) + 1
        fig, axes = plt.subplots(rows, 1, sharex=True, squeeze=False,
                                 figsize=(6.5, .95 * rows + .78), layout="constrained")
        fig.get_layout_engine().set(w_pad=.05, h_pad=.035, hspace=.035)
        axes = axes[:, 0]
        axes[0].set_title(f"{_specimen(name)}    {_mode_text(label)}",
                          loc="left", fontsize=12, pad=7, wrap=True)
        for i, ax in enumerate(axes):
            y = q if i == 0 else delta[:, i - 1] / scale
            ax.axhline(0, color=".68", lw=.55, ls=(0, (3, 3)))
            ax.plot(times, y, lw=1.15, color="#191919" if i == 0 else "#244e76")
            ax.set_ylabel(r"$Q$ (Å)" if i == 0 else intensity_unit)
            if i:
                ax.text(1.025, .5, reflection_label(hkl[i - 1]), transform=ax.transAxes,
                        ha="left", va="center", fontsize=11)
            ax.tick_params(axis="x", bottom=i == rows - 1)
            ax.spines["bottom"].set_visible(i == rows - 1)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
            ax.margins(x=0, y=.13)
        axes[-1].set_xlabel("Time (ps)")
        fig.align_ylabels(axes)
        fig.savefig(path, dpi=200)
        plt.close(fig)


def save_movie(path, trajectory, times, samples, plane, g, values, parent, hkl, tracks, view):
    ref = trajectory.reference
    # A single cosine cycle retraces the same structures after half a period.
    # Diffraction and time markers still use every original sample.
    unique = samples // 2 + 1
    scene = StructureView(ref, trajectory.frames[:unique], trajectory.displacement_field[:unique], view)
    pictures = scene.render()
    delta = values-parent
    floor = 128*np.finfo(float).eps*max(float(np.max(parent)),1.)
    delta = np.where(abs(delta)>floor,delta,0)
    norm = max(np.abs(delta).max(),floor)
    # Orthonormal basis within the reciprocal slice, including non-orthogonal cells.
    a,b = ref.reciprocal[[i for i,ch in enumerate(plane) if ch!="0"]]
    e1 = a/np.linalg.norm(a)
    e2 = b-np.dot(b,e1)*e1
    e2 /= np.linalg.norm(e2)
    xy = g @ np.stack([e1,e2],axis=1)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(9.4,6.8))
        heading(fig,ref.name,trajectory.mode.label)
        grid = fig.add_gridspec(2,2,width_ratios=(1.45,1),height_ratios=(2.2,1),
                                top=.82,bottom=.105,left=.075,right=.955,wspace=.28,hspace=.76)
        struct = fig.add_subplot(grid[0,0])
        pattern = fig.add_subplot(grid[0,1])
        trace = fig.add_subplot(grid[1,:])
        # Keep the crystal panel large enough to distinguish shared sites and cage edges.
        struct.set_axis_off()
        struct.set_title(f"{scene.title}   ·   arrows ×{ARROW_SCALE:g}",loc="left",fontsize=10,weight="bold")
        picture = struct.imshow(pictures[0],aspect="equal")
        handles = [Line2D([],[],marker="o",ls="",markersize=7,color=element_color(s),label=s)
                   for s in dict.fromkeys(scene.elements)]
        struct.legend(handles=handles,loc="upper left",bbox_to_anchor=(0,-.015),
                      ncol=min(6,len(handles)),frameon=False,fontsize=8,handlelength=.6)
        pattern.set_title(plane+"   ·   X-ray difference pattern",loc="left",fontsize=10,weight="bold")
        pattern.set_aspect("equal",adjustable="box")
        pattern.set_facecolor("white")
        pattern.axhline(0,lw=.6,color="#c9d5d6")
        pattern.axvline(0,lw=.6,color="#c9d5d6")
        pattern.scatter(*xy.T,s=3,color="#c0cdcf")
        spots = pattern.scatter(*xy.T,s=np.zeros(len(g)),linewidths=0)
        pattern.set_xlabel("g₁ (Å⁻¹)")
        pattern.set_ylabel("g₂ (Å⁻¹)")
        keys = [Line2D([],[],ls="",marker="o",color=c,markersize=5,label=s)
                for c,s in [(GAIN,"Gain"),(LOSS,"Loss")]]
        pattern.legend(handles=keys,frameon=False,ncol=2,loc="lower right",
                       fontsize=7,handlelength=.6,columnspacing=.7,
                       bbox_to_anchor=(1,1.085))
        trace.set_facecolor("white")
        trace.set_axisbelow(True)
        trace.grid(axis="y",color="#dce4e4",lw=.7)
        trace.set_title("Reflection intensity",loc="left",fontsize=10,weight="bold",pad=7)
        lines = []
        for j,track in enumerate(tracks.T):
            scale = np.max(abs(track))
            y = track[:samples+1]/scale if scale>floor else np.zeros(samples+1)
            color = COLORS[j%len(COLORS)]
            trace.plot(times[:samples+1],y,lw=2,color=color,label=reflection_label(hkl[j]))
            dot, = trace.plot([],[],"o",ms=5,color=color,markeredgecolor="white",markeredgewidth=.7)
            lines.append((dot,y))
        trace.set(xlim=(0,times[samples]),ylim=(-1.18,1.18),xlabel="Time (ps)",ylabel="ΔI / max|ΔI|")
        trace.set_yticks([-1,0,1])
        trace.legend(frameon=False,ncol=min(4,len(lines)),fontsize=8,loc="lower right",
                     bbox_to_anchor=(1,1.00),borderaxespad=.1)
        cursor = trace.axvline(0,lw=.8,ls="--",color=MUTED)
        readout = fig.text(.955,.95,"",ha="right",va="top",family="monospace",fontsize=10,color=MUTED)
        writer = PillowWriter(fps=12)
        with writer.saving(fig,path,dpi=108):
            for i in range(samples):
                q = trajectory.amplitudes[i]
                picture.set_data(pictures[min(i, samples-i)])
                spots.set_sizes(205*abs(delta[i])/norm)
                spots.set_facecolors(np.where(delta[i]>=0,GAIN,LOSS))
                readout.set_text(f"t = {times[i]:.3f} ps\nQ = {q:+.3f} Å")
                cursor.set_xdata([times[i]]*2)
                for dot,y in lines:
                    dot.set_data([times[i]],[y[i]])
                writer.grab_frame()
        plt.close(fig)


def save_decomposition(path, crystal, observed, pairs, coefficients, residual):
    """Plot signed coefficients in basis order alongside the observed displacement."""
    scene = StructureView(crystal, [crystal.displaced(observed)], observed[None, :, :], "auto")
    n = len(pairs)
    # Small bases fit in full. For large bases retain the largest terms but keep
    # their catalog order and original mode/partner IDs on the horizontal axis.
    shown = np.arange(n) if n <= 16 else np.sort(np.argsort(-abs(coefficients), kind="stable")[:12])
    values = coefficients[shown]
    peak = int(np.argmax(abs(values)))
    multiple = any(mode.dim > 1 for mode, _ in pairs)
    labels = [f"{pairs[i][0].index}/{pairs[i][1]}" if multiple else str(pairs[i][0].index) for i in shown]
    with plt.rc_context(PRINT_STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.3, 3.0),
                                         gridspec_kw={"width_ratios": [1.14, 1]}, layout="constrained")
        fig.get_layout_engine().set(w_pad=.09, h_pad=.09, wspace=.055)
        left.imshow(scene.render(scale=3)[0])
        left.set_axis_off()
        left.set_title(_specimen(crystal.name), fontsize=12, loc="left", pad=5, wrap=True)
        left.text(0, -.04, f"{scene.title}, displacement arrows ×{ARROW_SCALE:g}",
                  fontsize=10, va="top", transform=left.transAxes)

        x = np.arange(len(shown))
        right.axhline(0, color=".57", lw=.6)
        right.vlines(x, 0, values, color=".16", lw=1)
        right.plot(x, values, "o", ms=4.1, mfc="white", mec=".12", mew=.85)
        right.set_xticks(x, labels, rotation=55 if multiple or len(shown) > 12 else 0)
        right.set_xlim(-.65, len(shown)-.35)
        xlabel = "Mode / partner" if multiple else "Mode index"
        if n > len(shown):
            xlabel += f" (largest {len(shown)} of {n} by magnitude)"
        right.set_xlabel(xlabel)
        right.set_ylabel("Coefficient (Å)")
        right.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        extent = max(abs(values))
        if extent > 0:
            right.set_ylim(min(0, min(values)) - .17 * extent,
                           max(0, max(values)) + .20 * extent)
            mode, _ = pairs[shown[peak]]
            irrep = _mode_text(mode.characters.get("irrep") or "")
            amplitude = f"{values[peak]:+.3g}".replace("-", "−")
            note = f"{irrep}  {amplitude} Å".strip()
            left_half = peak < len(shown) / 2
            right.annotate(note, (peak, values[peak]), xytext=(5 if left_half else -5, 4),
                           textcoords="offset points", ha="left" if left_half else "right",
                           va="bottom", fontsize=10)
        else:
            right.set_yticks([0])
        # The fit residual is a length per atom, distinct from a mode coefficient.
        mantissa, power = f"{residual:.2e}".split("e")
        rms = f"${mantissa}\\times10^{{{int(power)}}}$" if residual else "0"
        right.text(1, 1.035, f"Per-atom RMS residual {rms} Å", transform=right.transAxes,
                   ha="right", va="bottom", fontsize=9)
        fig.savefig(path, dpi=200)
        plt.close(fig)
