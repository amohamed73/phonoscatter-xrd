"""Headless figures for atomic motion, single-crystal XRD and reflection traces."""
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


def save_traces(path, name, label, times, q, hkl, delta):
    with plt.rc_context(STYLE):
        rows = len(hkl)+1
        fig,axes = plt.subplots(rows,1,figsize=(8,1.37*rows+1.55),sharex=True)
        fig.subplots_adjust(top=.80, bottom=.11, left=.14, right=.96, hspace=.65)
        heading(fig,name,label)
        series = [(q,"Q (Å)","Displacement",INK)]
        series += [(delta[:,j]/1000,"ΔI (10³ e²)",reflection_label(row),COLORS[j%len(COLORS)])
                   for j,row in enumerate(hkl)]
        for ax,(y,unit,title,color) in zip(axes,series):
            ax.set_facecolor("white")
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dde4e3",linewidth=.6)
            ax.fill_between(times,0,y,color=color,alpha=.11)
            ax.plot(times,y,color=color,lw=2)
            ax.set_title(title,loc="left",fontsize=10,weight="bold",pad=2)
            ax.set_ylabel(unit)
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.margins(x=0,y=.12)
        axes[-1].set_xlabel("Time (ps)")
        fig.savefig(path,dpi=155)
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
    """Draw the measured displacement and the largest signed partner amplitudes."""
    scene = StructureView(crystal, [crystal.displaced(observed)], observed[None, :, :], "auto")
    ranking = np.argsort(-np.abs(coefficients), kind="stable")
    limit = max(1e-10, np.abs(coefficients).max()*1e-6)
    shown = [i for i in ranking if abs(coefficients[i]) >= limit][:6]
    with plt.rc_context(STYLE):
        fig, (left,right) = plt.subplots(1,2,figsize=(9,4.1),gridspec_kw={"width_ratios":[1.15,1]})
        fig.subplots_adjust(left=.045,right=.96,bottom=.21,top=.72,wspace=.32)
        fig.text(.05,.94,crystal.name,fontsize=16,weight="bold")
        fig.text(.05,.865,"Parent to distorted structure",fontsize=11,color=MUTED)
        left.imshow(scene.render()[0])
        left.set_axis_off()
        left.set_title(f"{scene.title}   ·   arrows ×{ARROW_SCALE:g}",loc="left",fontsize=10)
        right.set_title("Largest signed coefficients",loc="left",fontsize=10)
        if shown:
            values = coefficients[shown]
            y = np.arange(len(shown))
            right.barh(y,values,height=.3,color=[GAIN if v>=0 else LOSS for v in values])
            right.set_yticks(y, [f"{pairs[i][0].index} · {pairs[i][1]}" for i in shown])
            right.set_ylim(len(shown)-.5,-.5)
            right.set_ylabel("Mode · partner")
            right.margins(x=.12)
        else:
            right.set_yticks([])
            right.text(.5,.55,"No resolved displacement",transform=right.transAxes,ha="center")
        right.axvline(0,lw=.8,color=MUTED)
        right.set_xlabel("Coefficient (Å)")
        fig.text(.05,.065,f"Reconstruction residual   {residual:.3g} Å RMS per atom",color=MUTED,fontsize=9)
        fig.savefig(path,dpi=155)
        plt.close(fig)
