"""List symmetry modes or simulate a single mode with X-ray diffraction."""
import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .extract import extract
from .io.structure import load_cif, write_cif
from .modes.octahedral import OctahedralModeProvider
from .modes.symmetry_adapted import SymmetryAdaptedModeProvider
from .observables.diffraction import DiffractionObservable, bragg_geometry, generate_reflections
from .symmetry.analysis import analyze
from .trajectory.generate import harmonic_trajectory

PLANES = {"hk0": 2, "h0l": 1, "0kl": 0}


def simulate(args, crystal, mode, symmetry, output):
    from .figures import save_movie, save_traces
    from .structure_view import plotly3d
    from .trajectory.generate import build_harmonic_trajectory

    observable = DiffractionObservable(args.wavelength)
    axis = PLANES[args.plane]
    sphere = generate_reflections(crystal.lattice, min(args.smax, 1 / args.wavelength))
    plane = sphere[sphere[:, axis] == 0]
    if not len(plane):
        raise ValueError("No accessible reflections in this plane and resolution range.")
    requested = list(dict.fromkeys(tuple(row) for row in (args.hkl or [])))
    if (0, 0, 0) in requested:
        raise ValueError("The direct beam (0 0 0) is excluded.")
    hkl = np.unique(np.vstack([plane, *requested]), axis=0)
    factors, g = observable.frame_frame(crystal, hkl)
    angles, accessible = bragg_geometry(np.linalg.norm(g, axis=1) / 2, args.wavelength)
    if not accessible.all():
        raise ValueError(f"Outside the Bragg limit at {args.wavelength:g} Å: {hkl[~accessible].tolist()}")
    parent = np.abs(factors)**2
    times = np.linspace(0, args.periods / args.frequency, args.periods * args.samples + 1)
    trajectory = harmonic_trajectory(crystal, mode, args.amplitude, args.frequency, times, args.partner)
    values = np.array([np.abs(observable.frame_frame(frame, hkl)[0])**2
                       for frame in trajectory.frames])
    lookup = {tuple(row): i for i, row in enumerate(hkl)}
    plane_rows = [lookup[tuple(row)] for row in plane]
    if requested:
        tracks = [lookup[row] for row in requested]
    else:
        # Show two changing reflections, omitting duplicate Friedel partners.
        unique = [i for i in plane_rows if next(x for x in hkl[i] if x) > 0]
        tracks = sorted(unique, key=lambda i: -np.ptp(values[:, i]))[:2]
    coordinate = trajectory.amplitudes
    with (output / "traces.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["time_ps", "Q_A", "h", "k", "l", "I_e2", "I_parent_e2", "delta_I_e2"])
        for t, q, row in zip(times, coordinate, values):
            for i in tracks:
                writer.writerow([t, q, *hkl[i], row[i], parent[i], row[i]-parent[i]])
    with (output / "mode.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["index", "label", "element", "x_frac", "y_frac", "z_frac", "occupancy",
                         "dx_per_A", "dy_per_A", "dz_per_A"])
        for i, vector in enumerate(trajectory.direction.reshape(-1, 3)):
            writer.writerow([i, crystal.site_labels[i], crystal.symbols[i], *crystal.frac_coords[i],
                             crystal.occupancies[i], *vector])
    np.savez_compressed(output / "diffraction.npz", time_ps=times, Q_A=coordinate, hkl=hkl,
                        g_inv_A=g, two_theta_deg=angles, I_parent_e2=parent, I_e2=values,
                        plane_rows=plane_rows)
    write_cif(trajectory.frames[0], output / "positive.cif")
    metadata = {
        "source_cif": args.cif.name, "source_sha256": hashlib.sha256(args.cif.read_bytes()).hexdigest(),
        "space_group": symmetry.international, "atoms": crystal.n_atoms, "symprec_A": args.symprec,
        "basis": args.basis, "mode_index": mode.index, "mode_label": mode.label,
        "multiplet_dimension": mode.dim, "partner": args.partner, "amplitude_A": args.amplitude,
        "frequency_THz": args.frequency, "frequency_source": args.frequency_source, "phase_rad": 0, "periods": args.periods,
        "samples_per_period": args.samples, "Xray_wavelength_A": args.wavelength, "B_iso_A2": 0.0,
        "plane": args.plane, "plane_smax_inv_A": args.smax, "trace_hkl": hkl[tracks].tolist(),
        "trajectory_builder": f"{build_harmonic_trajectory.__module__}.build_harmonic_trajectory",
        "structure_renderer": f"{plotly3d.__name__}.structure_figure",
        "versions": {p: version(p) for p in ["numpy", "scipy", "spglib", "pymatgen", "matplotlib", "Pillow", "plotly", "kaleido"]},
    }
    if args.frequency_source == "prescribed":
        metadata["frequency_THz_prescribed"] = args.frequency
    if args.basis == "phonopy":
        metadata["versions"]["phonopy"] = version("phonopy")
        metadata["mode_frequency_THz"] = mode.frequency
        metadata["source_phonopy_yaml"] = metadata.pop("source_cif")
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    save_traces(output / "oscillations.png", crystal.name, mode.label, times, coordinate, hkl[tracks],
                values[:, tracks]-parent[tracks])
    save_movie(output / "motion.gif", trajectory, times, args.samples, args.plane,
               g[plane_rows], values[:, plane_rows], parent[plane_rows], hkl[tracks],
               values[:, tracks]-parent[tracks], args.view)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="phonoscatter-xrd", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    modes = sub.add_parser("modes", help="list distortion modes in the CIF cell")
    run = sub.add_parser("run", help="oscillate one mode and calculate X-ray structure factors")
    export = sub.add_parser("extract", help="export all partner vectors and optionally decompose a distorted CIF")
    export.add_argument("--distorted", type=Path, help="distorted CIF in the same setting and origin")
    export.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    for command in (modes, run, export):
        command.add_argument("cif", type=Path, metavar="STRUCTURE", help="CIF or self-contained Phonopy YAML")
        command.add_argument("--basis", choices=("site", "tilt", "phonopy"),
                             help="Wyckoff-site displacements or octahedral rotations (default: site)")
        command.add_argument("--symprec", type=float, default=1e-4, help="spglib tolerance in Å")
    run.add_argument("--mode", type=int, required=True, help="index from modes with the same basis")
    run.add_argument("--partner", type=int, default=0, help="zero-based direction within the selected multiplet")
    run.add_argument("--view", choices=("auto","cell"), default="auto", help="local framework or full crystal cell")
    run.add_argument("--frequency", type=float, help="frequency in THz (required for CIF; defaults to the computed value for Phonopy)")
    run.add_argument("--amplitude", type=float, default=0.12, help="largest atomic displacement in Å")
    run.add_argument("--periods", type=int, default=2)
    run.add_argument("--samples", type=int, default=32, help="samples per cycle, at least 8")
    run.add_argument("--hkl", type=int, nargs=3, action="append", metavar=("H","K","L"),
                     help="reflection to plot; repeat to compare (default: two most variable in plane)")
    run.add_argument("--plane", choices=tuple(PLANES), default="hk0")
    run.add_argument("--smax", type=float, default=0.30, help="plane cutoff in sin(theta)/lambda, Å⁻¹")
    run.add_argument("--wavelength", type=float, default=1.5406, help="X-ray wavelength in Å")
    run.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    args = parser.parse_args(argv)
    try:
        if not np.isfinite(args.symprec) or args.symprec <= 0:
            raise ValueError("--symprec must be finite and positive")
        yaml_input = args.cif.suffix.lower() in (".yaml", ".yml")
        args.basis = args.basis or ("phonopy" if yaml_input else "site")
        if args.basis == "phonopy":
            from .modes.phonopy_import import load_phonons
            crystal, catalog = load_phonons(args.cif, args.symprec)
        else:
            if yaml_input:
                raise ValueError("Use a CIF for site or tilt modes, or the phonopy basis for YAML.")
            crystal = load_cif(args.cif)
            provider = OctahedralModeProvider if args.basis == "tilt" else SymmetryAdaptedModeProvider
            catalog = provider(symprec=args.symprec).get_modes(crystal)
        symmetry = analyze(crystal, symprec=args.symprec)
        if args.command == "modes":
            print(f"{symmetry.international} (#{symmetry.number})   {crystal.n_atoms} atoms")
            print(f"{'ID':>4}  {'dim':>3}  mode")
            for mode in catalog:
                print(f"{mode.index:4d}  {mode.dim:3d}  {mode.label}")
            return 0
        if args.command == "run":
            if not 0 <= args.mode < len(catalog):
                raise ValueError(f"Choose a mode ID from 0 to {len(catalog)-1}.")
            mode = catalog[args.mode]
            args.frequency_source = "prescribed"
            if args.frequency is None:
                if mode.frequency is None:
                    raise ValueError("Supply --frequency in THz for a symmetry-only CIF mode.")
                args.frequency = mode.frequency
                args.frequency_source = "phonopy_force_constants"
            if mode.frequency is not None and mode.frequency <= 0:
                raise ValueError("The selected phonon has zero or imaginary frequency; choose a stable branch to oscillate.")
            for key in ("amplitude", "frequency", "wavelength", "smax"):
                value = getattr(args, key)
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"--{key} must be finite and positive")
            if args.periods < 1 or args.samples < 8:
                raise ValueError("Use at least one period and eight samples per period.")
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            raise ValueError(f"{args.out} contains existing results. Choose a new output directory.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as stage:
            output = Path(stage) / "result"
            output.mkdir()
            if args.command == "extract":
                extract(args, crystal, catalog, symmetry, output)
            else:
                simulate(args, crystal, mode, symmetry, output)
            output.replace(args.out)
        print(args.out)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"phonoscatter-xrd: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
