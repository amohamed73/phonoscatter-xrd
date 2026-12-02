"""Assign Mulliken symbols (A1g, B2u, E1g, T2u, ...) to irrep multiplets.

Works from the multiplet's character vector chi(g) over the Cartesian point-group
operations, using the standard spectroscopic rules rather than hard-coded
character tables:

  * dimension        -> letter family: 1 -> A/B, 2 -> E, 3 -> T
  * chi(C_n princ.)  -> A (+1) vs B (-1) for 1-d irreps
  * chi(C2' / sigma_v) -> subscript 1 (+) vs 2 (-)
  * chi(C6)          -> E1 (+1) vs E2 (-1) in hexagonal groups
  * chi(order-4 op)  -> T1 (+1) vs T2 (-1) / A1 vs A2 in cubic groups
  * chi(i)           -> parity g (+) / u (-) when inversion is present
  * chi(sigma_h)     -> prime ' / '' when sigma_h present without inversion

Caveat: for B irreps in dihedral groups the 1/2 subscript depends on which C2'
class is called "primed" -- a pure axis convention.  We pick the C2' axis closest
to Cartesian x, which is deterministic but may differ from a specific textbook
setting.  Everything else is convention-free.  Returns ``None`` when the rules
don't apply cleanly (the caller falls back to a dimension-based label).
"""
from __future__ import annotations

import numpy as np

_EYE = np.eye(3)


def _order(R: np.ndarray, max_order: int = 12) -> int:
    M = _EYE
    for k in range(1, max_order + 1):
        M = M @ R
        if np.allclose(M, _EYE, atol=1e-6):
            return k
    return 0


def _axis_of(R: np.ndarray) -> np.ndarray | None:
    """Rotation axis of a proper rotation (unit eigenvector of eigenvalue +1)."""
    w, v = np.linalg.eig(R)
    i = int(np.argmin(np.abs(w - 1.0)))
    ax = np.real(v[:, i])
    n = np.linalg.norm(ax)
    return ax / n if n > 1e-8 else None


def mulliken_label(chi, r_cart, dim: int, *, axes=None) -> str | None:
    """Best-effort Mulliken label, with D2/D2h labels in supplied a,b,c axes.

    ``axes`` has row Cartesian directions (usually the crystal lattice). It is
    needed to preserve orthorhombic B1/B2/B3 labels when a crystal is rotated.
    """
    chi = np.asarray(chi, float)
    ops = np.asarray(r_cart, float)
    dets = np.array([np.linalg.det(R) for R in ops])
    orders = np.array([_order(R) for R in ops])
    proper = dets > 0

    def chi_mean(idx: np.ndarray) -> float | None:
        idx = np.where(idx)[0]
        return float(chi[idx].mean()) if len(idx) else None

    def sgn(x: float | None) -> int:
        if x is None or abs(x) < 0.5:
            return 0
        return 1 if x > 0 else -1

    # --- inversion / mirrors ------------------------------------------------
    is_inv = np.array([np.allclose(R, -_EYE, atol=1e-6) for R in ops])
    is_mirror = (~proper) & np.array(
        [abs(np.trace(R) - 1.0) < 1e-6 for R in ops])

    # --- proper rotation axes ----------------------------------------------
    rot_axes = [(_axis_of(R) if (proper[i] and orders[i] > 1) else None)
                for i, R in enumerate(ops)]

    # cubic test: >= 2 distinct C3 axes
    c3_axes = [rot_axes[i] for i in range(len(ops))
               if proper[i] and orders[i] == 3 and rot_axes[i] is not None]
    distinct_c3 = []
    for a in c3_axes:
        if all(abs(a @ b) < 0.99 for b in distinct_c3):
            distinct_c3.append(a)
    cubic = len(distinct_c3) >= 2

    # D2 and D2h have three equivalent twofold axes, not a principal axis.
    # Applying the uniaxial A1/A2 rule here mislabels Ag as A1g and can turn
    # B3g into A2g. Standard D2h convention: B1 preserves c, B2 b, B3 a.
    unique_ops = np.unique(np.round(ops, 6), axis=0)
    c2_axes = []
    for i in range(len(ops)):
        axis = rot_axes[i]
        if proper[i] and orders[i] == 2 and axis is not None:
            if all(abs(axis@other) < .99 for other in c2_axes):
                c2_axes.append(axis)
    orthorhombic = (len(c2_axes) == 3 and np.all(orders[proper] <= 2)
                   and len(unique_ops) == (8 if is_inv.any() else 4))
    if orthorhombic:
        if dim != 1:
            return None
        frame = np.asarray(np.eye(3) if axes is None else axes, float)
        if frame.shape != (3, 3) or not np.isfinite(frame).all() or np.any(np.linalg.norm(frame, axis=1) < 1.e-10):
            return None
        frame = frame/np.linalg.norm(frame, axis=1)[:, None]
        if not np.allclose(frame@frame.T, np.eye(3), atol=1.e-5):
            return None
        signs = []
        for direction in frame:
            indices = [i for i in range(len(ops)) if proper[i] and orders[i] == 2
                       and rot_axes[i] is not None and abs(rot_axes[i]@direction) > .9999]
            if not indices or not np.allclose(np.abs(chi[indices]), 1., atol=1.e-3):
                return None
            signs.append(sgn(float(chi[indices].mean())))
        name = {(1,1,1): 'A', (-1,-1,1): 'B1', (-1,1,-1): 'B2', (1,-1,-1): 'B3'}.get(tuple(signs))
        if name is None:
            return None
        if is_inv.any():
            if not np.allclose(np.abs(chi[is_inv]), 1., atol=1.e-3):
                return None
            name += 'g' if sgn(chi_mean(is_inv)) > 0 else 'u'
        return name

    letter, sub = None, ""
    z = None                      # principal axis (uniaxial groups only)

    if cubic:
        letter = {1: "A", 2: "E", 3: "T"}.get(dim)
        if letter is None:
            return None
        if letter in ("A", "T"):
            # proper C4 splits the 1/2 subscript; S4 only when no C4 exists
            # (in Oh, chi(C4) and chi(S4) have opposite signs for T1/T2 --
            # averaging them would cancel)
            s4 = sgn(chi_mean(proper & (orders == 4)))
            if not s4:
                s4 = sgn(chi_mean((~proper) & (orders == 4)))
            if s4:
                sub = "1" if s4 > 0 else "2"
    else:
        # --- uniaxial: principal axis = highest-order proper rotation ------
        prop_orders = orders[proper & (orders > 1)]
        if len(prop_orders) == 0:
            letter = "A" if dim == 1 else None       # C1 / Ci / Cs
            if letter is None:
                return None
            z = None
        else:
            N = int(prop_orders.max())
            zi = next(i for i in range(len(ops))
                      if proper[i] and orders[i] == N and rot_axes[i] is not None)
            z = rot_axes[zi]
            on_axis = np.array([
                proper[i] and orders[i] == N and rot_axes[i] is not None
                and abs(rot_axes[i] @ z) > 0.99 for i in range(len(ops))])
            c_princ = sgn(chi_mean(on_axis))

            if dim == 1:
                if c_princ == 0:
                    return None
                letter = "A" if c_princ > 0 else "B"
            elif dim == 2:
                letter = "E"
                if N == 6:                             # E1 vs E2
                    sub = "1" if c_princ > 0 else ("2" if c_princ < 0 else "")
            elif dim == 3:
                letter = "T"
            else:
                return None

            if dim == 1:
                # subscript from C2' (perpendicular proper C2), else sigma_v
                c2p = np.array([
                    proper[i] and orders[i] == 2 and rot_axes[i] is not None
                    and abs(rot_axes[i] @ z) < 0.05 for i in range(len(ops))])
                sv = np.array([
                    is_mirror[i] and _axis_of(-ops[i]) is not None
                    and abs(_axis_of(-ops[i]) @ z) < 0.05
                    for i in range(len(ops))])
                cand = c2p if c2p.any() else sv
                if cand.any():
                    vals = chi[np.where(cand)[0]]
                    if np.all(vals > 0.5):
                        sub = "1"
                    elif np.all(vals < -0.5):
                        sub = "2"
                    else:                              # B1/B2: convention pick
                        axes = [(_axis_of(ops[i]) if proper[i]
                                 else _axis_of(-ops[i]))
                                for i in np.where(cand)[0]]
                        xs = [abs(a[0]) for a in axes]
                        pick = np.where(cand)[0][int(np.argmax(xs))]
                        sub = "1" if chi[pick] > 0 else "2"

    if letter is None:
        return None

    # --- parity -------------------------------------------------------------
    parity = ""
    if is_inv.any():
        p = sgn(chi_mean(is_inv) / dim if dim > 1 else chi_mean(is_inv))
        parity = "g" if p > 0 else ("u" if p < 0 else "")
    else:
        # sigma_h (mirror normal along principal axis) -> prime notation
        if not cubic and z is not None:
            sh = np.array([
                is_mirror[i] and _axis_of(-ops[i]) is not None
                and abs(_axis_of(-ops[i]) @ z) > 0.99 for i in range(len(ops))])
            if sh.any():
                p = sgn((chi_mean(sh) or 0) / dim if dim > 1 else chi_mean(sh))
                parity = "'" if p > 0 else ("''" if p < 0 else "")

    return f"{letter}{sub}{parity}"
