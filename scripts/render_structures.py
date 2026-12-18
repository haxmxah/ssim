#!/usr/bin/env python
"""Publication-style crystal-structure pictures with POV-Ray (any format ASE reads).

Positions are never changed: the structure is only re-described in another cell (integer
transformation of the same lattice) and rigidly rotated for the view.

Examples
  # ball-and-stick, conventional cell along a, dashed cell, axis indicator
  python render_estructuras.py CONTCAR --setting conventional --view a --complete-bonds
  # polyhedra around Sn and Sb instead of sticks (or --style both)
  python render_estructuras.py CONTCAR --setting conventional --view a --style polyhedra --polyhedra Sn,Sb
  # slightly rotated to give depth, perspective camera
  python render_estructuras.py CONTCAR --setting conventional --view a --tilt 25 12 --perspective
  # several structures drawn in the same cell as a reference (e.g. the Cmcm parent), same scale
  python render_estructuras.py fase*/CONTCAR --parent Cmcm/CONTCAR --view a --scale 40

Cell (--setting)
  file           the cell in the file (default)
  conventional   spglib's standard conventional cell of this structure (positions not symmetrised)
  primitive      spglib's primitive cell
  --transform "n11 n12 n13 n21 n22 n23 n31 n32 n33"   new cell = P @ old cell (integers)
  --parent REF   draw a distorted / ordered phase in the frame of its parent structure REF
                 (REF's conventional cell, with --permute applied to it): the axes, their signs
                 and the origin are chosen so that the atoms sit on (near) the parent sites.
                 Prints the supercell (e.g. 2a x 2b x c), the translation used, and how far the
                 atoms are from the parent sites (rms / max, in Angstrom).

Views:  a b c | a* b* c* | "[u v w]" | "(h k l)"  of the cell being drawn; the vector points
        towards you.  --up sets what points up (default c, or b when looking along c).
Scale:  --scale = pixels per Angstrom; keep it the same for every structure of one figure.

Needs: ase, numpy, scipy, spglib, pillow, and POV-Ray on PATH
       (conda install -c conda-forge ase scipy spglib pillow povray)
"""
import argparse, itertools, pathlib, re, shutil, subprocess, sys
import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
from ase.io import read

DEFAULT_COLORS = {"Sn": "#7887a8", "Sb": "#cc7333", "S": "#f2cc26", "I": "#7a4094"}
DEFAULT_RADII = {"Sn": 0.62, "Sb": 0.62, "S": 0.42, "I": 0.66}     # Angstrom; others: 0.45*r_cov
# POV-Ray finishes (the first three are ASE's)
TEXTURES = {
    "ase3": "ambient 0.4 brilliance 2 diffuse 0.6 metallic specular 1.0 roughness 0.001 reflection 0.0",
    "ase2": "ambient 0.2 brilliance 3 diffuse 0.6 metallic specular 0.7 roughness 0.04 reflection 0.15",
    "jmol": "ambient 0.2 diffuse 0.6 specular 1 roughness 0.001 metallic",
    "pale": "ambient 0.5 diffuse 0.85 roughness 0.001 specular 0.200",
    "matte": "ambient 0.3 diffuse 0.75 specular 0.15 roughness 0.05",
}


# ============================================================================ input / cell
def load(path):
    name = pathlib.Path(path).name.upper()
    if "POSCAR" in name or "CONTCAR" in name or name.endswith(".VASP"):
        return read(path, format="vasp")
    return read(path)


def recell(atoms, new_cell, tol=1e-4):
    """Same crystal (same Cartesian positions), described in another cell of the same lattice:
    a larger cell is filled with the lattice images, a smaller one keeps one copy of each atom."""
    new_cell = np.asarray(new_cell, float)
    atoms = atoms.copy()
    atoms.pbc = True
    atoms.wrap()                                       # positions may have been translated
    old = atoms.cell[:]
    corners = np.array(list(itertools.product((0, 1), repeat=3))) @ new_cell
    fc = corners @ np.linalg.inv(old)                  # new-cell corners in old fractional coords
    rng = [range(int(np.floor(fc[:, i].min())) - 1, int(np.ceil(fc[:, i].max())) + 1) for i in range(3)]
    shifts = np.array(list(itertools.product(*rng))) @ old
    pos = (atoms.positions[None] + shifts[:, None]).reshape(-1, 3)
    sym = np.tile(atoms.get_chemical_symbols(), len(shifts))
    f = pos @ np.linalg.inv(new_cell)
    m = np.all((f >= -tol) & (f < 1 - tol), axis=1)
    f, sym = np.mod(f[m], 1.0), sym[m]
    keep, seen = [], []
    for i, x in enumerate(f):                          # drop duplicates on faces
        if not any(np.all(np.abs(((x - y + 0.5) % 1) - 0.5) < 1e-3) for y in seen):
            keep.append(i); seen.append(x)
    n_expect = len(atoms) * abs(np.linalg.det(new_cell) / np.linalg.det(old))
    if abs(len(keep) - n_expect) > 0.5:
        sys.exit(f"cell change gave {len(keep)} atoms, expected {n_expect:.2f}: the new cell "
                 "is not a cell of this lattice")
    return Atoms(sym[keep], scaled_positions=f[keep], cell=new_cell, pbc=True)


def spglib_cell(atoms, kind, symprec):
    import spglib
    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    ds = spglib.get_symmetry_dataset(cell, symprec=symprec)
    # spglib: (a_std b_std c_std) = (a b c) @ inv(P)  (columns); rows here -> inv(P).T @ cell
    P = np.array(ds.transformation_matrix if hasattr(ds, "transformation_matrix") else ds["transformation_matrix"])
    conv = np.linalg.inv(P).T @ atoms.cell[:]
    sg = ds.international if hasattr(ds, "international") else ds["international"]
    if kind == "conventional":
        return conv, sg
    if sg.startswith("P"):                              # primitive lattice: same cell
        return conv, sg
    # find_primitive returns the cell in spglib's rotated standard orientation: rotate it back,
    # then write it as exact (fractional, centring) combinations of the conventional vectors
    lat = np.array(spglib.find_primitive(cell, symprec=symprec)[0])
    Rstd = np.array(ds.std_rotation_matrix if hasattr(ds, "std_rotation_matrix") else ds["std_rotation_matrix"])
    M = np.rint(lat @ Rstd @ np.linalg.inv(conv) * 6) / 6
    return M @ conv, sg


def conventional_atoms(atoms, symprec):
    """The crystal in spglib's standard conventional cell, with spglib's origin."""
    import spglib
    new, sg = spglib_cell(atoms, "conventional", symprec)
    ds = spglib.get_symmetry_dataset((atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers),
                                     symprec=symprec)
    shift = np.array(ds.origin_shift if hasattr(ds, "origin_shift") else ds["origin_shift"])
    a = atoms.copy()
    a.positions += shift @ new
    return recell(a, new), sg


def permute_atoms(atoms, perm):
    """Relabel the axes ('cab': new a = old c, ...), keeping a right-handed cell."""
    new = atoms.cell[:][["abc".index(ch) for ch in perm]]
    if np.linalg.det(new) < 0:
        new[2] *= -1
    return recell(atoms, new)


def align_to_parent(child, parent, symprec, rng=4, strain_tol=0.06, kmax=3, supercell=None):
    """Describe `child` (a distorted/ordered derivative) in the frame of `parent` (conventional
    cell, already in the wanted setting): same axes, same axis signs, same origin.

    Candidate axes are child lattice vectors whose length is k x a parent axis (k = 1..kmax,
    strain < strain_tol); among the candidate frames, the one is kept in which the child atoms
    sit closest to the parent sites of the same element, after the best rigid translation.
    So the choice is decided by the atoms, not by the cell shape alone.

    Returns (atoms in the new cell, info dict)."""
    Lp = parent.cell[:]
    fp = parent.get_scaled_positions()
    sp = np.array(parent.get_chemical_symbols())
    sc = np.array(child.get_chemical_symbols())
    if set(sc) != set(sp):
        sys.exit(f"--parent: elements differ ({sorted(set(sc))} vs {sorted(set(sp))})")
    prim, _ = spglib_cell(child, "primitive", symprec)          # true translations of the child
    cand = [np.array(n) @ prim for n in itertools.product(range(-rng, rng + 1), repeat=3) if any(n)]
    Lens = np.linalg.norm(Lp, axis=1)
    cosp = lambda M, i, j: M[i] @ M[j] / np.linalg.norm(M[i]) / np.linalg.norm(M[j])

    pools = []
    for L in Lens:
        pool = []
        for v in cand:
            n = np.linalg.norm(v)
            k = int(round(n / L))
            if supercell is not None and k != supercell[len(pools)]:
                continue
            if 1 <= k <= kmax and abs(n - k * L) / (k * L) < strain_tol:
                pool.append((v, k))
        pools.append(pool)
    combos = []
    for (v1, k1), (v2, k2), (v3, k3) in itertools.product(*pools):
        V = np.array([v1, v2, v3])
        if np.linalg.det(V) < 1e-3:                   # right-handed, like the parent cell
            continue
        W = V / np.array([k1, k2, k3])[:, None]       # parent-sized axes in the child frame
        m = (sum(abs(np.linalg.norm(W[i]) - Lens[i]) / Lens[i] for i in range(3)) +
             sum(abs(cosp(W, i, j) - cosp(Lp, i, j)) for i, j in ((0, 1), (0, 2), (1, 2))))
        combos.append((m + 0.01 * (k1 + k2 + k3), V, W, (k1, k2, k3)))
    if not combos:
        sys.exit("--parent: no child lattice vectors match the parent axes (or multiples up to "
                 f"x{kmax} within {strain_tol:.0%}); is the child a derivative of this parent?")
    combos.sort(key=lambda c: c[0])

    def site_rms(W):
        """Best translation and rms distance child sites -> nearest parent site (same element)."""
        X = child.positions @ np.linalg.inv(W)        # child atoms in parent fractional coords
        e0 = sp[0]
        best = (np.inf, None, None)
        for t in fp[0] - X[sc == e0]:                 # put some child atom on parent site 0
            dmin = np.empty(len(X))
            for e in set(sc):
                D = (X[sc == e] + t)[:, None, :] - fp[sp == e][None, :, :]
                D -= np.round(D)
                dmin[sc == e] = np.linalg.norm(D @ W, axis=2).min(axis=1)
            r = np.sqrt((dmin ** 2).mean())
            if r < best[0]:
                best = (r, t, dmin.max())
        return best

    results = []
    for m, V, W, ks in combos[:60]:
        r, t, dmax = site_rms(W)
        results.append((r, m, V, W, ks, t, dmax))
    r, m, V, W, ks, t, dmax = min(results, key=lambda x: (round(x[0], 3), x[1]))
    moved = child.copy()
    moved.positions += t @ W                          # rigid translation onto the parent origin
    info = dict(P=np.diag(ks), V=V, t=np.mod(t + 1e-9, 1.0), rms=r, dmax=dmax,
                strain=np.linalg.norm(W, axis=1) / Lens - 1)
    return recell(moved, V), info


# ============================================================================ geometry
def parse_direction(spec, cell):
    spec = spec.strip()
    real, recip = cell, np.linalg.inv(cell).T
    if spec in ("a", "b", "c"):
        return real["abc".index(spec)]
    if spec in ("a*", "b*", "c*"):
        return recip["abc".index(spec[0])]
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", spec)]
    if len(nums) == 3 and spec.startswith("["):
        return np.array(nums) @ real
    if len(nums) == 3 and spec.startswith("("):
        return np.array(nums) @ recip
    raise ValueError(f"cannot read direction {spec!r}")


def view_rotation(view, up, tilt):
    z = view / np.linalg.norm(view)
    y = up - (up @ z) * z
    if np.linalg.norm(y) < 1e-6:
        raise ValueError("--up is parallel to the view direction")
    y /= np.linalg.norm(y)
    R = np.array([np.cross(y, z), y, z])               # rows: screen right, up, towards viewer
    th, tv = np.radians(tilt)
    Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(tv), -np.sin(tv)], [0, np.sin(tv), np.cos(tv)]])
    return Rx @ Ry @ R


def cutoff_table(symbols, factor, extra, removed):
    els = sorted(set(symbols))
    cut = {}
    for i, e1 in enumerate(els):
        for e2 in els[i:]:
            k = frozenset((e1, e2))
            if k not in removed:
                cut[k] = extra.get(k, factor * (covalent_radii[atomic_numbers[e1]] +
                                                 covalent_radii[atomic_numbers[e2]]))
    return cut


def build_cluster(atoms, repeat, pad, cut, complete_for, tol=1e-3, slice_axis=None, slice_range=None):
    """Atoms in the repeat box (faces/edges duplicated, as in VESTA) + bonded neighbours of the
    elements in `complete_for` (all elements if it is True). With a slice, only atoms whose
    fractional coordinate along `slice_axis` lies in `slice_range` are kept (bonded neighbours
    included only if they are in the slice too). Returns atoms and an 'inside' mask."""
    frac = atoms.get_scaled_positions(wrap=True)
    sym = np.array(atoms.get_chemical_symbols())
    rng = [range(-2 - int(np.ceil(pad)), n + 2 + int(np.ceil(pad))) for n in repeat]
    shifts = np.array(list(itertools.product(*rng)))
    allf = (frac[None] + shifts[:, None]).reshape(-1, 3)
    alls = np.tile(sym, len(shifts))
    inside = np.all((allf >= -pad - tol) & (allf <= np.array(repeat) + pad + tol), axis=1)
    in_slice = np.ones(len(allf), bool)
    if slice_axis is not None:
        lo, hi = slice_range
        in_slice = (allf[:, slice_axis] >= lo - tol) & (allf[:, slice_axis] < hi - tol)
        inside &= in_slice
    keep = inside.copy()
    if complete_for and cut:
        pos = allf @ atoms.cell[:]
        dmax = max(cut.values())
        centres = [i for i in np.where(inside)[0] if complete_for is True or alls[i] in complete_for]
        for j in centres:
            d = np.linalg.norm(pos - pos[j], axis=1)
            for i in np.where((d < dmax) & ~keep & in_slice)[0]:
                c = cut.get(frozenset((alls[i], alls[j])))
                if c and d[i] < c:
                    keep[i] = True
    c = Atoms(alls[keep], scaled_positions=allf[keep], cell=atoms.cell, pbc=False)
    return c, inside[keep]


def neighbours(c, cut):
    s = np.array(c.get_chemical_symbols())
    D = np.linalg.norm(c.positions[:, None] - c.positions[None], axis=2)
    nb = {i: [] for i in range(len(c))}
    for i, j in zip(*np.triu_indices(len(c), 1)):
        dc = cut.get(frozenset((s[i], s[j])))
        if dc and D[i, j] < dc:
            nb[i].append(j); nb[j].append(i)
    return nb


# ============================================================================ POV-Ray scene
def v(p):                                   # our frame (z towards viewer) -> POV (left-handed)
    return v_(p)


def v_(p):
    return f"<{p[0]:.4f},{p[1]:.4f},{-p[2]:.4f}>"


def rgb(c):
    return f"rgb<{c[0]:.3f},{c[1]:.3f},{c[2]:.3f}>"


def to_rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


def scene(c, inside, R, cell_rows, args, col, rad, cut, arrows=None):
    pos = c.positions @ R.T
    sym = c.get_chemical_symbols()
    nb = neighbours(c, cut)
    finish = "finish{" + TEXTURES[args.texture] + "}"
    draw_bonds = args.style in ("sticks", "both")
    draw_poly = args.style in ("polyhedra", "both")
    out = []
    corners = np.array(list(itertools.product((0, 1), repeat=3))) @ cell_rows @ R.T
    # atoms
    hide = set()
    for i, (p, e) in enumerate(zip(pos, sym)):
        if args.hide_unbound and not nb[i] and not inside[i]:
            hide.add(i); continue
        out.append(f"sphere{{{v(p)},{rad(e):.3f} pigment{{{rgb(col(e))}}} {finish}}}")
    # bonds (two halves, each in its atom's colour)
    if draw_bonds:
        for i in range(len(c)):
            for j in nb[i]:
                if j > i and i not in hide and j not in hide:
                    m = (pos[i] + pos[j]) / 2
                    for k, q in ((i, pos[i]), (j, pos[j])):
                        out.append(f"cylinder{{{v(q)},{v(m)},{args.bond_width:.3f} "
                                   f"pigment{{{rgb(col(sym[k]))}}} {finish}}}")
    # polyhedra: convex hull of the bonded neighbours of each centre inside the box
    if draw_poly:
        from scipy.spatial import ConvexHull, QhullError
        for i in range(len(c)):
            if sym[i] not in args.polyhedra or not inside[i] or len(nb[i]) < 3:
                continue
            P = pos[nb[i]]
            try:
                faces = ConvexHull(P).simplices if len(P) >= 4 else [np.arange(3)]
            except QhullError:
                faces = [np.arange(3)]                # flat set: draw one triangle
            colr = col(sym[i])
            tri = "".join(f"triangle{{{v(P[f[0]])},{v(P[f[1]])},{v(P[f[2]])}}}" for f in faces)
            out.append(f"mesh{{{tri} texture{{pigment{{{rgb(colr)} transmit {args.poly_transmit:.2f}}} "
                       f"finish{{ambient 0.4 diffuse 0.6 specular 0.3 roughness 0.02}}}} no_shadow}}")
            edges = {tuple(sorted((f[a], f[b]))) for f in faces for a, b in ((0, 1), (1, 2), (0, 2))}
            dark = tuple(0.6 * x for x in colr)
            for a, b in edges:
                out.append(f"cylinder{{{v(P[a])},{v(P[b])},0.025 pigment{{{rgb(dark)}}} no_shadow}}")
    # displacement arrows (start, vector) in the structure's Cartesian frame
    if arrows is not None:
        rw = args.arrow_width
        for p0, vec in arrows:
            p, w = p0 @ R.T, vec @ R.T
            L = np.linalg.norm(w)
            if L < 1e-3:
                continue
            hl = min(0.45 * L, 4 * rw)
            tip, base = p + w, p + w * (1 - hl / L)
            out.append(f"cylinder{{{v_(p)},{v_(base)},{rw:.3f} pigment{{{rgb(args.arrow_rgb)}}} finish{{{TEXTURES[args.texture]}}}}}")
            out.append(f"cone{{{v_(base)},{2.2 * rw:.3f},{v_(tip)},0 pigment{{{rgb(args.arrow_rgb)}}} finish{{{TEXTURES[args.texture]}}}}}")
    # cell edges, dashed or solid
    if args.cell != "none":
        rw = args.cell_width
        for a, b in itertools.combinations(range(8), 2):
            if bin(a ^ b).count("1") != 1:
                continue
            p, q = corners[a], corners[b]
            L = np.linalg.norm(q - p); d = (q - p) / L
            if args.cell == "solid":
                out.append(f"cylinder{{{v(p)},{v(q)},{rw} pigment{{rgb 0.15}} no_shadow}}")
                continue
            dash, gap, t = args.dash, args.dash * 0.7, 0.0
            while t < L:
                t2 = min(t + dash, L)
                out.append(f"cylinder{{{v(p + t * d)},{v(p + t2 * d)},{rw} pigment{{rgb 0.15}} no_shadow}}")
                t = t2 + gap
    return pos, corners, out, hide


def write_and_render(path_png, pos, corners, objs, hide, rads, args, margin=None):
    keep = [i for i in range(len(pos)) if i not in hide]
    pts = np.vstack([pos[keep] - rads[keep, None], pos[keep] + rads[keep, None], corners])
    m = args.margin if margin is None else margin
    x0, y0 = pts[:, :2].min(0) - m
    x1, y1 = pts[:, :2].max(0) + m
    W, H = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    zfront = pts[:, 2].max()
    px_w, px_h = int(round(args.scale * W)), int(round(args.scale * H))
    if args.perspective:
        D = args.perspective * max(W, H)            # camera distance in front of the structure
        ang = np.degrees(2 * np.arctan(W / 2 / (D + 0.5 * (zfront - pts[:, 2].min()))))
        cam = (f"camera{{perspective location <{cx:.3f},{cy:.3f},{-(zfront + D):.3f}> "
               f"look_at <{cx:.3f},{cy:.3f},0> right <{W / H:.5f},0,0> up <0,1,0> angle {ang:.3f}}}")
    else:
        # POV-Ray builds differ in how they size an orthographic view (from right/up, or from an
        # angle and a distance) and some reject the scene ("Viewing angle has to be smaller than
        # 180 degrees") without an explicit angle. Camera distance, |direction| and the distance
        # to look_at are all D, and the angle matches right/up for that D, so every build draws
        # the same width W.
        D = 50.0
        ang = np.degrees(2 * np.arctan(W / (2 * D)))
        cam = (f"camera{{orthographic location <{cx:.3f},{cy:.3f},{-(zfront + D):.3f}> "
               f"direction <0,0,{D:.4f}> right <{W:.4f},0,0> up <0,{H:.4f},0> angle {ang:.4f} "
               f"look_at <{cx:.3f},{cy:.3f},{-zfront:.3f}>}}")
    bg = "rgbt<1,1,1,1>" if args.transparent else "rgb<1,1,1>"
    # same lighting as ASE's POV-Ray writer: one soft area light just above-right of the
    # centre, 40 Å in front, with shadows; gamma 2.2 (gives the bright, saturated colours)
    shadow = "" if args.shadows else " shadowless"
    head = (f"#version 3.6;\nglobal_settings{{assumed_gamma 2.2 max_trace_level 6}}\n"
            f"background{{color {bg}}}\n{cam}\n"
            f"light_source{{<{cx + 2:.2f},{cy + 3:.2f},{-(zfront + 40):.2f}> color rgb<1,1,1>{shadow}\n"
            f"  area_light <0.70,0,0>,<0,0.70,0>,3,3 adaptive 1 jitter}}\n")
    pov = path_png.with_suffix(".pov")
    pov.write_text(head + "\n".join(objs) + "\n")
    cmd = [shutil.which("povray") or "povray", f"+I{pov.name}", f"+O{path_png.name}",
           f"+W{px_w}", f"+H{px_h}", "+A0.1", "+R3", "-D", "+Q9"] + (["+UA"] if args.transparent else [])
    res = subprocess.run(cmd, cwd=pov.parent, capture_output=True, text=True)
    if res.returncode:
        head5 = "\n".join(pov.read_text().splitlines()[:6])
        ver = subprocess.run([shutil.which("povray") or "povray", "--version"], capture_output=True, text=True)
        sys.exit(f"POV-Ray failed on {pov} (kept for inspection).\nFirst lines of the scene:\n{head5}\n"
                 f"POV-Ray: {(ver.stdout + ver.stderr).strip().splitlines()[:2]}\n"
                 f"Error:\n{res.stderr[-600:]}")
    if not args.keep_pov:
        pov.unlink()
    return (x0, y1), args.scale


def axis_tile(R, cell_rows, labels, args):
    """a/b/c triad (an RGBA image, to go in the strip below the picture). In-plane axes are arrows with filled heads;
    an axis along the view is a dot (towards you) or a circled cross (away from you).
    Drawn at 4x and scaled down, so lines and letters are antialiased."""
    from PIL import Image, ImageDraw, ImageFont
    S = 4                                                  # supersampling factor
    s = args.axis_size                                     # strip height, px
    L = 0.55 * s                                           # arrow length (full in-plane axis)
    lw = max(1.5, 0.028 * s)                               # line width
    head_l, head_w = 0.17 * s, 0.075 * s                   # arrowhead length, half-width
    fsize = int(0.30 * s)
    colors = {"black": ["#000000"] * 3, "vesta": ["#d62728", "#2ca02c", "#1f4fd6"]}[args.axis_colors]

    try:
        import matplotlib
        fdir = pathlib.Path(matplotlib.get_data_path()) / "fonts/ttf"
        fname = "DejaVuSans-Oblique.ttf" if args.axis_italic else "DejaVuSans.ttf"
        font = ImageFont.truetype(str(fdir / fname), fsize * S)
    except Exception:
        font = ImageFont.load_default()

    vecs = cell_rows @ R.T
    U = vecs / np.linalg.norm(vecs, axis=1)[:, None]
    inplane = np.hypot(U[:, 0], U[:, 1])
    # screen directions (y down) and lengths: arrows shrink with their projection
    dirs = [np.array([u[0], -u[1]]) / max(h, 1e-9) for u, h in zip(U, inplane)]
    lens = [L * min(1.0, h) for h in inplane]
    away = -sum(dirs[k] * lens[k] for k in range(3) if inplane[k] >= 0.25)   # free side
    away = away / np.linalg.norm(away) if np.linalg.norm(away) > 1e-6 else np.array([-0.7, 0.7])
    # every element relative to the origin, so the tile can be sized to fit all of it
    half = 0.5 * fsize
    pts = [np.zeros(2)]
    for k in range(3):
        if inplane[k] < 0.25:
            c = away * 0.30 * s
        else:
            pts.append(dirs[k] * lens[k])
            c = dirs[k] * (lens[k] + 0.22 * s)
        pts += [c + (-half, -half), c + (half, half)]
    pts = np.array(pts)
    pad = 0.12 * s
    ox, oy = pad - pts[:, 0].min(), pad - pts[:, 1].min()
    W, Ht = int(np.ceil(np.ptp(pts[:, 0]) + 2 * pad)), int(np.ceil(np.ptp(pts[:, 1]) + 2 * pad))
    tile = Image.new("RGBA", (W * S, Ht * S), (255, 255, 255, 0))
    d = ImageDraw.Draw(tile)
    sc = lambda p: (p[0] * S, p[1] * S)

    for k in range(3):
        col, lab = colors[k], labels[k]
        if inplane[k] < 0.25:                              # along the view direction
            r = 2.2 * lw
            if U[k, 2] > 0:
                d.ellipse([*sc((ox - r, oy - r)), *sc((ox + r, oy + r))], fill=col)
            else:
                d.ellipse([*sc((ox - 2 * r, oy - 2 * r)), *sc((ox + 2 * r, oy + 2 * r))],
                          outline=col, width=int(lw * S))
                q = 1.4 * r
                d.line([*sc((ox - q, oy - q)), *sc((ox + q, oy + q))], fill=col, width=int(lw * S))
                d.line([*sc((ox - q, oy + q)), *sc((ox + q, oy - q))], fill=col, width=int(lw * S))
            p = np.array([ox, oy]) + away * 0.30 * s
            d.text(sc(p), lab, fill=col, font=font, anchor="mm")
            continue
        u = dirs[k]; n = np.array([-u[1], u[0]])
        tip = np.array([ox, oy]) + u * lens[k]
        hl = min(head_l, 0.45 * lens[k])                   # short (foreshortened) arrows keep a shaft
        hw = head_w * hl / head_l
        base = tip - u * hl
        d.line([*sc((ox, oy)), *sc(base + u * 0.3 * hl)], fill=col, width=int(lw * S))
        d.polygon([sc(tip), sc(base + n * hw), sc(base - n * hw)], fill=col)
        d.text(sc(tip + u * 0.22 * s), lab, fill=col, font=font, anchor="mm")

    return tile.resize((W, Ht), Image.LANCZOS)


def label_font(args, italic):
    from PIL import ImageFont
    try:
        import matplotlib
        fdir = pathlib.Path(matplotlib.get_data_path()) / "fonts/ttf"
        return ImageFont.truetype(str(fdir / ("DejaVuSans-Oblique.ttf" if italic else "DejaVuSans.ttf")),
                                  int(0.30 * args.axis_size))
    except Exception:
        return ImageFont.load_default()


def legend_tile(elements, col, rad, args, vertical=False):
    """Element key: each element as a sphere rendered exactly like in the structure (same colour,
    finish, light and size at the same px/Å) followed by its symbol."""
    import tempfile
    from PIL import Image, ImageDraw
    font = label_font(args, italic=False)
    items = []
    with tempfile.TemporaryDirectory() as tmp:
        for e in elements:
            r = rad(e)
            obj = [f"sphere{{<0,0,0>,{r:.3f} pigment{{{rgb(col(e))}}} finish{{{TEXTURES[args.texture]}}}}}"]
            png = pathlib.Path(tmp) / f"{e}.png"
            write_and_render(png, np.zeros((1, 3)), np.zeros((1, 3)), obj, set(), np.array([r]), args,
                             margin=0.08)
            items.append((Image.open(png).convert("RGBA"), e))
    gap_txt, gap_item = int(0.06 * args.axis_size), int(0.22 * args.axis_size)
    tw = lambda t: int(font.getlength(t)) if hasattr(font, "getlength") else 10 * len(t)
    fh = int(0.30 * args.axis_size)
    if vertical:
        rowh = max(max(im.height for im, _ in items), fh)
        W = max(im.width for im, _ in items) + gap_txt + max(tw(t) for _, t in items) + int(0.12 * args.axis_size)
        H = len(items) * rowh + (len(items) - 1) * int(0.08 * args.axis_size)
    else:
        rowh = max(max(im.height for im, _ in items), fh)
        W = sum(im.width + gap_txt + tw(t) for im, t in items) + gap_item * (len(items) - 1) + int(0.12 * args.axis_size)
        H = rowh
    tile = Image.new("RGBA", (W, H), (255, 255, 255, 0))
    d = ImageDraw.Draw(tile)
    x = y = 0
    sw = max(im.width for im, _ in items)
    for im, t in items:
        if vertical:
            tile.alpha_composite(im, ((sw - im.width) // 2, y + (rowh - im.height) // 2))
            d.text((sw + gap_txt, y + rowh // 2), t, fill="black", font=font, anchor="lm")
            y += rowh + int(0.08 * args.axis_size)
        else:
            tile.alpha_composite(im, (x, (rowh - im.height) // 2))
            d.text((x + im.width + gap_txt, rowh // 2), t, fill="black", font=font, anchor="lm")
            x += im.width + gap_txt + tw(t) + gap_item
    return tile


def attach(png, bottom_tiles, right_tile, args):
    """Add a strip below the picture (tiles side by side) and/or a column at its right."""
    from PIL import Image
    im0 = Image.open(png).convert("RGBA")
    pad = int(0.25 * args.axis_size)
    sh = max([t.height for t in bottom_tiles], default=0)
    sw = sum(t.width for t in bottom_tiles) + pad * max(0, len(bottom_tiles) - 1)
    rw = right_tile.width + pad if right_tile is not None else 0
    W = max(im0.width + rw, sw + pad // 2)
    H = im0.height + sh
    if right_tile is not None:
        H = max(H, right_tile.height)
    im = Image.new("RGBA", (W, H), (255, 255, 255, 0 if args.transparent else 255))
    im.paste(im0, (0, 0))
    x = 0
    for t in bottom_tiles:                            # bottom-aligned, left to right
        im.alpha_composite(t, (x, im0.height + sh - t.height))
        x += t.width + pad
    if right_tile is not None:                        # vertically centred on the picture
        im.alpha_composite(right_tile, (im0.width + pad // 2, max(0, (im0.height - right_tile.height) // 2)))
    (im if args.transparent else im.convert("RGB")).save(png)


def output_name(path, view, outdir):
    p = pathlib.Path(path)
    stem = p.parent.name if p.stem.upper() in ("POSCAR", "CONTCAR") and p.parent.name else p.stem
    tag = re.sub(r"[^A-Za-z0-9]+", "", view.replace("*", "star"))
    return pathlib.Path(outdir) / f"{stem}_view-{tag}.png"


# ============================================================================ main
def distance_signature(a, rc=4.0):
    from ase.neighborlist import neighbor_list
    d = np.round(neighbor_list("d", a, rc), 3)
    vals, counts = np.unique(d, return_counts=True)     # distances and how often per atom
    return {(float(x), round(c / len(a), 6)) for x, c in zip(vals, counts)}


def style_maps(args):
    colors = {**{e: to_rgb(c) for e, c in DEFAULT_COLORS.items()},
              **{k.split(":")[0]: to_rgb(k.split(":")[1]) for k in args.color}}
    radii = {**DEFAULT_RADII, **{k.split(":")[0]: float(k.split(":")[1]) for k in args.radius}}
    col = lambda e: colors.get(e, tuple(jmol_colors[atomic_numbers[e]]))
    rad = lambda e: radii.get(e, args.radius_scale * covalent_radii[atomic_numbers[e]])
    return col, rad


def element_order(atoms_list):
    seen = []
    for a in atoms_list:
        for e in a.get_chemical_symbols():
            if e not in seen:
                seen.append(e)
    return seen


def render(path, args):
    atoms = load(path)
    original = atoms.copy()
    sg = ""
    frame = None                                      # (W, parent fractional sites, symbols)
    if args.transform:
        P = np.array([int(x) for x in args.transform.split()]).reshape(3, 3)
        atoms = recell(atoms, P @ atoms.cell[:])
    elif args.parent:
        parent, psg = conventional_atoms(load(args.parent), args.symprec)
        if args.permute:
            parent = permute_atoms(parent, args.permute)
        atoms, info = align_to_parent(atoms, parent, args.symprec, supercell=args.supercell)
        sg = f"in the frame of {psg} parent"
        frame = (info["V"] / np.diag(info["P"])[:, None], parent.get_scaled_positions(),
                 np.array(parent.get_chemical_symbols()))
        print(f"{path}: cell = {' x '.join(f'{k}{x}' for k, x in zip(np.diag(info['P']), 'abc'))} of the parent "
              f"(axis strain {np.round(100 * info['strain'], 2)} %), "
              f"translated by {np.round(info['t'], 4)} (parent fractional); "
              f"atoms vs parent sites: rms {info['rms']:.3f} Å, max {info['dmax']:.3f} Å")
        if info["rms"] > 1.0:
            print(f"  WARNING: atoms are far from the parent sites (rms {info['rms']:.2f} Å): this "
                  "structure may not derive from this parent, and its frame may not be meaningful")
    elif args.setting == "conventional":
        atoms, sg = conventional_atoms(atoms, args.symprec)
    elif args.setting == "primitive":
        new, sg = spglib_cell(atoms, "primitive", args.symprec)
        atoms = recell(atoms, new)

    if args.permute and not args.parent:
        atoms = permute_atoms(atoms, args.permute)

    # check: the re-described crystal has exactly the same interatomic distances (< 4 Å)
    if distance_signature(original) != distance_signature(atoms):
        sys.exit(f"{path}: distances changed after the cell change -- not rendering")

    sym = atoms.get_chemical_symbols()
    extra = {frozenset(k.split(":")[0].split("-")): float(k.split(":")[1]) for k in args.bond}
    removed = {frozenset(k.split("-")) for k in args.no_bond}
    cut = cutoff_table(sym, args.bond_factor, extra, removed)
    col, rad = style_maps(args)
    if args.style in ("polyhedra", "both") and not args.polyhedra:
        sys.exit("--style polyhedra/both needs --polyhedra El1,El2 (the centre atoms)")
    cell = atoms.cell[:]
    vdir = parse_direction(args.view, cell)
    if args.up:
        up = parse_direction(args.up, cell)
    else:
        up = next(parse_direction(x, cell) for x in ("c", "b", "a")
                  if abs(parse_direction(x, cell) @ vdir) /
                  np.linalg.norm(parse_direction(x, cell)) / np.linalg.norm(vdir) < 0.95)
    R = view_rotation(vdir, up, args.tilt)

    complete = True if args.complete_bonds else (set(args.polyhedra) or None)
    slice_axis = None
    if args.slice:
        names = {"a": 0, "b": 1, "c": 2, "a*": 0, "b*": 1, "c*": 2}
        slice_axis = names.get(args.view.strip(),
                               int(np.argmax(np.abs(vdir @ np.linalg.inv(cell)))))
    c, inside = build_cluster(atoms, args.repeat, args.pad, cut, complete,
                              slice_axis=slice_axis, slice_range=args.slice)
    shown = np.diag(args.repeat) @ cell if args.cell_box == "repeat" else cell

    arrows = None
    if args.arrows:
        if frame is None:
            sys.exit("--arrows needs --parent (the displacements are measured from the parent sites)")
        W, fpar, spar = frame
        def disp(positions, symbols):
            X = positions @ np.linalg.inv(W)
            u = np.zeros_like(positions)
            for e in set(symbols):
                m = symbols == e
                D = X[m][:, None, :] - fpar[spar == e][None, :, :]
                D -= np.round(D)
                Dc = D @ W
                u[m] = Dc[np.arange(m.sum()), np.linalg.norm(Dc, axis=2).argmin(1)]
            return u
        shift = disp(atoms.positions, np.array(atoms.get_chemical_symbols())).mean(0)   # rigid offset
        cs = np.array(c.get_chemical_symbols())
        u = disp(c.positions, cs) - shift
        want = set(cs) if args.arrows == ["all"] else set(args.arrows)
        arrows = [(c.positions[i], args.arrow_scale * u[i]) for i in range(len(c)) if cs[i] in want]
    pos, corners, objs, hide = scene(c, inside, R, shown, args, col, rad, cut, arrows=arrows)
    rads = np.array([rad(e) for e in c.get_chemical_symbols()])

    out = output_name(path, args.view, args.outdir)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_and_render(out.absolute(), pos, corners, objs, hide, rads, args)
    bottom = [axis_tile(R, shown, ["a", "b", "c"], args)] if args.axes else []
    right = None
    if args.legend != "none":
        key = legend_tile(element_order([original]), col, rad, args, vertical=(args.legend == "right"))
        if args.legend == "bottom":
            bottom.append(key)
        else:
            right = key
    if bottom or right is not None:
        attach(out, bottom, right, args)
    lens = np.linalg.norm(cell, axis=1)
    print(f"{out}: {sg + ', ' if sg else ''}cell a,b,c = {lens.round(3)} Å, view {args.view}, "
          f"{len(c) - len(hide)} atoms drawn, {args.scale} px/Å")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    g = p.add_argument_group("cell")
    g.add_argument("--setting", choices=["file", "conventional", "primitive"], default="file")
    g.add_argument("--transform", help='integer matrix "n11 ... n33": new cell = P @ cell')
    g.add_argument("--parent", "--match-cell", dest="parent", metavar="REF",
                   help="draw in the frame of the parent structure REF (its conventional cell, with "
                        "--permute applied): same axes, signs and origin, found by matching atoms")
    g.add_argument("--symprec", type=float, default=1e-3)
    g.add_argument("--supercell", nargs=3, type=int, default=None, metavar=("KA", "KB", "KC"),
                   help="with --parent: force the cell to be KA a x KB b x KC c of the parent "
                        "(e.g. from the group-subgroup relation); default: found automatically")
    g.add_argument("--permute", choices=["abc", "bca", "cab", "acb", "bac", "cba"],
                   help="relabel the axes of the chosen cell (e.g. cab: a<-c, b<-a, c<-b), to match a "
                        "non-standard setting such as Cmcm with a the short axis")
    g.add_argument("--repeat", nargs=3, type=int, default=(1, 1, 1), metavar=("NA", "NB", "NC"))
    g.add_argument("--pad", type=float, default=0.0, help="extra fractional range around the box")
    g.add_argument("--cell", choices=["dashed", "solid", "none"], default="dashed")
    g.add_argument("--cell-box", choices=["one", "repeat"], default="one",
                   help="outline one cell or the whole repeated box")
    g = p.add_argument_group("view")
    g.add_argument("--view", default="a", help="a b c a* b* c* '[u v w]' '(h k l)'")
    g.add_argument("--up", default=None)
    g.add_argument("--tilt", nargs=2, type=float, default=(0, 0), metavar=("H", "V"),
                   help="extra rotation (deg) about screen-up and screen-right, for a 3D look")
    g.add_argument("--perspective", type=float, nargs="?", const=4.0, default=None, metavar="DIST",
                   help="perspective camera at DIST x the picture size (default 4); orthographic if absent")
    g.add_argument("--no-axes", dest="axes", action="store_false", help="no a/b/c indicator")
    g.add_argument("--legend", choices=["bottom", "right", "none"], default="bottom",
                   help="element key: in the strip below (next to the axes), at the right, or none")
    g.add_argument("--legend-only", action="store_true",
                   help="write only legend.png (elements of all files, same style and scale), "
                        "e.g. one key for a multi-panel figure")
    g.add_argument("--axis-size", type=int, default=110, help="axis indicator size in pixels")
    g.add_argument("--axis-colors", choices=["black", "vesta"], default="black",
                   help="black, or a/b/c in red/green/blue as in VESTA")
    g.add_argument("--axis-upright", dest="axis_italic", action="store_false",
                   help="upright a, b, c labels (default italic, the crystallographic convention)")
    g = p.add_argument_group("bonds and polyhedra")
    g.add_argument("--bond-factor", type=float, default=1.2,
                   help="bond if d < factor*(r_cov,i + r_cov,j)")
    g.add_argument("--bond", action="append", default=[], metavar="A-B:DMAX")
    g.add_argument("--no-bond", action="append", default=[], metavar="A-B")
    g.add_argument("--style", choices=["sticks", "polyhedra", "both", "balls"], default="sticks",
                   help="ball-and-stick (default), polyhedra, both, or balls only")
    g.add_argument("--complete-bonds", action="store_true", help="add all bonded atoms outside the box")
    g.add_argument("--hide-unbound", action="store_true", help="hide added atoms with no bond")
    g.add_argument("--slice", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                   help="only atoms with fractional coordinate in [LO, HI) along the view axis "
                        "(e.g. 0 0.25 with --view a: one plane of atoms, nothing behind it)")
    g.add_argument("--arrows", type=lambda s: s.split(","), default=None, metavar="El1,El2|all",
                   help="with --parent: arrows from each atom showing its displacement from the "
                        "parent site (rigid shift removed)")
    g.add_argument("--arrow-scale", type=float, default=4.0, help="arrow length = scale x displacement")
    g.add_argument("--arrow-width", type=float, default=0.09, help="arrow shaft radius, Angstrom")
    g.add_argument("--arrow-color", default="#b03a00")
    g.add_argument("--polyhedra", type=lambda s: s.split(","), default=[], metavar="El1,El2",
                   help="centre atoms of the polyhedra (for --style polyhedra/both)")
    g.add_argument("--poly-transmit", type=float, default=0.55, help="0 opaque ... 1 invisible")
    g = p.add_argument_group("style")
    g.add_argument("--color", action="append", default=[], metavar="El:#rrggbb")
    g.add_argument("--radius", action="append", default=[], metavar="El:R")
    g.add_argument("--radius-scale", type=float, default=0.45, help="default radius = scale*r_cov")
    g.add_argument("--texture", choices=list(TEXTURES), default="ase3",
                   help="sphere/stick finish (ase3: glossy, as ASE)")
    g.add_argument("--no-shadows", dest="shadows", action="store_false")
    g.add_argument("--bond-width", type=float, default=0.15)
    g.add_argument("--cell-width", type=float, default=0.03)
    g.add_argument("--dash", type=float, default=0.35, help="dash length, Angstrom")
    g.add_argument("--scale", type=float, default=60.0, help="pixels per Angstrom")
    g.add_argument("--margin", type=float, default=0.6, help="blank border, Angstrom")
    g.add_argument("--transparent", action="store_true")
    g.add_argument("--outdir", default=".")
    g.add_argument("--keep-pov", action="store_true")
    args = p.parse_args()
    args.arrow_rgb = to_rgb(args.arrow_color)
    if args.legend_only:
        col, rad = style_maps(args)
        tile = legend_tile(element_order([load(f) for f in args.files]), col, rad, args,
                           vertical=(args.legend == "right"))
        out = pathlib.Path(args.outdir) / "legend.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image
        bg = Image.new("RGBA", tile.size, (255, 255, 255, 0 if args.transparent else 255))
        bg.alpha_composite(tile)
        (bg if args.transparent else bg.convert("RGB")).save(out)
        print(f"{out}: legend for {', '.join(element_order([load(f) for f in args.files]))}")
        return
    for f in args.files:
        render(f, args)


if __name__ == "__main__":
    main()