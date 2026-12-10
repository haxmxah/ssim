"""
Prepare a finite-displacement phonon calculation for VASP.

Reads a relaxed structure, builds the supercell with phonopy, writes one
VASP folder per displaced supercell and a human-readable phonons_info.txt
that describes the setup.

Example:
    python scripts/prepare_phonons.py CONTCAR --kpoints-length 30 \
        --out-dir to_run/phonons/cmcm_optB86b-vdW \
        --template-dir templates/vasp_phonons --scale 2

The input is first reduced to its primitive cell (Niggli-reduced, so
that it is as compact as possible); --keep-cell skips this. The
supercell is chosen automatically so that the three sides grow up
to the longest side of the unit cell, rounding down (see
choose_supercell). Use --target-length to ask for a given size, or
--supercell N1 N2 N3 to set it by hand.

Larger supercells for convergence tests are multiples of that base one:
--scale 2 3 multiplies every axis (2x2x1 -> 4x4x2, 6x6x3) and
--scale-axes 2 2 1 multiplies each axis on its own (2x2x1 -> 4x4x1).
The base supercell is always included. Add --dry-run to only print a
table of the supercells and write nothing.

Output, one subfolder per supercell, e.g. out-dir/vasp_2x2x1:
    phonons_info.txt     what was done and with which settings
    phonopy_disp.yaml    phonopy setup, needed to process the forces
    POSCAR_unitcell      exact cell used, in case the CONTCAR changes
    disp-001, ...        POSCAR + KPOINTS (+ template files)
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import phonopy
import spglib
from ase import Atoms
from ase.build import niggli_reduce
from ase.io import read, write

from ssim import phonons, structures, vasp_io
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer



def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate VASP displacement folders for phonopy."
    )
    parser.add_argument("structure", type=Path,
                        help="Relaxed unit cell (CONTCAR, POSCAR, ...)")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--supercell", type=int, nargs=3,
                      metavar=("N1", "N2", "N3"),
                      help="Set the diagonal supercell by hand")
    size.add_argument("--target-length", type=float, default=None,
                      metavar="L_ANG",
                      help="Grow every side up to about L Å, rounding "
                           "down (default: longest side of the unit "
                           "cell)")
    parser.add_argument("--keep-cell", action="store_true",
                        help="Build the supercell on the cell as read, "
                             "instead of on its Niggli-reduced "
                             "primitive cell")
    parser.add_argument("--use-lengths", action="store_true",
                        help="Measure the sides with |a_i| instead of the "
                             "interplanar spacings d_i")
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="Accept sides up to this fraction longer "
                             "than the target (default 0.05)")
    parser.add_argument("--scale", type=int, nargs="+", default=[],
                        metavar="F",
                        help="Also write the base supercell times F along "
                             "every axis, e.g. --scale 2 3")
    parser.add_argument("--scale-axes", type=int, nargs=3,
                        action="append", default=[],
                        metavar=("F1", "F2", "F3"),
                        help="Also write the base supercell times F_i "
                             "along each axis. Can be repeated")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Parent folder, one vasp_N1xN2xN3 subfolder "
                             "is created per supercell")

    kpoints = parser.add_mutually_exclusive_group(required=True)
    kpoints.add_argument("--kpoints-relax", type=int, nargs=3,
                         metavar=("K1", "K2", "K3"),
                         help="Mesh of the relaxation, scaled to the "
                              "supercell")
    kpoints.add_argument("--kpoints", type=int, nargs=3,
                         metavar=("K1", "K2", "K3"),
                         help="Mesh for the base supercell, used as "
                              "is (scaled for larger ones)")
    kpoints.add_argument("--kpoints-length", type=float, metavar="R_K",
                         help="Length rule N_i = round(R_k / d_i) for "
                              "each supercell, e.g. 30")

    parser.add_argument("--distance", type=float, default=0.01,
                        help="Displacement amplitude in Å (default 0.01)")
    parser.add_argument("--no-plusminus", action="store_true",
                        help="Displace only in + direction (half the "
                             "calculations, slightly less accurate)")
    parser.add_argument("--primitive-matrix", default="auto",
                        choices=["auto", "P"],
                        help="Phonopy primitive matrix: auto, or P to use "
                             "the input cell as is (default auto)")
    parser.add_argument("--template-dir", type=Path, default=None,
                        help="Folder with INCAR, POTCAR, job script... "
                             "copied into every disp-XXX")
    parser.add_argument("--symprec", type=float, default=1e-5)
    parser.add_argument("--force", action="store_true",
                        help="Overwrite the supercell folders if they "
                             "already exist")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print a table of the supercells (and the "
                             "full summary if there is only one) and "
                             "write nothing")
    return parser.parse_args()


def _cell_type(atoms, symprec):
    """
    Say whether the cell is the primitive or the conventional cell.

    Compares the number of atoms with the spglib primitive and
    conventional standard cells.
    """
    cell = structures.spglib_cell(atoms)
    n_prim = len(spglib.standardize_cell(
        cell, to_primitive=True, no_idealize=True, symprec=symprec)[2])
    n_conv = len(spglib.standardize_cell(
        cell, to_primitive=False, no_idealize=True, symprec=symprec)[2])

    n_atoms = len(atoms)
    if n_atoms == n_prim:
        kind = "primitive"
    elif n_atoms == n_conv:
        kind = "conventional"
    else:
        kind = "other"
    return kind, n_prim, n_conv


def choose_supercell(atoms, target_length_ang=None, use_lengths=False,
                     tolerance=0.05):
    """
    Choose a diagonal supercell with the three sides about equally long,
    without going past the target length.

    N_i = floor(L (1 + tolerance) / s_i), with s_i the interplanar
    spacing d_i or the lattice length |a_i|. If L is not given it is the
    longest side of the unit cell, so that axis stays at N = 1 and the
    others grow up to it.

    The tolerance lets a side go slightly past L, e.g. 2 x 8.3 = 16.6 Å
    is accepted for L = 16.0 Å.

    Returns
    -------
    supercell : list of 3 ints
    target_length_ang : float, the target L actually used
    """
    if use_lengths:
        sides = np.linalg.norm(atoms.cell[:], axis=1)
    else:
        sides = structures.interplanar_spacings(atoms)
    if target_length_ang is None:
        target_length_ang = sides.max()
    n = np.floor(target_length_ang * (1 + tolerance) / sides)
    return [int(k) for k in np.maximum(1, n)], float(target_length_ang)


def short_image_warning(atoms, supercell, min_distance_ang=10.0):
    """
    Return a warning if a displaced atom is closer than min_distance_ang
    to its own periodic image, otherwise an empty string.

    That distance is the smallest interplanar spacing of the supercell,
    and it limits how far the force constants reach.
    """
    shortest = (structures.interplanar_spacings(atoms) * supercell).min()
    if shortest >= min_distance_ang:
        return ""
    return (f"WARNING: shortest image distance d_i = {shortest:.1f} Å "
            f"(< {min_distance_ang:.0f} Å)")


def primitive_cell(atoms, symprec, mode='vaspkit', angle_tolerance=5.0):
    """
    Return the primitive cell of atoms.

    mode='vaspkit': Setyawan-Curtarolo standard primitive cell, as written
        by VASPKIT 303 (PRIMCELL.vasp). Use it when the cell must match a
        VASPKIT k-path.
    mode='niggli_reduced': spglib primitive cell, Niggli-reduced. It is the
        most compact cell, so a diagonal supercell of it does not waste
        atoms along skewed directions.

    The species keep the order of the input, so the same POTCAR works.
    """
    if mode == 'vaspkit':
        structure = AseAtomsAdaptor.get_structure(atoms)
        analyzer = SpacegroupAnalyzer(structure, symprec=symprec,
                                      angle_tolerance=angle_tolerance)
        standard = analyzer.get_primitive_standard_structure(
            international_monoclinic=False)
        primitive = AseAtomsAdaptor.get_atoms(standard)

    elif mode == 'niggli_reduced':
        cell = structures.spglib_cell(atoms)
        lattice, positions, numbers = spglib.find_primitive(
            cell, symprec=symprec, angle_tolerance=angle_tolerance)
        primitive = Atoms(numbers=numbers, cell=lattice,
                          scaled_positions=positions, pbc=True)
        niggli_reduce(primitive)

    else:
        raise ValueError(f"unknown mode {mode!r}; "
                         "use 'vaspkit' or 'niggli_reduced'")

    species = list(dict.fromkeys(atoms.get_chemical_symbols()))
    symbols = primitive.get_chemical_symbols()
    order = sorted(range(len(primitive)),
                   key=lambda i: species.index(symbols[i]))
    
    return primitive[order]


def scale_factors(scale, scale_axes):
    """
    Return the list of per-axis factors, starting with [1, 1, 1].

    Duplicates are removed, keeping the first occurrence.
    """
    factors = [[1, 1, 1]]
    for f in scale:
        factors.append([f, f, f])
    for f in scale_axes:
        factors.append(list(f))

    unique = []
    for f in factors:
        if f not in unique:
            unique.append(f)
    return unique


def _potcar_species(potcar):
    """Return the element of each block of a POTCAR, in order."""
    species = []
    for line in Path(potcar).read_text().splitlines():
        # e.g. "   TITEL  = PAW_PBE Sn_d 06Sep2000"
        if "TITEL" in line:
            species.append(line.split()[3].split("_")[0])
    return species


def kpoint_density(atoms, mesh):
    """
    Describe how dense a k-point mesh is for a cell.

    Returns
    -------
    length_ang : np.ndarray, N_i * d_i in Å, the effective R_k per axis
        (the same value on every axis means the same density)
    spacing_inv_ang : np.ndarray, 2 pi / (N_i * d_i) in 1/Å, the k-point
        spacing in the convention of VASP's KSPACING
    kppra : int, k-points per reciprocal atom, N1 * N2 * N3 * n_atoms
    """
    mesh = np.array(mesh)
    length_ang = mesh * structures.interplanar_spacings(atoms)
    spacing_inv_ang = 2 * np.pi / length_ang
    kppra = int(np.prod(mesh) * len(atoms))
    return length_ang, spacing_inv_ang, kppra


def _format_vector(values, decimals=4):
    return "[" + ", ".join(f"{v:.{decimals}f}" for v in values) + "]"


def info_text(args, unitcell, phonon, supercell, kpoints_super,
              how_chosen, cell_note):
    """Return a plain-text summary of the phonon setup."""

    supercell = np.array(supercell)
    symbol, number = structures.space_group(unitcell, symprec=args.symprec)
    kind, n_prim, n_conv = _cell_type(unitcell, args.symprec)
    lattice = structures.lattice_parameters(unitcell)
    lengths = np.linalg.norm(unitcell.cell[:], axis=1)
    spacings = structures.interplanar_spacings(unitcell)

    # Order as it appears in the POSCAR, which the POTCAR must follow
    symbols = unitcell.get_chemical_symbols()
    species = list(dict.fromkeys(symbols))
    counts = [symbols.count(s) for s in species]
    formula = "".join(f"{s}{c}" for s, c in zip(species, counts))
    poscar_species = list(dict.fromkeys(phonon.supercell.symbols))
    primitive_matrix = np.round(phonon.primitive_matrix, 5)

    k_length, k_spacing, kppra = kpoint_density(phonon.supercell,
                                                kpoints_super)

    commens = phonons.qpoint_commensurability(
        structures.get_seekpath(unitcell, symprec=args.symprec), supercell
    )

    lines = [
        "=" * 52,
        "Phonon setup (finite displacements, phonopy + VASP)",
        "=" * 52,
        f"Created:          {datetime.now():%Y-%m-%d %H:%M}",
        f"Command:          python {' '.join(sys.argv)}",
        f"phonopy version:  {phonopy.__version__}",
        f"spglib version:   {spglib.__version__}",
        "",
        "---------------",
        "Input unit cell",
        "---------------",
        f"File:                     {args.structure.resolve()}",
        f"Transformed:              {cell_note}",
        f"Formula:                  {formula} "
        f"({structures.n_formula_units(unitcell)} formula units)",
        f"Species count:            "
        + ", ".join(f"{s} {c}" for s, c in zip(species, counts)),
        f"Atoms:                    {len(unitcell)}",
        f"Space group:              {symbol} ({number}), "
        f"symprec = {args.symprec}",
        f"Cell type:                {kind} (spglib primitive: "
        f"{n_prim} atoms, conventional: {n_conv} atoms)",
        f"a, b, c (Å):              {lattice['a']:.4f}, {lattice['b']:.4f}, "
        f"{lattice['c']:.4f}",
        f"alpha, beta, gamma (deg): {lattice['alpha']:.3f}, "
        f"{lattice['beta']:.3f}, {lattice['gamma']:.3f}",
        f"Volume (Å^3):             {lattice['volume']:.4f}",
        f"Lengths |a_i| (Å):        {_format_vector(lengths)}",
        f"Spacings d_i (Å):         {_format_vector(spacings)}",
        "",
        "----------------------",
        "Phonopy primitive cell",
        "----------------------",
        f"primitive_matrix: {args.primitive_matrix}, resolved to "
        f"{primitive_matrix.tolist()}",
        f"Atoms:            {len(phonon.primitive)}",
        f"Point group:      {phonon.primitive_symmetry.pointgroup_symbol}",
        "",
        "---------",
        "Supercell",
        "---------",
        f"Supercell matrix: {supercell.tolist()} "
        "(diagonal, of the input cell)",
        f"Chosen by:        {how_chosen}",
        short_image_warning(unitcell, supercell),
        f"Lengths (Å):      {_format_vector(lengths * supercell)}",
        f"Spacings (Å):     {_format_vector(spacings * supercell)}",
        f"Atoms:            {len(phonon.supercell)}",
        f"Point group:      {phonon.symmetry.pointgroup_symbol}",
        f"POSCAR species:   {' '.join(poscar_species)}"
        "  <- POTCAR must follow this order",
        "",
        "------------------------",
        "k-points (Gamma-centred)",
        "------------------------",
        f"Relaxation mesh:  {args.kpoints_relax or 'not given'}",
        f"Length rule R_k:  {args.kpoints_length or 'not used'}",
        f"Supercell mesh:   {[int(k) for k in kpoints_super]}",
        f"N_i * d_i (Å):    {_format_vector(k_length, decimals=1)}"
        "  <- effective R_k per axis",
        f"Spacing (1/Å):    {_format_vector(k_spacing, decimals=3)}"
        "  <- 2 pi / (N_i d_i), as VASP KSPACING",
        f"k-points x atoms: {kppra} (KPPRA)",
        "",
        "-------------",
        "Displacements",
        "-------------",
        f"Amplitude (Å):    {args.distance}",
        f"Plus and minus:   {'no' if args.no_plusminus else 'auto'}",
        f"Number:           {len(phonon.supercells_with_displacements)}",
        f"Template dir:     "
        f"{args.template_dir.resolve() if args.template_dir else 'none'}",
        "",
        "  folder    atom  species  direction (Å)",
    ]
    symbols = phonon.supercell.symbols
    for i, disp in enumerate(phonon.displacements, start=1):
        atom = int(disp[0])
        lines.append(
            f"  disp-{i:03d}  {atom + 1:4d}  {symbols[atom]:7s}  "
            f"{_format_vector(disp[1:], decimals=5)}"
        )

    lines += [
        "",
        "--------------------------------------------------------",
        "High-symmetry q-points sampled exactly by this supercell",
        "--------------------------------------------------------",
        "(q in the reciprocal basis of the input cell)",
        commens.to_string(index=False),
        "",
    ]
    return "\n".join(lines)


def main():
    args = parse_args()
    unitcell = read(args.structure)
    cell_note = "none, used as read"
    if not args.keep_cell:
        n_read = len(unitcell)
        unitcell = primitive_cell(unitcell, args.symprec)
        cell_note = (f"reduced to the Niggli primitive cell "
                     f"({n_read} -> {len(unitcell)} atoms)")
        if args.kpoints_relax is not None:
            sys.exit("--kpoints-relax refers to the cell as read, which "
                     "is replaced by its primitive cell. Use "
                     "--kpoints-length (e.g. 30) or add --keep-cell.")

    if args.supercell is None:
        base, target = choose_supercell(
            unitcell, args.target_length, args.use_lengths, args.tolerance
        )
        measure = "|a_i|" if args.use_lengths else "spacings d_i"
        how_chosen = (f"automatic, {measure} up to {target:.2f} Å "
                      f"(rounded down, tolerance {args.tolerance:.0%})")
    else:
        base = list(args.supercell)
        how_chosen = "by hand (--supercell)"

    if args.kpoints_relax is not None:
        base_kpoints = np.array(args.kpoints_relax)
        base_kpoints_cell = [1, 1, 1]
    elif args.kpoints_length is not None:
        base_kpoints, base_kpoints_cell = None, None
    else:
        base_kpoints = np.array(args.kpoints)
        base_kpoints_cell = base

    # Build everything first, so nothing is written if a check fails
    setups = []
    for factor in scale_factors(args.scale, args.scale_axes):
        supercell = [int(n * f) for n, f in zip(base, factor)]
        out_dir = args.out_dir / "phonons_{}x{}x{}".format(*supercell)
        phonon = phonons.build(
            unitcell, supercell, primitive_matrix=args.primitive_matrix,
            distance=args.distance,
            is_plusminus=False if args.no_plusminus else "auto",
        )
        # Same k-point density as base_kpoints, which was used for
        # base_kpoints_cell (the unit cell or the base supercell)
        if base_kpoints is None:
            kpoints_super = vasp_io.kpoint_mesh(phonon.supercell,
                                                args.kpoints_length)
        else:
            ratio = np.array(supercell) // np.array(base_kpoints_cell)
            kpoints_super = vasp_io.supercell_kpoints(base_kpoints, ratio)
        how = how_chosen
        if factor != [1, 1, 1]:
            how += f", base {base} x {factor}"
        setups.append((supercell, out_dir, phonon, kpoints_super, how))

    if args.dry_run:
        print(f"{'supercell':>10s}  {'d_i of the supercell (Å)':>26s}  "
              f"{'atoms':>6s}  {'disps':>5s}  {'kpoints':>9s}  "
              f"{'N_i * d_i (Å)':>18s}")
        spacings = structures.interplanar_spacings(unitcell)
        for supercell, _, phonon, kpoints_super, _ in setups:
            name = "{}x{}x{}".format(*supercell)
            sides = _format_vector(spacings * supercell, decimals=2)
            k_length = kpoint_density(phonon.supercell, kpoints_super)[0]
            mesh = "x".join(str(int(k)) for k in kpoints_super)
            print(f"{name:>10s}  {sides:>26s}  {len(phonon.supercell):6d}  "
                  f"{len(phonon.displacements):5d}  {mesh:>9s}  "
                  f"{_format_vector(k_length, decimals=1):>18s}  "
                  f"{short_image_warning(unitcell, supercell)}")
        if len(setups) == 1:
            supercell, _, phonon, kpoints_super, how = setups[0]
            print()
            print(info_text(args, unitcell, phonon, supercell,
                            kpoints_super, how, cell_note))
        return

    if args.template_dir is not None:
        potcar = args.template_dir / "POTCAR"
        poscar_species = list(dict.fromkeys(setups[0][2].supercell.symbols))
        if potcar.exists() and _potcar_species(potcar) != poscar_species:
            sys.exit(f"POTCAR species {_potcar_species(potcar)} do not "
                     f"match the POSCAR order {poscar_species}.")

    existing = [
        out_dir for _, out_dir, _, _, _ in setups
        if out_dir.exists() and any(out_dir.iterdir())
    ]
    if existing and not args.force:
        names = "\n".join(f"  {d}" for d in existing)
        sys.exit(f"These folders are not empty (use --force to overwrite "
                 f"them):\n{names}")

    for supercell, out_dir, phonon, kpoints_super, how in setups:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        folders = vasp_io.write_displacements(
            phonon, out_dir, kpoints_super, template_dir=args.template_dir
        )
        write(out_dir / "POSCAR_unitcell", unitcell, format="vasp",
              direct=True)
        text = info_text(args, unitcell, phonon, supercell, kpoints_super,
                         how, cell_note)
        (out_dir / "phonons_info.txt").write_text(text)
        print(f"Wrote {len(folders):3d} displacement folders in {out_dir}")


if __name__ == "__main__":
    main()