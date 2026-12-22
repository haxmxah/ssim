"""
Prepare a VASP relaxation of one structure.

Reads a structure, puts it in the chosen cell, and writes POSCAR,
KPOINTS, INCAR and a human-readable relax_info.txt in one folder,
plus the files of --template-dir (POTCAR, job script, ...).

Example:
    python scripts/prepare_relax.py POSCAR_distorted --kpoints-length 30 \
        --incar templates/vasp_relax/INCAR \
        --template-dir templates/vasp_relax \
        --out-dir to_run/relax/cmc21_optB86b-vdW

Cell, chosen with --cell (structures.primitive_cell):
  standard (default)  standard primitive cell, the ssim convention.
                      Same cell as prepare_phonons.py, so the CONTCAR
                      can go straight into it.
  conventional        standard conventional cell (twice the atoms for
                      C-centred cells such as Cmcm and Cmc2_1).
  vaspkit, niggli     primitive cells of earlier runs.
--keep-cell writes the structure as read.

INCAR: the tags of --incar (functional, ENCUT, vdW, parallelisation...)
are kept, the relaxation tags (IBRION, ISIF, NSW, EDIFF, EDIFFG, ...)
are removed from it and set again from the options. Without --incar,
the INCAR of --template-dir is used if there is one, otherwise a
minimal INCAR is written and --encut is required.

Species order: VASP pairs the POTCAR datasets with the POSCAR species
by position, so both must list the species in the same order. If the
template POTCAR has the same elements in another order,
--species-order potcar (default) reorders the atoms of the POSCAR,
and --species-order poscar writes a reordered POTCAR in out-dir (the
template is not touched).

Symmetry: VASP symmetrises forces and stress with the symmetry of the
input, so a relaxation never lowers the space group. To let a
distortion relax freely, use --no-symmetry (ISYM = 0).

Output in out-dir:
    POSCAR, KPOINTS, INCAR   VASP input
    relax_info.txt           what was done and with which settings
    (+ template files: POTCAR, job script...)
"""

import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from ase.io import read, write

from ssim import structures, vasp_io


# Tags set by this script, removed from the template INCAR so that
# VASP does not see them twice
RELAX_TAGS = {"IBRION", "NSW", "ISIF", "EDIFF", "EDIFFG", "POTIM",
              "NFREE", "PSTRESS", "LEPSILON", "LCALCEPS", "ISTART",
              "ICHARG"}

ISIF_MEANING = {
    2: "positions only (cell fixed)",
    3: "positions, cell shape and volume",
    4: "positions and cell shape (volume fixed)",
    6: "cell shape and volume (positions fixed)",
    7: "volume only",
    8: "positions and volume (shape fixed)",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Write the VASP input of a relaxation."
    )
    parser.add_argument("structure", type=Path,
                        help="Structure to relax (POSCAR, CONTCAR, cif...)")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Output folder")
    parser.add_argument("--cell", default="standard",
                        choices=["standard", "conventional", "vaspkit",
                                 "niggli"],
                        help="Cell to relax (default standard primitive)")
    parser.add_argument("--keep-cell", action="store_true",
                        help="Relax the cell as read, without "
                             "standardising it")
    parser.add_argument("--symprec", type=float, default=1e-5)
    parser.add_argument("--species-order", default="potcar",
                        choices=["potcar", "poscar"],
                        help="If POTCAR and POSCAR list the species in a "
                             "different order: 'potcar' reorders the "
                             "atoms of the POSCAR (default), 'poscar' "
                             "writes a reordered POTCAR in out-dir")

    kpoints = parser.add_mutually_exclusive_group(required=True)
    kpoints.add_argument("--kpoints", type=int, nargs=3,
                         metavar=("K1", "K2", "K3"),
                         help="Gamma-centred mesh, for the cell written")
    kpoints.add_argument("--kpoints-length", type=float, metavar="R_K",
                         help="Length rule N_i = round(R_k / d_i), e.g. "
                              "30. Gives the same density in any cell "
                              "of the same compound")

    parser.add_argument("--incar", type=Path, default=None,
                        help="INCAR whose functional, ENCUT, vdW... are "
                             "kept (default: template-dir/INCAR)")
    parser.add_argument("--template-dir", type=Path, default=None,
                        help="Folder with POTCAR, job script... copied "
                             "into out-dir")
    parser.add_argument("--encut", type=float, default=None,
                        help="ENCUT in eV, overrides the one of the INCAR")
    parser.add_argument("--isif", type=int, default=3,
                        choices=sorted(ISIF_MEANING),
                        help="Degrees of freedom (default 3: positions "
                             "and cell)")
    parser.add_argument("--ibrion", type=int, default=2, choices=[1, 2, 3],
                        help="1 quasi-Newton (close to the minimum), "
                             "2 conjugate gradient (default), 3 damped MD")
    parser.add_argument("--potim", type=float, default=None,
                        help="Step size, needed for IBRION 1 and 3 "
                             "(default: VASP's 0.5)")
    parser.add_argument("--nsw", type=int, default=500,
                        help="Maximum ionic steps (default 500)")
    parser.add_argument("--ediff", type=float, default=1e-8,
                        help="Electronic convergence in eV (default 1e-7)")
    parser.add_argument("--ediffg", type=float, default=-0.005,
                        help="Ionic convergence. Negative: max force in "
                             "eV/Å (default -1e-3, tight enough for "
                             "phonons)")
    parser.add_argument("--pstress", type=float, default=None,
                        help="External pressure in kB (10 kB = 1 GPa)")
    parser.add_argument("--no-symmetry", action="store_true",
                        help="ISYM = 0, so the space group can go down")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite out-dir if it is not empty")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the summary and the INCAR, write "
                             "nothing")
    parser.add_argument("--rattle", choices=["atoms", "cell", "both"],
                        default=None,
                        help="Break the symmetry before relaxing: random "
                             "atomic displacements, random cell strain, "
                             "or both")
    parser.add_argument("--rattle-stdev", type=float, default=0.03,
                        help="Std. dev. of the atomic displacements in Å "
                             "(default 0.03)")
    parser.add_argument("--rattle-strain", type=float, default=0.005,
                        help="Largest cell strain component (default "
                             "0.005 = 0.5 %%)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed of the rattle (default 0)")
    return parser.parse_args()


def _potcar_enmax(potcar):
    """Return the largest ENMAX (eV) of a POTCAR."""
    values = []
    for line in Path(potcar).read_text().splitlines():
        # e.g. "   ENMAX  =  241.474; ENMIN  =  181.105 eV"
        if "ENMAX" in line:
            values.append(float(line.split("=")[1].split(";")[0]))
    return max(values)


def potcar_blocks(potcar):
    """
    Return [(element, text), ...], one entry per dataset of a POTCAR,
    in file order. Each dataset ends with an "End of Dataset" line.
    """
    blocks, current = [], []
    for line in Path(potcar).read_text().splitlines(keepends=True):
        current.append(line)
        if "End of Dataset" in line:
            # First line e.g. "  PAW_PBE Sn_d 06Sep2000" -> "Sn"
            label = current[0].split()[1]
            element = re.match(r"[A-Z][a-z]?", label).group()
            blocks.append((element, "".join(current)))
            current = []
    return blocks


def sort_by_species(atoms, order):
    """
    Return a copy of atoms with the species grouped in the given order.
    The order of atoms within one species is kept.
    """
    rank = {s: i for i, s in enumerate(order)}
    symbols = atoms.get_chemical_symbols()
    index = sorted(range(len(atoms)), key=lambda i: rank[symbols[i]])
    return atoms[index]


def apply_rattle(atoms, args):
    """
    Rattle atoms as asked by --rattle (atoms, cell or both).

    Returns the rattled atoms and a one-line note for relax_info.txt.
    """
    if args.rattle is None:
        return atoms, "none"
    
    stdev = args.rattle_stdev if args.rattle in ("atoms", "both") else 0.0
    strain = args.rattle_strain if args.rattle in ("cell", "both") else 0.0

    before = structures.space_group(atoms, symprec=args.symprec)
    rattled = structures.rattle(atoms, stdev_ang=stdev, max_strain=strain,
                                seed=args.seed)
    
    after = structures.space_group(rattled, symprec=args.symprec)

    note = (f"{args.rattle} (stdev = {stdev:g} Å, max strain = {strain:g}, "
            f"seed = {args.seed}), {before[0]} ({before[1]}) -> "
            f"{after[0]} ({after[1]})")
    
    return rattled, note


def relax_incar(base_text, args):
    """
    Return the INCAR of the relaxation.

    Keeps every tag of base_text except RELAX_TAGS (and ENCUT or ISYM
    when the options set them) and appends the relaxation settings.
    """
    drop = set(RELAX_TAGS)
    if args.encut is not None:
        drop.add("ENCUT")
    if args.no_symmetry:
        drop.add("ISYM")

    lines = []
    if base_text:
        lines += ["# From the template INCAR"]
        lines += vasp_io.incar_statements(base_text, drop)
        lines += [""]
    else:
        lines += [
            "# Minimal INCAR (no template given): PBE, PAW",
            "PREC = Accurate",
            "LREAL = .FALSE.",
            "ISMEAR = 0",
            "SIGMA = 0.05",
            "LWAVE = .FALSE.",
            "LCHARG = .FALSE.",
            "",
        ]
    if args.encut is not None:
        lines += [f"ENCUT = {args.encut:g}", ""]

    lines += [
        "# Relaxation",
        f"IBRION = {args.ibrion}",
        f"ISIF = {args.isif}           # {ISIF_MEANING[args.isif]}",
        f"NSW = {args.nsw}",
        f"EDIFF = {args.ediff:.0E}",
        f"EDIFFG = {args.ediffg:.0E}",
    ]
    if args.potim is not None:
        lines.append(f"POTIM = {args.potim:g}")
    if args.pstress is not None:
        lines.append(f"PSTRESS = {args.pstress:g}    # kB")
    if args.no_symmetry:
        lines += ["", "# No symmetrisation, the space group can go down",
                  "ISYM = 0"]
    return "\n".join(lines) + "\n"


def encut_warning(incar_text, potcar, isif):
    """
    Return a warning if ENCUT is below 1.3 ENMAX in a run that changes
    the volume, otherwise an empty string.

    The plane-wave basis is fixed at the start, so when the volume
    changes the basis is incomplete (Pulay stress) and the cell comes
    out too small. 1.3 ENMAX keeps that error small.
    """
    if isif in (2, 4) or potcar is None or not potcar.exists():
        return ""
    encut = None
    for statement in vasp_io.incar_statements(incar_text):
        tag, value = statement.split("=", 1)
        if tag.strip().upper() == "ENCUT":
            encut = float(value.split()[0])
    enmax = _potcar_enmax(potcar)
    if encut is None:
        return (f"WARNING: no ENCUT, VASP will use ENMAX = {enmax:.0f} eV. "
                f"Use about 1.3 ENMAX = {1.3 * enmax:.0f} eV when the "
                "volume relaxes")
    if encut < 1.3 * enmax:
        return (f"WARNING: ENCUT = {encut:.0f} eV < 1.3 ENMAX = "
                f"{1.3 * enmax:.0f} eV, the volume will be affected by "
                "Pulay stress")
    return ""


def info_text(args, atoms, kpoints, cell_note, rattle_note, order_note,
              incar, warnings):
    """Return a plain-text summary of the relaxation setup."""
    symbol, number = structures.space_group(atoms, symprec=args.symprec)
    lattice = structures.lattice_parameters(atoms)
    spacings = structures.interplanar_spacings(atoms)
    k_length = kpoints * spacings
    k_spacing = 2 * np.pi / k_length
    species = list(dict.fromkeys(atoms.get_chemical_symbols()))
    counts = [atoms.get_chemical_symbols().count(s) for s in species]

    lines = [
        "=" * 52,
        "Relaxation setup (VASP)",
        "=" * 52,
        f"Created:          {datetime.now():%Y-%m-%d %H:%M}",
        f"Command:          python {' '.join(sys.argv)}",
        f"Input file:       {args.structure.resolve()}",
        f"Cell:             {cell_note}",
        f"Rattle:           {rattle_note}",
        "",
        f"Formula:          "
        + "".join(f"{s}{c}" for s, c in zip(species, counts))
        + f" ({structures.n_formula_units(atoms)} formula units)",
        f"Atoms:            {len(atoms)}",
        f"Space group:      {symbol} ({number}), symprec = {args.symprec}",
        f"a, b, c (Å):      {lattice['a']:.4f}, {lattice['b']:.4f}, "
        f"{lattice['c']:.4f}",
        f"angles (deg):     {lattice['alpha']:.3f}, {lattice['beta']:.3f}, "
        f"{lattice['gamma']:.3f}",
        f"Volume (Å^3):     {lattice['volume']:.4f}",
        f"POSCAR species:   {' '.join(species)}"
        "  <- POTCAR must follow this order",
        f"Species order:    {order_note}",
        "",
        f"k-points (Gamma): {[int(k) for k in kpoints]}",
        f"Length rule R_k:  {args.kpoints_length or 'not used'}",
        "N_i * d_i (Å):    " + ", ".join(f"{v:.1f}" for v in k_length)
        + "  <- effective R_k per axis",
        "dk (1/Å):         " + ", ".join(f"{v:.3f}" for v in k_spacing)
        + "  <- 2 pi / (N_i d_i), as VASP KSPACING",
        f"k-points x atoms: {int(np.prod(kpoints)) * len(atoms)} (KPPRA)",
        "",
        f"Relaxes:          {ISIF_MEANING[args.isif]} (ISIF = {args.isif})",
        f"Symmetry:         "
        + ("off (ISYM = 0)" if args.no_symmetry
           else f"kept, the result stays in {symbol} or higher"),
        f"Template dir:     "
        f"{args.template_dir.resolve() if args.template_dir else 'none'}",
    ]
    lines += [""] + [w for w in warnings if w]
    lines += ["", "--- INCAR ---", incar]
    return "\n".join(lines)


def main():
    args = parse_args()
    atoms = read(args.structure)
    n_read = len(atoms)
    if args.keep_cell:
        cell_note = "as read"
    elif args.cell == "conventional":
        atoms = structures.standard_cells(atoms, args.symprec)[0]
        cell_note = f"standard conventional ({n_read} -> {len(atoms)} atoms)"
    else:
        atoms = structures.primitive_cell(atoms, args.cell, args.symprec)
        cell_note = (f"{args.cell} primitive ({n_read} -> {len(atoms)} "
                     "atoms)")

    # After choosing the cell, so the standardisation cannot undo it
    atoms, rattle_note = apply_rattle(atoms, args)

    if args.kpoints is not None:
        kpoints = np.array(args.kpoints)
    else:
        kpoints = vasp_io.kpoint_mesh(atoms, args.kpoints_length)

    incar_file = args.incar
    if incar_file is None and args.template_dir is not None:
        if (args.template_dir / "INCAR").exists():
            incar_file = args.template_dir / "INCAR"
    if incar_file is None and args.encut is None:
        sys.exit("No INCAR to start from: give --incar, an INCAR in "
                 "--template-dir, or at least --encut.")
    base_text = incar_file.read_text() if incar_file else ""
    incar = relax_incar(base_text, args)

    warnings = []
    potcar = None
    potcar_text = None     # reordered POTCAR to write, if any
    order_note = "POSCAR order kept"
    if args.template_dir is not None:
        potcar = args.template_dir / "POTCAR"
    if potcar is not None and potcar.exists():
        species = list(dict.fromkeys(atoms.get_chemical_symbols()))
        blocks = potcar_blocks(potcar)
        potcar_species = [element for element, _ in blocks]
        if sorted(potcar_species) != sorted(species):
            sys.exit(f"POTCAR species {potcar_species} and POSCAR species "
                     f"{species} are not the same elements, reordering "
                     "cannot fix it.")
        if potcar_species == species:
            order_note = "POSCAR and POTCAR already in the same order"
        elif args.species_order == "potcar":
            atoms = sort_by_species(atoms, potcar_species)
            order_note = (f"POSCAR reordered {species} -> "
                          f"{potcar_species} to follow the POTCAR")
        else:
            text_of = dict(blocks)
            potcar_text = "".join(text_of[s] for s in species)
            order_note = (f"POTCAR reordered {potcar_species} -> "
                          f"{species} to follow the POSCAR")
    else:
        warnings.append("Note: no POTCAR in --template-dir, add it by "
                        "hand in the species order above")
    warnings.append(encut_warning(incar, potcar, args.isif))
    if args.rattle is not None and not args.no_symmetry:
        # VASP would keep whatever symmetry the rattle left, e.g. the
        # inversion centre with --rattle cell
        warnings.append("WARNING: --rattle without --no-symmetry, VASP "
                        "keeps the symmetry left after the rattle")
    if args.ibrion in (1, 3) and args.potim is None:
        warnings.append(f"Note: IBRION = {args.ibrion} without POTIM, "
                        "VASP uses 0.5")

    text = info_text(args, atoms, kpoints, cell_note, rattle_note,
                     order_note, incar, warnings)
    if args.dry_run:
        print(text)
        return

    out_dir = args.out_dir
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        sys.exit(f"{out_dir} is not empty (use --force to overwrite it)")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    if args.template_dir is not None:
        for f in args.template_dir.iterdir():
            if f.is_file() and f.name not in ("INCAR", "POSCAR", "KPOINTS"):
                shutil.copy(f, out_dir / f.name)
    if potcar_text is not None:
        # Replaces the copy of the template POTCAR
        (out_dir / "POTCAR").write_text(potcar_text)

    write(out_dir / "POSCAR", atoms, format="vasp", direct=True)
    k1, k2, k3 = kpoints
    (out_dir / "KPOINTS").write_text(
        f"Automatic mesh\n0\nGamma\n{k1} {k2} {k3}\n0 0 0\n")
    (out_dir / "INCAR").write_text(incar)
    (out_dir / "relax_info.txt").write_text(text)
    print(f"Wrote relaxation input for {len(atoms)} atoms in {out_dir}")
    for w in warnings:
        if w:
            print(w)


if __name__ == "__main__":
    main()