"""
Prepare the VASP run that gives the Born effective charges and the
dielectric tensor for the non-analytical correction (NAC, LO-TO
splitting) of a phonon calculation.

The run is done on the phonopy primitive cell taken straight from the
phonopy_disp.yaml written by prepare_phonons.py, never from a primitive
cell built again from the CONTCAR. Born charges are Cartesian tensors,
so the cell must have exactly the same lattice vectors (same
orientation) and atom order as phonon.primitive. A re-standardised cell
can be rotated, and the NAC would be wrong without any error.

Example:
    python scripts/prepare_nac.py to_run/phonons/cmcm/phonons_4x2x2 \
        --incar templates/vasp_phonons/INCAR \
        --template-dir templates/vasp_nac --kpoints-length 40

By default the primitive cell is the one stored in phonopy_disp.yaml.
--primitive-matrix P uses the unit cell of the phonon run instead
(POSCAR_unitcell), e.g. for runs made with --cell niggli and phonopy's
"auto" matrix that are post-processed with primitive_matrix="P".

After the run, make the BORN file with the phonopy object loaded with
the SAME primitive matrix (write_born stops if the cells differ):
    phonon = phonopy.load(".../phonopy_disp.yaml")          # default
    phonon = phonopy.load(".../phonopy_disp.yaml",
                          primitive_matrix="P")             # with P
    vasp_io.write_born(phonon, ".../nac/vasprun.xml", ".../BORN")
    phonons.set_nac(phonon, ".../BORN")

Output in out-dir (default: <phonon-dir>/nac):
    POSCAR, KPOINTS, INCAR   DFPT input
    nac_info.txt             what was done and with which settings
    (+ template files: POTCAR, job script...)
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import phonopy
from phonopy.interface.calculator import write_crystal_structure

from ssim import structures, vasp_io


# Tags removed from the template INCAR: relaxation and phonon settings,
# and band parallelisation, which VASP's linear response does not support
DROP_TAGS = {"IBRION", "NSW", "ISIF", "EDIFFG", "POTIM", "NFREE",
             "NCORE", "NPAR", "LEPSILON", "LCALCEPS", "LRPA", "EFIELD_PEAD",
             "EDIFF", "LREAL", "ISMEAR", "SIGMA", "PREC", "LWAVE", "LCHARG"}

DFPT_TAGS = {
    "lepsilon": [
        "# Linear response to an electric field (DFPT)",
        "LEPSILON = .TRUE.",
        "LRPA = .FALSE.        # include local fields in DFT (eps_inf)",
    ],
    "lcalceps": [
        "# Finite electric field (use with hybrids, meta-GGA, or if",
        "# LEPSILON is not supported for your functional)",
        "LCALCEPS = .TRUE.",
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Write the VASP DFPT run for the NAC BORN file."
    )
    parser.add_argument("phonon_dir", type=Path,
                        help="Folder with the phonopy_disp.yaml of the "
                             "phonon calculation")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output folder (default: phonon_dir/nac)")
    parser.add_argument("--incar", type=Path, required=True,
                        help="INCAR of the phonon run. Its functional, "
                             "ENCUT, vdW... are kept; the DFPT tags are "
                             "set on top")
    parser.add_argument("--primitive-matrix", choices=["stored", "P"],
                        default="stored",
                        help="Primitive cell for the DFPT run: the one "
                             "stored in phonopy_disp.yaml (default), or P "
                             "for the unit cell of the phonon run. Load "
                             "phonopy with the same choice afterwards")
    parser.add_argument("--method", choices=["lepsilon", "lcalceps"],
                        default="lepsilon",
                        help="LEPSILON (DFPT, default) or LCALCEPS "
                             "(finite field)")
    kpoints = parser.add_mutually_exclusive_group(required=True)
    kpoints.add_argument("--kpoints", type=int, nargs=3,
                         metavar=("K1", "K2", "K3"),
                         help="Mesh for the primitive cell")
    kpoints.add_argument("--kpoints-length", type=float, metavar="R_K",
                         help="Length rule N_i = round(R_k / d_i). Born "
                              "charges converge slower with k than "
                              "forces: use a denser mesh than for the "
                              "relaxation, e.g. 40")
    parser.add_argument("--template-dir", type=Path, default=None,
                        help="Folder with POTCAR, job script... copied "
                             "into out-dir (an INCAR there is ignored)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite out-dir if it is not empty")
    return parser.parse_args()


def dfpt_incar(template_text, method):
    """
    Return an INCAR for the DFPT run from the INCAR of the phonon run.

    Keeps every tag except those in DROP_TAGS (relaxation, smearing,
    accuracy, parallelisation) and appends the DFPT settings. Tags
    separated by ';' on one line are handled one by one.
    """
    kept = []
    for line in template_text.splitlines():
        content = line.split("#")[0].split("!")[0]
        for statement in content.split(";"):
            if "=" not in statement:
                continue
            tag = statement.split("=")[0].strip().upper()
            if tag not in DROP_TAGS:
                kept.append(statement.strip())

    lines = ["# From the phonon INCAR"] + kept + [
        "",
        "# Single point, no ionic steps",
        "IBRION = -1",
        "NSW = 0",
        "",
        "# Tight SCF: Born charges are derivatives, noise shows up first",
        "PREC = Accurate",
        "EDIFF = 1E-8",
        "LREAL = .FALSE.",
        "",
        "# The response of an insulator: no metallic smearing",
        "ISMEAR = 0",
        "SIGMA = 0.1",
        "LWAVE = .FALSE.",
        "LCHARG = .FALSE.",
        "",
    ] + DFPT_TAGS[method]
    return "\n".join(lines) + "\n"


def info_text(args, phonon, primitive, kpoints):
    """Return a plain-text summary of the NAC setup."""
    symbol, number = structures.space_group(primitive)
    k_length = kpoints * structures.interplanar_spacings(primitive)
    lattice = np.array(phonon.primitive.cell)
    lines = [
        "=" * 52,
        "NAC setup (Born charges + eps_inf, VASP)",
        "=" * 52,
        f"Created:          {datetime.now():%Y-%m-%d %H:%M}",
        f"Command:          python {' '.join(sys.argv)}",
        f"phonopy version:  {phonopy.__version__}",
        f"Phonon folder:    {args.phonon_dir.resolve()}",
        f"Method:           {args.method.upper()}",
        "",
        "Cell: phonon.primitive from phonopy_disp.yaml, written as is",
        f"Atoms:            {len(primitive)}",
        f"Space group:      {symbol} ({number})",
        f"Primitive matrix: "
        f"{np.round(phonon.primitive_matrix, 5).tolist()}",
        "Lattice (Å), must match the vasprun.xml exactly:",
    ] + [f"  {row[0]:12.6f} {row[1]:12.6f} {row[2]:12.6f}"
         for row in lattice] + [
        f"POSCAR species:   {' '.join(dict.fromkeys(primitive.symbols))}"
        "  <- POTCAR must follow this order",
        "",
        f"k-points (Gamma): {[int(k) for k in kpoints]}",
        f"N_i * d_i (Å):    "
        + ", ".join(f"{v:.1f}" for v in k_length),
        "",
        f"Primitive cell:   {args.primitive_matrix} "
        "(load phonopy with the same choice)",
        "Next: vasp_io.write_born(phonon, 'vasprun.xml', 'BORN')",
        "",
    ]
    return "\n".join(lines)


def main():
    args = parse_args()
    # None keeps the matrix stored in the yaml
    matrix = "P" if args.primitive_matrix == "P" else None
    phonon = phonopy.load(args.phonon_dir / "phonopy_disp.yaml",
                          primitive_matrix=matrix,
                          produce_fc=False)
    primitive = structures.from_phonopy_to_ase(phonon.primitive)
    out_dir = args.out_dir or args.phonon_dir / "nac"

    if args.kpoints is not None:
        kpoints = np.array(args.kpoints)
    else:
        kpoints = vasp_io.kpoint_mesh(primitive, args.kpoints_length)

    incar = dfpt_incar(args.incar.read_text(), args.method)

    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        sys.exit(f"{out_dir} is not empty (use --force to overwrite it)")

    if out_dir.exists():
        shutil.rmtree(out_dir)
        
    out_dir.mkdir(parents=True)

    if args.template_dir is not None:
        for f in args.template_dir.iterdir():
            if f.is_file() and f.name != "INCAR":
                shutil.copy(f, out_dir / f.name)

    # Written by phonopy from phonon.primitive, so the lattice vectors
    # and atom order are exactly the ones write_born will compare to
    write_crystal_structure(out_dir / "POSCAR", phonon.primitive,
                            interface_mode="vasp")
    k1, k2, k3 = kpoints
    (out_dir / "KPOINTS").write_text(
        f"Automatic mesh\n0\nGamma\n{k1} {k2} {k3}\n0 0 0\n")
    (out_dir / "INCAR").write_text(incar)
    (out_dir / "nac_info.txt").write_text(
        info_text(args, phonon, primitive, kpoints))
    print(f"Wrote DFPT input for {len(primitive)} atoms in {out_dir}")


if __name__ == "__main__":
    main()