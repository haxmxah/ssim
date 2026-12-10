"""Read VASP outputs and write VASP inputs."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read
from ase.units import GPa
from phonopy.interface.calculator import write_crystal_structure
from phonopy.interface.vasp import VasprunxmlExpat, get_born_vasprunxml

from pyxtal.symmetry import Group
import spglib
from ase import Atoms


from ssim.structures import (
    interplanar_spacings,
    lattice_parameters,
    n_formula_units,
    space_group,
    standard_cells
)

def read_relaxation(filename):
    """
    Read every ionic step of a VASP run (OUTCAR or vasprun.xml).

    Energies are energy(sigma -> 0). The pressure has the VASP sign:
    positive means the cell wants to expand.

    Returns
    -------
    pd.DataFrame, one row per ionic step, with columns step, energy_eV,
    energy_per_fu_eV, max_force_eV_ang, pressure_GPa, max_stress_GPa,
    volume_per_fu_ang3, a, b, c (Å).
    """
    frames = read(filename, index=":")
    n_fu = n_formula_units(frames[0])

    rows = []
    for step, atoms in enumerate(frames, start=1):
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        # ASE stress (eV/Å^3) has the opposite sign to VASP's "in kB" line
        stress_gpa = -atoms.get_stress() / GPa
        a, b, c = atoms.cell.lengths()
        rows.append({
            "step": step,
            "energy_eV": energy,
            "energy_per_fu_eV": energy / n_fu,
            "max_force_eV_ang": np.linalg.norm(forces, axis=1).max(),
            "pressure_GPa": stress_gpa[:3].mean(),
            "max_stress_GPa": np.abs(stress_gpa).max(),
            "volume_per_fu_ang3": atoms.get_volume() / n_fu,
            "a": a,
            "b": b,
            "c": c,
        })
    return pd.DataFrame(rows)

def read_final(filename, symprec=1e-3):
    """
    Summarise the last ionic step of a VASP run (OUTCAR or vasprun.xml).

    Returns
    -------
    dict with the formula, number of formula units, energy (eV, per atom
    and per formula unit), max force (eV/Å) and the atom it acts on,
    pressure and max stress component (GPa), lattice parameters,
    initial/final space groups and centrosymmetry, number of ionic steps,
    and whether the relaxation converged.

    relaxation_converged is read from the OUTCAR line "reached required
    accuracy". It is None for vasprun.xml files, and also False for
    static (NSW = 0) runs, where that line is never written.
    """
    filename = Path(filename)
    frames = read(filename, index=":")
    initial_atoms = frames[0]
    atoms = frames[-1]
    n_fu = n_formula_units(atoms)

    energy = atoms.get_potential_energy()
    force_norms = np.linalg.norm(atoms.get_forces(), axis=1)
    stress_gpa = -atoms.get_stress() / GPa

    init_symbol, init_number = space_group(initial_atoms, symprec=symprec)
    final_symbol, final_number = space_group(atoms, symprec=symprec)

    converged = None
    if "OUTCAR" in filename.name:
        converged = "reached required accuracy" in filename.read_text()

    summary = {
        "formula": atoms.get_chemical_formula(empirical=True),
        "n_atoms": len(atoms),
        "n_formula_units": n_fu,
        "energy_eV": energy,
        "energy_per_atom_eV": energy / len(atoms),
        "energy_per_fu_eV": energy / n_fu,
        "max_force_eV_ang": force_norms.max(),
        "max_force_atom": int(force_norms.argmax()),
        "pressure_GPa": stress_gpa[:3].mean(),
        "max_stress_GPa": np.abs(stress_gpa).max(),
        "volume_per_fu_ang3": atoms.get_volume() / n_fu,
        "initial_space_group": f"{init_symbol} ({init_number})",
        "is_initial_centrosymmetric": bool(Group(init_number).inversion),
        "final_space_group": f"{final_symbol} ({final_number})",
        "is_final_centrosymmetric": bool(Group(final_number).inversion),
        "n_ionic_steps": len(frames),
        "relaxation_converged": converged,
    }
    summary.update(lattice_parameters(atoms))

    conventional, primitive = standard_cells(atoms, symprec=symprec)
    for prefix, cell_atoms in (("conv", conventional), ("prim", primitive)):
        summary[f"{prefix}_n_atoms"] = len(cell_atoms)
        summary[f"{prefix}_volume_ang3"] = cell_atoms.get_volume()
        for key, value in lattice_parameters(cell_atoms).items():
            summary[f"{prefix}_{key}"] = value

    return summary



def kpoint_mesh(atoms, length_ang=30):
    """
    Return a k-point mesh for a relaxation from the length rule
    N_i = round(R_k / d_i).

    Same rule as VASP's fully automatic KPOINTS mode, with d_i the
    interplanar spacings.

    Parameters
    ----------
    atoms : ASE Atoms or PhonopyAtoms
    length_ang : float
        R_k in Å.

    Returns
    -------
    np.ndarray of 3 ints, each at least 1.
    """
    spacings = interplanar_spacings(atoms)
    return np.maximum(1, np.rint(length_ang / spacings)).astype(int)


def supercell_kpoints(kpoints_relaxation, supercell):
    """
    Scale the k-point mesh of the relaxation to a diagonal supercell.

    A supercell N times longer along a direction needs N times fewer
    k-points along it for the same sampling density as the relaxation.

    Parameters
    ----------
    kpoints_relaxation : list of 3 ints
        Mesh used for the relaxed cell, e.g. [4, 4, 2].
    supercell : list of 3 ints, e.g. [4, 2, 2]

    Returns
    -------
    np.ndarray of 3 ints, each at least 1.
    """
    kpoints = np.rint(np.array(kpoints_relaxation) / np.array(supercell))
    return np.maximum(1, kpoints).astype(int)


def write_displacements(phonon, out_dir, kpoints, template_dir=None):
    """
    Write one VASP folder per displaced supercell.

    Creates out_dir/disp-001, disp-002, ... each with POSCAR and a
    Gamma-centred KPOINTS, plus out_dir/phonopy_disp.yaml.

    If template_dir is given, every file in it (INCAR, POTCAR, job
    script, ...) is copied into each folder first. POSCAR and KPOINTS
    are then written on top, so they always come from phonopy.

    Note: the POTCAR must list the species in the same order as the
    POSCAR. Check the species line of disp-001/POSCAR once.

    Returns
    -------
    list of Path, the created folders.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    template_files = []
    if template_dir is not None:
        template_files = [
            f for f in Path(template_dir).iterdir() if f.is_file()
        ]

    k1, k2, k3 = kpoints
    kpoints_text = f"Automatic mesh\n0\nGamma\n{k1} {k2} {k3}\n0 0 0\n"

    folders = []
    supercells = phonon.supercells_with_displacements
    for i, supercell in enumerate(supercells, start=1):
        folder = out_dir / f"disp-{i:03d}"
        folder.mkdir(exist_ok=True)

        for f in template_files:
            shutil.copy(f, folder / f.name)

        write_crystal_structure(
            folder / "POSCAR", supercell, interface_mode="vasp"
        )
        (folder / "KPOINTS").write_text(kpoints_text)
        folders.append(folder)

    phonon.save(out_dir / "phonopy_disp.yaml")
    return folders


def write_born(phonon, vasprun, filename="BORN", symprec=1e-5,
               length_tol_ang=1e-4):
    """
    Write the BORN file of a phonopy object from a VASP DFPT run.

    The DFPT run must be done on phonon.primitive itself, as written by
    scripts/prepare_nac.py: same lattice vectors (same Cartesian frame)
    and the same atom order. The Born charges are tensors in Cartesian
    coordinates, so a rotated or re-standardised primitive cell would
    give wrong LO-TO splittings without any error. This is checked
    before writing.

    Parameters
    ----------
    phonon : Phonopy
        For example phonopy.load("phonopy_disp.yaml").
    vasprun : str or Path
        vasprun.xml of the LEPSILON or LCALCEPS run.
    filename : str or Path
        Output BORN file.

    Returns
    -------
    epsilon : np.ndarray (3, 3), electronic dielectric tensor (eps_inf)
    borns : np.ndarray (n_independent, 3, 3), Born charges in units of e
        of the symmetry-independent atoms of phonon.primitive
    """
    # Imported here so the rest of the module does not need these paths

    with open(vasprun, "rb") as f:
        parser = VasprunxmlExpat(f)
        parser.parse()
    dfpt_cell = parser.cell
    primitive = phonon.primitive

    if len(dfpt_cell) != len(primitive):
        raise ValueError(
            f"{vasprun} has {len(dfpt_cell)} atoms, the phonopy primitive "
            f"cell has {len(primitive)}. Run DFPT on phonon.primitive."
        )
    if np.abs(dfpt_cell.cell - primitive.cell).max() > length_tol_ang:
        raise ValueError(
            f"The lattice of {vasprun} is not the phonopy primitive "
            "lattice (different vectors or orientation). Run DFPT on "
            "the POSCAR written by prepare_nac.py."
        )
    if list(dfpt_cell.symbols) != list(primitive.symbols):
        raise ValueError(f"The atom order of {vasprun} differs from the "
                         "phonopy primitive cell.")

    # primitive_matrix=None: the DFPT cell already is the primitive cell
    borns, epsilon, atom_indices = get_born_vasprunxml(
        vasprun, primitive_matrix=None, symmetrize_tensors=True,
        symprec=symprec,
    )

    lines = ["# epsilon and Z* of atoms "
             + " ".join(str(i + 1) for i in atom_indices)]
    lines.append(("%13.8f " * 9) % tuple(epsilon.flatten()))
    for z in borns:
        lines.append(("%13.8f " * 9) % tuple(z.flatten()))
    Path(filename).write_text("\n".join(lines) + "\n")
    return epsilon, borns