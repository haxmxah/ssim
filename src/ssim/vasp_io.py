"""Read VASP outputs and write VASP inputs."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read
from ase.units import GPa
from phonopy.interface.calculator import write_crystal_structure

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

def read_final(path, symprec=1e-3):
    """
    Summarise a VASP run.

    path can be:
    - a run folder: energies, forces, stress, number of ionic steps and
      convergence come from OUTCAR (or vasprun.xml if there is no
      OUTCAR); symmetry and lattice parameters come from POSCAR
      (initial) and CONTCAR (final), which keep full precision. If
      POSCAR or CONTCAR are missing, empty or have other species, the
      first/last frame of the output file is used instead.
    - an output file (OUTCAR, vasprun.xml, OUTCAR_10, ...): everything
      comes from that file. Files next to it are not used, since they
      may belong to other runs.

    OUTCAR positions are rounded to 1e-5 Å, too coarse for a tight
    symprec (use >= 1e-4, ideally 1e-3). initial_structure_source and
    final_structure_source say where each structure came from.

    Note: if the run stopped at NSW without converging, CONTCAR may hold
    the next predicted positions, not exactly the last OUTCAR frame.

    relaxation_converged is read from the OUTCAR line "reached required
    accuracy". It is None for vasprun.xml files, and also False for
    static (NSW = 0) runs, where that line is never written.

    Returns
    -------
    dict with the run name, formula, number of formula units, energy
    (eV, total, per atom and per formula unit), max force (eV/Å) and the
    atom it acts on, pressure and max stress component (GPa), lattice
    parameters, initial/final space groups and centrosymmetry, structure
    sources, number of ionic steps, whether the relaxation converged,
    and the conventional and primitive standard cells.
    """
    path = Path(path)
    run_dir = path if path.is_dir() else path.parent
    output = _output_file(path)

    frames = read(output, index=":")
    atoms = frames[-1]  # energy, forces and stress of the last step
    n_fu = n_formula_units(atoms)

    if path.is_dir():
        initial_struct, initial_source = _structure_or_frame(
            run_dir / "POSCAR", frames[0], f"{output.name} first frame")
        final_struct, final_source = _structure_or_frame(
            run_dir / "CONTCAR", atoms, f"{output.name} last frame")
    else:
        # A single output file: its neighbours may belong to other runs
        initial_struct, initial_source = frames[0], f"{output.name} first frame"
        final_struct, final_source = atoms, f"{output.name} last frame"

    energy = atoms.get_potential_energy()
    force_norms = np.linalg.norm(atoms.get_forces(), axis=1)
    stress_gpa = -atoms.get_stress() / GPa

    init_symbol, init_number = space_group(initial_struct, symprec=symprec)
    final_symbol, final_number = space_group(final_struct, symprec=symprec)

    converged = None
    if "OUTCAR" in output.name:
        converged = "reached required accuracy" in output.read_text()

    summary = {
        "name": path.name,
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
        "volume_per_fu_ang3": final_struct.get_volume() / n_fu,
        "initial_space_group": f"{init_symbol} ({init_number})",
        "is_initial_centrosymmetric": bool(Group(init_number).inversion),
        "final_space_group": f"{final_symbol} ({final_number})",
        "is_final_centrosymmetric": bool(Group(final_number).inversion),
        "initial_structure_source": initial_source,
        "final_structure_source": final_source,
        "n_ionic_steps": len(frames),
        "relaxation_converged": converged,
    }
    summary.update(lattice_parameters(final_struct))

    conventional, primitive = standard_cells(final_struct, symprec=symprec)
    for prefix, cell_atoms in (("conv", conventional), ("prim", primitive)):
        summary[f"{prefix}_n_atoms"] = len(cell_atoms)
        summary[f"{prefix}_volume_ang3"] = cell_atoms.get_volume()
        for key, value in lattice_parameters(cell_atoms).items():
            summary[f"{prefix}_{key}"] = value

    return summary


def _output_file(path):
    """
    Return the VASP output file to read: path itself if it is a file,
    otherwise OUTCAR or vasprun.xml inside the folder path.
    """
    if path.is_file():
        return path
    for name in ("OUTCAR", "vasprun.xml"):
        if (path / name).exists():
            return path / name
    raise FileNotFoundError(f"No OUTCAR or vasprun.xml in {path}")


def _structure_or_frame(structure_file, frame, frame_label):
    """
    Read structure_file (POSCAR/CONTCAR) if it exists, is not empty and
    has the same species, in the same order, as frame. Otherwise return
    frame.

    Returns (atoms, source), source being the file name or frame_label.
    """
    if structure_file.exists() and structure_file.stat().st_size > 0:
        structure = read(structure_file, format="vasp")
        if structure.get_chemical_symbols() == frame.get_chemical_symbols():
            return structure, structure_file.name
    return frame, frame_label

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

def potcar_species(potcar):
    """
    Return the element of each block of a POTCAR, in order.

    The POTCAR must list the species in the same order as the POSCAR,
    and VASP does not check it.
    """
    species = []
    for line in Path(potcar).read_text().splitlines():
        # e.g. "   TITEL  = PAW_PBE Sn_d 06Sep2000"
        if "TITEL" in line:
            species.append(line.split()[3].split("_")[0])
    return species


def incar_statements(incar_text, drop_tags=()):
    """
    Return the "TAG = value" statements of an INCAR, without comments.

    Statements whose tag is in drop_tags (upper case) are left out, so
    that new values can be appended without repeating a tag (VASP would
    silently keep only one of them). Tags separated by ';' on one line
    are handled one by one.

    Returns
    -------
    list of str, e.g. ["ENCUT = 600", "GGA = BO"]
    """
    kept = []
    for line in incar_text.splitlines():
        content = line.split("#")[0].split("!")[0]
        for statement in content.split(";"):
            if "=" not in statement:
                continue
            tag = statement.split("=")[0].strip().upper()
            if tag not in drop_tags:
                kept.append(statement.strip())
    return kept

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
    from phonopy.interface.vasp import VasprunxmlExpat, get_born_vasprunxml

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