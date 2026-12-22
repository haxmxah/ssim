"""Phonopy setup and forces, from VASP or from any ASE calculator (MACE)."""

from pathlib import Path

import numpy as np
import pandas as pd
from phonopy import Phonopy
from phonopy.file_IO import parse_BORN
from phonopy.interface.vasp import parse_set_of_forces
from phonopy.phonon.band_structure import (
    get_band_qpoints_and_path_connections,
)
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms

from ssim.structures import (
    band_path,
    get_seekpath,
    interplanar_spacings,
    from_phonopy_to_ase,
    from_ase_to_phonopy,
)


def build(
    atoms,
    supercell_matrix,
    primitive_matrix="auto",
    distance=0.01,
    is_plusminus="auto",
):
    """
    Create a Phonopy object and generate the displaced supercells.

    Parameters
    ----------
    atoms : ASE Atoms or PhonopyAtoms
        Unit cell.
    supercell_matrix : list of 3 ints or 3x3 matrix
        [4, 2, 2] is the same as np.diag([4, 2, 2]).
    primitive_matrix : "auto", None or 3x3 matrix
        Passed to phonopy as is.
    distance : float
        Displacement amplitude in Å.
    is_plusminus : "auto" or bool
        Displace in both directions (+/-). "auto" lets phonopy decide
        from symmetry.
    """
    if not isinstance(atoms, PhonopyAtoms):
        atoms = from_ase_to_phonopy(atoms)

    supercell_matrix = np.array(supercell_matrix)
    if supercell_matrix.shape == (3,):
        supercell_matrix = np.diag(supercell_matrix)

    phonon = Phonopy(
        atoms,
        supercell_matrix=supercell_matrix,
        primitive_matrix=primitive_matrix,
    )
    phonon.generate_displacements(distance=distance, is_plusminus=is_plusminus)
    return phonon


def compute_forces(phonon, calc, verbose=True):
    """
    Compute the forces of every displaced supercell with an ASE calculator.

    Parameters
    ----------
    phonon : Phonopy
        With displacements already generated.
    calc : ASE calculator
        e.g. a MACE calculator.

    Returns
    -------
    forces : np.ndarray, shape (n_displacements, n_atoms_supercell, 3)
        Forces in eV/Å.
    """
    supercells = phonon.supercells_with_displacements
    forces = []
    for i, supercell in enumerate(supercells, start=1):
        atoms = from_phonopy_to_ase(supercell)
        atoms.calc = calc
        forces.append(atoms.get_forces())
        if verbose:
            print(f"Displacement {i}/{len(supercells)}", flush=True)
    return np.array(forces)


def read_vasp_forces(phonon, run_dir):
    """
    Read the forces from run_dir/disp-XXX/vasprun.xml.

    The folders are expected to be named disp-001, disp-002, ... in the
    same order as phonon.supercells_with_displacements (as written by
    ssim.vasp_io.write_displacements or phonopy -d).

    Returns
    -------
    forces : np.ndarray, shape (n_displacements, n_atoms_supercell, 3)
        Forces in eV/Å.
    """
    run_dir = Path(run_dir)
    n_disp = len(phonon.supercells_with_displacements)
    n_atoms = len(phonon.supercell)

    # Build the expected names instead of globbing, so a missing or extra
    # folder is caught instead of silently shifting the order.
    files = [
        run_dir / f"disp-{i:03d}" / "vasprun.xml" for i in range(1, n_disp + 1)
    ]
    missing = [f for f in files if not f.exists()]
    if missing:
        names = "\n".join(f"  {f}" for f in missing)
        raise FileNotFoundError(
            f"{len(missing)} of {n_disp} vasprun.xml files missing:\n{names}"
        )

    data = parse_set_of_forces(n_atoms, files, verbose=False)
    forces = np.array(data["forces"], dtype=float)

    if forces.shape != (n_disp, n_atoms, 3):
        raise RuntimeError(
            f"Forces have shape {forces.shape}, "
            f"expected {(n_disp, n_atoms, 3)}"
        )
    return forces


def set_force_constants(phonon, forces, symmetrize_level=1):
    """
    Attach the forces to phonon and compute the force constants.

    symmetrize_level is the number of times phonopy applies its
    translational/permutation symmetrization, which removes small
    numerical drift in the acoustic modes at Gamma. Use 0 to skip it.
    """
    phonon.forces = forces
    phonon.produce_force_constants()
    if symmetrize_level > 0:
        phonon.symmetrize_force_constants(level=symmetrize_level)


def set_nac(phonon, born_file):
    """
    Add the non-analytical term correction (LO-TO splitting) from a BORN
    file, e.g. made with: phonopy-vasp-born vasprun.xml > BORN
    """
    nac_params = parse_BORN(phonon.primitive, filename=born_file)

    # A BORN file starting with "default" gives no factor; the BORN data
    # come from VASP, so use the VASP unit conversion explicitly.
    if nac_params.get("factor") is None:
        units = get_physical_units()
        nac_params["factor"] = units.Hartree * units.Bohr

    phonon.nac_params = nac_params


def suggest_supercell(primitive, min_length_ang, use_spacings=False):
    """
    Return the smallest diagonal supercell of the primitive cell that is
    at least min_length_ang long in every direction.

    Pass the same primitive cell you give to build(), so the supercell
    matrix refers to it.

    Parameters
    ----------
    primitive : ASE Atoms or PhonopyAtoms
    min_length_ang : float
    use_spacings : bool
        False: use the lattice lengths, N_i * |a_i| >= min_length_ang.
        True: use the interplanar spacings, N_i * d_i >= min_length_ang.
        This is the real distance between periodic images across each
        pair of faces, and is smaller than |a_i| for strongly
        non-orthogonal cells.

    Returns
    -------
    np.ndarray of 3 ints, e.g. [2, 2, 1].
    """
    if use_spacings:
        lengths = interplanar_spacings(primitive)
    else:
        lengths = np.linalg.norm(np.asarray(primitive.cell), axis=1)
    return np.ceil(min_length_ang / lengths).astype(int)


def min_supercell(q, max_n=12, tol=1e-4):
    """
    Return the smallest diagonal supercell [N1, N2, N3] in which the
    q-point fits, i.e. q_i * N_i is an integer for every i.

    Returns None when some direction needs more than max_n cells
    (e.g. points with irrational coordinates such as SIGMA_0).
    """
    dims = []
    for q_i in q:
        fits = [
            n for n in range(1, max_n + 1)
            if abs(q_i * n - round(q_i * n)) < tol
        ]
        if not fits:
            return None
        dims.append(fits[0])
    return dims


def qpoint_commensurability(seekpath_result, supercell, max_n=12, tol=1e-4):
    """
    Check which high-symmetry q-points a supercell samples exactly.

    supercell : (3,) diagonal dimensions or (3, 3) integer matrix S
        Row-vector convention: cell_super = S @ cell_primitive.
        The q-points must use the reciprocal basis of cell_primitive.
    max_n : int
        Maximum dimension of the diagonal modulation supercell.
    tol : float
        Absolute tolerance in reduced reciprocal coordinates.

    Returns a DataFrame: label, q, min_supercell, exact.
    Exact q-points are snapped to the commensurate grid; q is not rounded.
    """
    supercell = np.asarray(supercell)
    if supercell.shape == (3,):
        supercell = np.diag(supercell)
    if (supercell.shape != (3, 3)
            or not np.allclose(supercell, np.rint(supercell), atol=tol, rtol=0)):
        raise ValueError("Expected integer supercell dimensions or matrix")
    supercell = np.rint(supercell).astype(int)
    if abs(np.linalg.det(supercell)) < 0.5:
        raise ValueError("Singular supercell matrix")

    rows = []
    for label, q in seekpath_result["point_coords"].items():
        q = np.asarray(q, dtype=float)
        sq = supercell @ q
        exact = bool(np.allclose(sq, np.rint(sq), atol=tol, rtol=0))
        if exact:
            q = np.linalg.solve(supercell, np.rint(sq))
        rows.append({
            "label": label,
            "q": q,
            "min_supercell": min_supercell(q, max_n=max_n, tol=tol),
            "exact": exact,
        })
    return pd.DataFrame(rows, columns=["label", "q", "min_supercell", "exact"])


def supercell_in_primitive_basis(phonon, tol=1e-6):
    """Integer row matrix S with supercell.cell = S @ primitive.cell."""
    primitive = np.asarray(phonon.primitive.cell)
    supercell = np.asarray(phonon.supercell.cell)
    matrix = np.linalg.solve(primitive.T, supercell.T).T
    if not np.allclose(matrix, np.rint(matrix), atol=tol, rtol=0):
        raise ValueError("Supercell is not an integer multiple of primitive cell")
    return np.rint(matrix).astype(int)


def run_bands(phonon, path=None, npoints=101, with_eigenvectors=False):
    """
    Compute the band structure along a high-symmetry path.

    path is passed to ssim.structures.band_path: None for seekpath's
    recommended path, a list of labels, or a list of lists (jumps).

    Returns
    -------
    labels : list of lists of seekpath labels, same nesting as the path.
    """
    result = get_seekpath(phonon.primitive)
    coords, labels = band_path(result, path)
    qpoints, connections = get_band_qpoints_and_path_connections(
        coords, npoints=npoints
    )
    phonon.run_band_structure(
        qpoints,
        path_connections=connections,
        with_eigenvectors=with_eigenvectors,
    )
    return labels


def qpoint_mesh(atoms, dq=0.02):
    """
    Return a q-point mesh with spacing ~dq (1/Å, with the 2 pi factor).

    Pass phonon.primitive, since the mesh is in its reciprocal basis.
    """
    reciprocal = 2 * np.pi * np.linalg.inv(np.asarray(atoms.cell)).T
    lengths = np.linalg.norm(reciprocal, axis=1)
    return np.maximum(1, np.ceil(lengths / dq)).astype(int)


def run_pdos(phonon, mesh):
    """
    Compute the projected DOS on a q-point mesh, e.g. [20, 20, 20].

    The projections need the eigenvectors at every q-point of the full
    mesh (no symmetry reduction), so memory grows quickly: about
    n_qpoints * (3 * n_atoms)^2 * 16 bytes. Use a coarser mesh here than
    for thermal_properties().
    """
    phonon.run_mesh(mesh, with_eigenvectors=True, is_mesh_symmetry=False)
    phonon.run_projected_dos()


def thermal_properties(
    phonon, mesh, t_min=0, t_max=400, t_step=10, per_formula_unit=True
):
    """
    Compute the harmonic thermal properties in eV.

    Phonopy gives kJ/mol and J/K/mol per primitive cell; here they are
    converted to eV (per formula unit, or per primitive cell if
    per_formula_unit is False).

    Returns
    -------
    pd.DataFrame with columns temperature_K, free_energy_eV,
    entropy_eV_K, heat_capacity_eV_K.
    """
    phonon.run_mesh(mesh)
    tp = phonon.run_thermal_properties(
        t_min=t_min, t_max=t_max, t_step=t_step
    )

    ev_to_kjmol = get_physical_units().EvTokJmol
    n_units = phonon.primitive.Z if per_formula_unit else 1

    kjmol_to_ev = 1 / (ev_to_kjmol * n_units)

    return pd.DataFrame({
        "temperature_K": tp.temperatures,
        "free_energy_eV": tp.free_energy * kjmol_to_ev, # J/K/mol -> kJ/K/mol -> eV/K
        "n_units": n_units,
        "entropy_eV_K": tp.entropy / 1000 * kjmol_to_ev,
        "heat_capacity_eV_K": tp.heat_capacity / 1000 * kjmol_to_ev,
    })