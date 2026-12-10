"""Structure conversion, symmetry and high-symmetry paths."""

import numpy as np
import seekpath
import spglib
from ase import Atoms
from phonopy.structure.atoms import PhonopyAtoms


GREEK = {
    "GAMMA": r"\Gamma",
    "DELTA": r"\Delta",
    "LAMBDA": r"\Lambda",
    "SIGMA": r"\Sigma",
}

def from_spglib_to_ase(cell: tuple) -> Atoms:
    """Convert a spglib cell object to a periodic ASE atoms object."""
    return Atoms(
        numbers=cell[2],
        scaled_positions=cell[1],
        cell=cell[0],
        pbc=True,
    )


def from_phonopy_to_ase(cell: PhonopyAtoms) -> Atoms:
    """Convert a PhonopyAtoms object to a periodic ASE Atoms object."""
    return Atoms(
        symbols=cell.symbols,
        masses=cell.masses,  
        cell=cell.cell,
        scaled_positions=cell.scaled_positions,
        pbc=True,
    )


def from_ase_to_phonopy(atoms: Atoms) -> PhonopyAtoms:
    """Convert an ASE Atoms object to a PhonopyAtoms object."""
    return PhonopyAtoms(
        symbols=atoms.get_chemical_symbols(),
        masses=atoms.get_masses(),  
        cell=atoms.cell[:],
        scaled_positions=atoms.get_scaled_positions(),
    )


def spglib_cell(atoms):
    """
    Return the (lattice, scaled_positions, numbers) tuple used by spglib
    and seekpath.

    Works with both ASE Atoms and PhonopyAtoms.
    """
    if isinstance(atoms, PhonopyAtoms):
        return (atoms.cell, atoms.scaled_positions, atoms.numbers)
    return (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)

def standard_cells(atoms, symprec=1e-5):
    """
    Return the conventional and primitive cells of `atoms` as ASE Atoms.

    Uses spglib with no_idealize=True, so the relaxed lattice lengths and
    angles are kept as they are (only the basis is changed).
    """
    cell = (atoms.get_cell()[:], atoms.get_scaled_positions(), atoms.get_atomic_numbers())
    cells = []
    for to_primitive in (False, True):
        lattice, positions, numbers = spglib.standardize_cell(
            cell, to_primitive=to_primitive, no_idealize=True, symprec=symprec
        )
        cells.append(
            Atoms(numbers=numbers, cell=lattice, scaled_positions=positions, pbc=True)
        )
    conventional, primitive = cells
    return conventional, primitive

def space_group(atoms, symprec=1e-3):
    """
    Return the space group symbol and number, e.g. ("Cmcm", 63).

    Works with both ASE Atoms and PhonopyAtoms.
    """
    dataset = spglib.get_symmetry_dataset(spglib_cell(atoms), symprec=symprec)
    return dataset.international, dataset.number


def lattice_parameters(atoms):
    """
    Return the lattice parameters of an ASE Atoms object.

    Returns
    -------
    dict with keys a, b, c (Å), alpha, beta, gamma (deg) and volume (Å^3).
    """
    a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
    return {
        "a": a,
        "b": b,
        "c": c,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "volume": atoms.get_volume(),
    }


def n_formula_units(atoms):
    """
    Return the number of formula units in an ASE Atoms object.

    It is the greatest common divisor of the species counts, e.g.
    Sn8Sb4S8I12 -> 4 (formula unit Sn2SbS2I3).
    """
    counts = np.unique(atoms.get_chemical_symbols(), return_counts=True)[1]
    return int(np.gcd.reduce(counts))


def interplanar_spacings(atoms):
    """
    Return the interplanar spacings d_i (Å) of the cell.

    d_i is the distance between the lattice planes spanned by the other
    two vectors, i.e. d_i = 1 / |b_i| with b_i the reciprocal vectors
    without the 2 pi factor. For an orthogonal cell d_i = |a_i|.

    Works with both ASE Atoms and PhonopyAtoms.
    """
    lattice = np.asarray(atoms.cell)
    # A . B^T = I  =>  B = (A^-1)^T
    reciprocal = np.linalg.inv(lattice).T
    return 1 / np.linalg.norm(reciprocal, axis=1)


def get_seekpath(atoms, symprec=1e-3):
    """
    Run seekpath on the cell as given (no standardisation).

    Using the original cell keeps the q-point coordinates consistent with
    the phonopy primitive cell.

    Returns the seekpath dictionary: "point_coords" maps each label to
    its reduced coordinates and "path" lists the recommended segments.
    """
    return seekpath.get_path_orig_cell(spglib_cell(atoms), symprec=symprec)


def band_path(seekpath_result, path=None):
    """
    Return the q-point coordinates and labels of a band path.

    Parameters
    ----------
    seekpath_result : dict
        Output of get_seekpath().
    path : None, list of str, or list of lists of str
        - None: seekpath's recommended path.
        - ["GAMMA", "S", "R", "GAMMA"]: one continuous path.
        - [["GAMMA", "X", "S"], ["Y", "Z"]]: jump between sublists.

    Returns
    -------
    coords : list of lists of reduced q-points, ready for phonopy's
        get_band_qpoints_and_path_connections().
    labels : the labels with the same nesting as coords.
    """
    if path is None:
        path = _join_segments(seekpath_result["path"])
    elif isinstance(path[0], str):
        path = [path]

    point_coords = seekpath_result["point_coords"]
    coords = [[point_coords[label] for label in branch] for branch in path]
    return coords, path


def _join_segments(segments):
    """
    Join seekpath segments into continuous branches.

    Seekpath gives pairs like [(G, X), (X, U), (K, G)]; the jump U -> K is
    not marked, so we start a new branch when a segment does not continue
    the previous one: [[G, X, U], [K, G]].
    """
    branches = []
    for start, end in segments:
        if branches and branches[-1][-1] == start:
            branches[-1].append(end)
        else:
            branches.append([start, end])
    return branches


def format_label(label):
    """
    Convert a seekpath label to LaTeX for plots.

    Examples: "GAMMA" -> "$\\Gamma$", "X_1" -> "$\\mathrm{X}_{1}$",
    "SIGMA_0" -> "$\\Sigma_{0}$".
    """
    name, _, sub = label.partition("_")
    name = GREEK.get(name, rf"\mathrm{{{name}}}")
    if sub:
        return rf"${name}_{{{sub}}}$"
    return rf"${name}$"
