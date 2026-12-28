"""Structure conversion, symmetry and high-symmetry paths."""

import numpy as np
import seekpath
import spglib
from ase import Atoms
from ase.build import niggli_reduce
from phonopy.structure.atoms import PhonopyAtoms

from ase_ga.ofp_comparator import OFPComparator
from itertools import combinations

import pandas as pd
from ase import Atoms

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
    Return the standard conventional and primitive cells as ASE Atoms.

    spglib's standard (ITA) basis. The atoms are not moved or rotated:
    only the lattice vectors change, so Cartesian positions and tensors
    (Born charges) stay as in the input. Species keep the input order.

    Sign convention: spglib may return e.g. (-a, b, -c) depending on
    the input. We flip pairs of vectors so that the conventional cell
    points along +x, +y, +z as much as possible. This makes the result
    the same every time (calling it on its own output changes nothing).
    """
    lattice, positions, numbers = spglib.standardize_cell(
        spglib_cell(atoms), to_primitive=False, no_idealize=True,
        symprec=symprec)
    conventional = Atoms(numbers=numbers, cell=lattice,
                         scaled_positions=positions, pbc=True)
    lattice, positions, numbers = spglib.standardize_cell(
        spglib_cell(atoms), to_primitive=True, no_idealize=True,
        symprec=symprec)
    primitive = Atoms(numbers=numbers, cell=lattice,
                      scaled_positions=positions, pbc=True)

    # Same atoms (Cartesian positions kept), only the vectors change
    centring = primitive.cell[:] @ np.linalg.inv(conventional.cell[:])
    lattice = np.diag(_positive_signs(conventional)) @ conventional.cell[:]
    conventional.set_cell(lattice, scale_atoms=False)
    primitive.set_cell(centring @ lattice, scale_atoms=False)
    conventional.wrap(eps=1e-8)
    primitive.wrap(eps=1e-8)
    return _input_order(conventional, atoms), _input_order(primitive, atoms)


def _positive_signs(conventional):
    """
    Signs (+1/-1) for a, b, c: the pair flip, among those that keep the
    same lengths and angles (an equally standard cell), that gives the
    largest a_x + b_y + c_z.
    """
    lattice = conventional.cell[:]
    best, best_score = [1, 1, 1], -np.inf
    for signs in ([1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]):
        flipped = np.diag(signs) @ lattice
        same_shape = np.allclose(Atoms(cell=flipped).cell.cellpar(),
                                 conventional.cell.cellpar())
        score = np.trace(flipped)
        if same_shape and score > best_score + 1e-8:
            best, best_score = signs, score
    return best


def _input_order(cell, atoms):
    """Sort the atoms of cell so the species follow the input order."""
    species = list(dict.fromkeys(atoms.get_chemical_symbols()))
    symbols = cell.get_chemical_symbols()
    order = sorted(range(len(cell)), key=lambda i: species.index(symbols[i]))
    return cell[order]


def primitive_cell(atoms, mode="standard", symprec=1e-5):
    """
    Return the primitive cell of atoms, in one of three conventions.

    mode="standard" (default): standard_cells. Atoms not moved, same
        Cartesian frame as the input. Use this for new calculations.
    mode="vaspkit": Setyawan-Curtarolo cell (pymatgen), as VASPKIT 303.
        Rotated to a standard orientation and positions symmetrised.
    mode="niggli": spglib primitive cell, Niggli-reduced (most compact).
        Positions symmetrised.

    vaspkit and niggli are kept to rebuild calculations made with them.
    For Cmcm and Cmc2_1, standard and vaspkit give the same lattice
    vectors when the input is in the usual orientation.
    """
    if mode == "standard":
        return standard_cells(atoms, symprec)[1]

    if mode == "vaspkit":
        # Heavy imports, only needed here
        from pymatgen.io.ase import AseAtomsAdaptor
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        
        structure = AseAtomsAdaptor.get_structure(atoms)
        analyzer = SpacegroupAnalyzer(structure, symprec=symprec,
                                      angle_tolerance=5.0)
        primitive = AseAtomsAdaptor.get_atoms(
            analyzer.get_primitive_standard_structure(
                international_monoclinic=False))
    elif mode == "niggli":
        lattice, positions, numbers = spglib.find_primitive(
            spglib_cell(atoms), symprec=symprec, angle_tolerance=5.0)
        primitive = Atoms(numbers=numbers, cell=lattice,
                          scaled_positions=positions, pbc=True)
        niggli_reduce(primitive)
    else:
        raise ValueError(f"unknown mode {mode!r}: use 'standard', "
                         "'vaspkit' or 'niggli'")
    return _input_order(primitive, atoms)


def convert_cell(atoms, cell=None, symprec=1e-5):
    """
    Return atoms described in the chosen cell convention.

    cell=None: as given.
    cell="conventional": standard conventional cell (standard_cells).
    cell="standard", "vaspkit" or "niggli": see primitive_cell.
    """
    if cell is None:
        return atoms
    if cell == "conventional":
        return standard_cells(atoms, symprec)[0]
    return primitive_cell(atoms, cell, symprec)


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

def oganov_distance(a: Atoms, b: Atoms, comparator: OFPComparator):
    """Oganov fingerprint cosine distance; works for cells with different numbers of atoms."""
    fp_a, typedic_a = comparator._take_fingerprints(a)
    fp_b, _ = comparator._take_fingerprints(b)
    # Weights depend only on stoichiometry, which is the same for all phases
    return fp_a, fp_b, comparator._cosine_distance(fp_a, fp_b, typedic_a)

def compute_oganov_distance_matrix(
        structures: dict[str, Atoms],
        comparator: OFPComparator | None = None,
        return_fingerprints: bool = False,
    ):
    """Compute pairwise Oganov distances for structures of equal stoichiometry."""

    if comparator is None:
        comparator = OFPComparator()

    names = list(structures)

    fingerprints = {
        name: comparator._take_fingerprints(atoms)
        for name, atoms in structures.items()
    }

    matrix = pd.DataFrame(0.0, index=names, columns=names)

    for name1, name2 in combinations(names, 2):
        fp1, typedic1 = fingerprints[name1]
        fp2, _ = fingerprints[name2]

        distance = comparator._cosine_distance(fp1, fp2, typedic1)

        matrix.loc[name1, name2] = distance
        matrix.loc[name2, name1] = distance

    if return_fingerprints:
        return matrix, fingerprints

    return matrix

def compute_energy_distance_matrix(
        energies: pd.Series,
    ) -> pd.DataFrame:
    """Compute absolute pairwise energy differences in meV."""

    values = energies.to_numpy()

    matrix = 1000 * np.abs(values[:, None] - values[None, :])

    return pd.DataFrame(
        matrix,
        index=energies.index,
        columns=energies.index,
    )

def rattle(atoms, stdev_ang=0.03, max_strain=0.0, seed=None):
    """
    Return a copy of atoms with random displacements, to break symmetry.

    A relaxation started from a symmetric structure keeps its symmetry
    (forces and stress have it too), so it can never find a lower
    symmetry minimum nearby. Small random displacements remove that.
    The displacements alone keep the cell metric, so a monoclinic cell
    stays monoclinic: max_strain > 0 also strains the cell randomly.

    Parameters
    ----------
    atoms : ASE Atoms
    stdev_ang : float
        Standard deviation of the Gaussian displacement of each
        Cartesian component, in Å (ASE Atoms.rattle). 0 keeps the atoms
        at their fractional positions.
    max_strain : float
        Largest strain component, e.g. 0.005 = 0.5 %. 0 keeps the cell.
    seed : int, optional
        Same seed, same rattled structure.

    Returns
    -------
    ASE Atoms, a new object; the input is not changed.
    """
    rng = np.random.default_rng(seed)
    rattled = atoms.copy()

    if max_strain > 0:
        e = rng.uniform(-max_strain, max_strain, (3, 3))
        strain = 0.5 * (e + e.T)  # symmetric: a strain, not a rotation
        rattled.set_cell(rattled.cell[:] @ (np.eye(3) + strain),
                         scale_atoms=True)

    rattled.rattle(stdev=stdev_ang, rng=rng)
    return rattled