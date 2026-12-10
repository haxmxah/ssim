"""Symmetry-adapted frozen-mode search at commensurate SeeK-path q-points."""

import warnings

import numpy as np
import pandas as pd

from ssim.phonons import qpoint_commensurability, supercell_in_primitive_basis
from ssim.structures import from_phonopy_to_ase, get_seekpath, space_group
from spgrep_modulation.modulation import Modulation
from spgrep_modulation.isotropy import IsotropyEnumerator


def get_commensurate_qpoints(phonon, symprec=1e-3, max_n=12,
                             exact_only=True):
    """High-symmetry points in the original primitive reciprocal basis.

    dim is the smallest diagonal modulation supercell; exact refers
    to the supercell used to compute force constants.
    """
    path = get_seekpath(phonon.primitive, symprec=symprec)
    matrix = supercell_in_primitive_basis(phonon)
    points = qpoint_commensurability(path, matrix, max_n=max_n)
    points = points.rename(columns={"min_supercell": "dim"})
    if exact_only:
        points = points[points["exact"]]
    return points.reset_index(drop=True)


def imaginary_modes(phonon, freq_threshold=-0.05, degen_tol=1e-3,
                    symprec=1e-3, max_n=12, spectrum_tol=0.01):
    """Return unstable symmetry-adapted eigenspaces and Modulation objects.

    Only exactly sampled high-symmetry points are considered. 'mode_index'
    is an index in Modulation.eigenspaces, NOT a Phonopy band index.
    spectrum_tol is the absolute tolerance (THz) when comparing spectra.
    NAC at Gamma uses no specified approach direction.
    """

    if phonon.dynamical_matrix is None:
        raise ValueError("Phonopy must have force constants and a dynamical matrix")
    
    qpoints = get_commensurate_qpoints(phonon, symprec=symprec, max_n=max_n)
    rows, modulations = [], {}

    for point in qpoints.to_dict("records"):
        label, q, dim = point["label"], point["q"], point["dim"]
        
        # Reciprocal-lattice-equivalent coordinates avoid negative
        # remainders in spgrep-modulation's commensurability check.
        q = np.mod(q, 1.0)
        q[np.isclose(q, 1.0, atol=1e-10, rtol=0)] = 0.0
        point["q"] = q
        if dim is None:
            warnings.warn(f"{label}: no diagonal supercell found up to max_n={max_n}")
            continue

        md = Modulation.with_supercell_and_symmetry_search(
            dynamical_matrix=phonon.dynamical_matrix,
            supercell_matrix=np.diag(dim),
            qpoint=q,
            factor=phonon.unit_conversion_factor, # THz to eV
            degeneracy_tolerance=degen_tol,
            symprec=symprec,
        )
        modulations[label] = md

        # Check that the symmetry-adapted spectrum reproduces Phonopy's spectrum.
        phonon.run_qpoints([q])
        reference = np.sort(phonon.qpoints.frequencies[0])
        projected = []

        for i, (eigval, eigvecs, irrep) in enumerate(md.eigenspaces):
            # eigval: complex eigenvalue of the dynamical matrix (eV^2) wwith dimension (degeneracy,)
            # eigvecs: complex eigenvectors of the dynamical matrix (eV) with dimension (degeneracy, Natoms, coordinates)
            # irrep: complex irreducible representation matrix with dimension (n_operations, degeneracy, degeneracy)
            #        determines how the pattern transforms under the little group of the q-point.

            frequency = float(md.eigvals_to_frequencies(eigval))
            degeneracy = len(eigvecs)
            projected.extend([frequency] * degeneracy) # Projected spectrum includes the frequency depending on degeneracy.
            if frequency >= freq_threshold:
                continue
            if degeneracy != irrep.shape[1]:
                raise ValueError(f"{label}, mode {i}: inconsistent irrep dimension")
            rows.append({**point, "mode_index": i, "frequency_THz": frequency,
                         "degeneracy": degeneracy})

        projected = np.sort(projected)
        if (reference.shape != projected.shape or
                not np.allclose(reference, projected, atol=spectrum_tol, rtol=0)):
            raise ValueError(
                f"{label}: symmetry-adapted and Phonopy spectra differ; "
                "check force-constant symmetry, NAC and tolerances."
            )

    columns = ["label", "q", "dim", "exact", "mode_index", "frequency_THz", "degeneracy"]
    modes = pd.DataFrame(rows, columns=columns).sort_values("frequency_THz")
    return modes.reset_index(drop=True), modulations


def _order_parameter_directions(md, i, n_random, rng):
    """High-symmetry lines from the library, optional random directions."""

    _, eigvecs, irrep = md.eigenspaces[i]

    # Non-degenerated mode
    dim = len(eigvecs)
    if dim == 1: 
        yield "single", np.ones(1, dtype=complex)
        return

    # Degenerated mode
    # Identify isotropy subgroups and their order parameter directions (OPDs).
    enumerator = IsotropyEnumerator(
        md.little_rotations,    # Little rotations and translations (symmetry groups) corresponding an specific q-point
        md.little_translations, 
        md.qpoint, 
        irrep                   # Matrix representation
    )
    # Chose the 1D OPDs high symmetry lines that can only depend on a single amplitude coefficient.
    special = [
        opd[0] 
        for opd in enumerator.order_parameter_directions  # (num_direction, dim)
        if len(opd) == 1]
    
    if special:
        for coeffs in special:
            yield "high_symmetry_seed", coeffs
    else:
        warnings.warn(f"Mode {i} at {md.qpoint}: no special lines; using basis directions")
        for coeffs in np.eye(dim, dtype=complex):
            yield "basis_fallback", coeffs

    # Generic complex coefficients are projected to real patterns below.
    # This samples the unstable real subspace, without choosing phase grids.
    for _ in range(n_random):
        coeffs = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        yield "random", coeffs / np.linalg.norm(coeffs)


def _real_directions(modulation, tol=1e-8):
    """Real/imaginary patterns, normalized by max atomic norm.

    At self-conjugate q, both are real standing-wave distortions. Taking
    both (when independent) avoids losing an arbitrary complex phase.
    """
    modulation = np.asarray(modulation)
    norm = np.linalg.norm(modulation)
    if norm == 0:
        return
    parts = sorted((modulation.real, modulation.imag), key=np.linalg.norm, reverse=True)
    for part in parts:
        if np.linalg.norm(part) <= tol * norm: # Skip near-zero patterns.
            continue
        yield part / np.linalg.norm(part, axis=1).max()


def _same_line(a, b, tol=1e-5):
    """True for parallel or antiparallel displacement patterns."""
    a, b = a.ravel(), b.ravel()
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return min(np.linalg.norm(a - b), np.linalg.norm(a + b)) <= tol


def modulated_structure(pattern, amplitude):
    """Return ASE Atoms with max atomic displacement abs(amplitude) in Å.

    'pattern' holds the undistorted parent and a dimensionless direction
    normalized to a maximum atomic Euclidean norm of one.
    """
    atoms = pattern["parent"].copy()
    atoms.positions += float(amplitude) * pattern["direction"]
    return atoms


def distortion_subgroups(modes, modulations, amplitude=0.1, symprec=1e-3,
                         n_random=0, seed=0):
    """Return (table, structures, patterns) for the unstable eigenspaces.

    structures: tag -> ASE Atoms at the positive trial amplitude.
    patterns: tag -> {'parent': ASE Atoms, 'direction': ndarray}.
    Keep different distortion lines even when their space groups coincide.
    """
    if amplitude <= 0:
        raise ValueError("Use a positive trial amplitude")
    if n_random < 0:
        raise ValueError("n_random must be nonnegative")
    rng = np.random.default_rng(seed)
    rows, structures, patterns = [], {}, {}

    for mode in modes.to_dict("records"):
        label, i = mode["label"], mode["mode_index"]
        md = modulations[label]
        parent = from_phonopy_to_ase(md.supercell)
        # Same atom order as the complex modulation returned by md.
        if not np.allclose(parent.positions, md.supercell.positions, atol=1e-6, rtol=0):
            raise ValueError("ASE conversion changed parent positions or atom ordering")
        seen = []

        for source, coeffs in _order_parameter_directions(md, i, n_random, rng):
            modulation = md.get_modulated_supercell_and_modulation(
                frequency_index=i,
                amplitudes=np.abs(coeffs),
                arguments=np.angle(coeffs),  # radians, internal to spgrep-modulation
                return_cell=False,
            )

            for direction in _real_directions(modulation):
                if any(_same_line(direction, other) for other in seen):
                    continue

                seen.append(direction)
                pattern = {"parent": parent, "direction": direction}

                # Generate the distorted structure at the trial amplitude.
                atoms = modulated_structure(pattern, amplitude)

                # Check the space group of the distorted structure.
                symbol, number = space_group(atoms, symprec=symprec)
                tag = f"{label}_m{i}_d{len(seen)-1}_sg{number}"
                structures[tag], patterns[tag] = atoms, pattern

                rows.append({**mode, "tag": tag, "source": source,
                             "direction_index": len(seen) - 1,
                             "subgroup": f"{symbol} ({number})", "sg_number": number,
                             "n_atoms": len(atoms), "max_displacement_A": amplitude})
        if not seen:
            warnings.warn(f"{label}, mode {i}: no nonzero distortion generated")

    columns = list(modes.columns) + [
        "tag", "source", "direction_index", "subgroup", "sg_number",
        "n_atoms", "max_displacement_A",
    ]
    df = pd.DataFrame(rows, columns=columns).sort_values(["frequency_THz", "sg_number"])
    return df.reset_index(drop=True), structures, patterns


def energy_scan(pattern, amplitudes, calc):
    """Frozen-mode energies (eV/atom) versus signed maximum displacement (Å)."""
    energies = []
    for amplitude in amplitudes:
        atoms = modulated_structure(pattern, amplitude)
        atoms.calc = calc
        energies.append(atoms.get_potential_energy() / len(atoms))
    return np.asarray(energies)


def normal_coordinate(pattern, amplitudes):
    """Signed mass-weighted coordinate Q for the modulation supercell (Å sqrt(amu))."""
    masses = pattern["parent"].get_masses()
    direction = pattern["direction"]
    factor = np.sqrt(np.sum(masses[:, None] * direction**2))
    return np.asarray(amplitudes) * factor
