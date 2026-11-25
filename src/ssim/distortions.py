"""Imaginary phonon modes, modulated structures and energy scans E(Q)."""

from itertools import product

import numpy as np
import pandas as pd

from ssim.phonons import min_supercell
from ssim.structures import get_seekpath, space_group, from_phonopy_to_ase


def imaginary_modes(
    phonon,
    freq_threshold=-0.05,
    degen_tol=1e-3,
    symprec=1e-3,
    max_n=12,
):
    """
    Find the imaginary modes at the high-symmetry q-points.

    Bands with frequencies closer than degen_tol are grouped as one
    degenerate mode (same irrep).

    Parameters
    ----------
    phonon : Phonopy, with force constants
    freq_threshold : float
        Modes below this frequency (THz) count as imaginary; slightly
        negative to skip numerical noise of the acoustic modes.
    degen_tol : float
        THz.
    symprec : float
        Used by seekpath.
    max_n : int
        Largest supercell tried per direction for the modulation.

    Returns
    -------
    pd.DataFrame with columns label, q, bands, degeneracy, frequency_THz,
    dim, exact. q is in the reciprocal basis of phonon.primitive. dim is
    the smallest diagonal supercell of the primitive cell that fits the
    modulation (None if larger than max_n). exact says whether the
    phonon supercell samples this q-point exactly.
    """
    result = get_seekpath(phonon.primitive, symprec=symprec)

    # Supercell in the basis of the primitive cell (rows = supercell
    # vectors). A modulation with wavevector q is periodic in it when
    # supercell @ q is an integer vector; this also works when phonopy's
    # primitive_matrix is not the identity.
    supercell = np.linalg.solve(
        np.asarray(phonon.primitive.cell).T,
        np.asarray(phonon.supercell.cell).T,
    ).T
    supercell = np.rint(supercell)

    print("Supercell in the primitive basis: ", supercell)

    rows = []
    for label, q in result["point_coords"].items():
        q = np.array(q)
        phonon.run_qpoints([q])
        frequencies = phonon.qpoints.frequencies[0]

        # Group consecutive bands with (almost) the same frequency
        groups = [[0]]
        for i in range(1, len(frequencies)):
            if abs(frequencies[i] - frequencies[groups[-1][-1]]) < degen_tol:
                groups[-1].append(i)
            else:
                groups.append([i])

        n_q = supercell @ q
        exact = bool(np.allclose(n_q, np.rint(n_q), atol=1e-4))
        dim = min_supercell(q, max_n=max_n)

        for bands in groups:
            frequency = frequencies[bands[0]]
            if frequency >= freq_threshold:
                continue
            rows.append({
                "label": label,
                "q": q,
                "bands": bands,
                "degeneracy": len(bands),
                "frequency_THz": float(frequency),
                "dim": dim,
                "exact": exact,
            })

    columns = [
        "label", "q", "bands", "degeneracy", "frequency_THz", "dim", "exact",
    ]
    return pd.DataFrame(rows, columns=columns).sort_values("frequency_THz")


def modulated_structure(phonon, q, bands, phases, amplitude, dim):
    """
    Return the structure distorted along one (possibly degenerate) mode.

    Parameters
    ----------
    phonon : Phonopy
    q : q-point in the reciprocal basis of phonon.primitive
    bands : list of band indices, e.g. [0] or [0, 1]
    phases : list of phases (deg), one per band; None skips that band
    amplitude : float
        Phonopy units (sqrt(amu) * Å). The same amplitude is used for
        every band that is switched on.
    dim : list of 3 ints
        Supercell of the primitive cell that fits the modulation.

    Returns
    -------
    ASE Atoms
    """
    modulations = [
        [q, band, amplitude, phase]
        for band, phase in zip(bands, phases)
        if phase is not None
    ]
    phonon.run_modulations(dim, modulations)
    return from_phonopy_to_ase(phonon.modulation.modulated_supercell)


def distortion_subgroups(
    phonon,
    modes,
    amplitude=2.0,
    phases=(None, 0.0, 90.0, 180.0, 270.0),
    symprec=1e-3,
):
    """
    Find the space groups reached by distorting along each imaginary mode.

    For a mode with n degenerate bands, every combination of the given
    phases over the n bands is tried (None switches a band off). The
    parent space group is dropped.

    Parameters
    ----------
    phonon : Phonopy
    modes : pd.DataFrame
        Output of imaginary_modes(). Modes with dim None are skipped.
    amplitude : float
        Small amplitude, only used to detect the symmetry.
    phases : tuple
    symprec : float

    Returns
    -------
    subgroups : pd.DataFrame, one row per (mode, subgroup), with the mode
        columns plus subgroup, sg_number, representative_phases,
        n_combinations, phases and tag (e.g. "S_b0_sg14").
    structures : dict {tag: ASE Atoms}, one representative structure per
        row, to write as POSCAR in the notebook.
    """
    parent = space_group(phonon.primitive, symprec=symprec)

    rows = []
    structures = {}
    for _, mode in modes.iterrows():
        if mode["dim"] is None:
            continue

        found = {}  # (symbol, number) -> list of phase combinations
        first = {}  # (symbol, number) -> first structure found
        for combination in product(phases, repeat=mode["degeneracy"]):
            if all(phase is None for phase in combination):
                continue
            atoms = modulated_structure(
                phonon, mode["q"], mode["bands"], combination, amplitude,
                mode["dim"],
            )
            group = space_group(atoms, symprec=symprec)
            found.setdefault(group, []).append(combination)
            first.setdefault(group, atoms)

        found.pop(parent, None)

        for (symbol, number), combinations in found.items():
            bands = "-".join(str(b) for b in mode["bands"])
            tag = f"{mode['label']}_b{bands}_sg{number}"
            structures[tag] = first[(symbol, number)]
            rows.append({
                **mode.to_dict(),
                "subgroup": f"{symbol} ({number})",
                "sg_number": number,
                "representative_phases": combinations[0],
                "n_combinations": len(combinations),
                "phases": combinations,
                "tag": tag,
            })

    subgroups = pd.DataFrame(rows)
    if not subgroups.empty:
        subgroups = subgroups.sort_values(["frequency_THz", "sg_number"])
    return subgroups, structures


def energy_scan(phonon, mode, amplitudes, calc):
    """
    Single-point energies along one mode, without relaxation.

    Parameters
    ----------
    phonon : Phonopy
    mode : row of distortion_subgroups() (uses q, bands,
        representative_phases and dim)
    amplitudes : array of amplitudes Q (phonopy units)
    calc : ASE calculator

    Returns
    -------
    np.ndarray of energies in eV/atom, one per amplitude.
    """
    energies = []
    for amplitude in amplitudes:
        atoms = modulated_structure(
            phonon, mode["q"], mode["bands"], mode["representative_phases"],
            amplitude, mode["dim"],
        )
        atoms.calc = calc
        energies.append(atoms.get_potential_energy() / len(atoms))
    return np.array(energies)
