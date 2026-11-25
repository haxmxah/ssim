"""
Quick sanity checks for ssim.structures.

Run with:  python checks/check_structures.py
Optionally pass a POSCAR/CONTCAR to also print its information:
           python checks/check_structures.py path/to/CONTCAR
"""

import sys

import numpy as np
from ase.build import bulk
from ase.io import read

from ssim import structures


def check_conversion_roundtrip():
    atoms = bulk("NaCl", "rocksalt", a=5.64)
    back = structures.from_phonopy_to_ase(structures.from_ase_to_phonopy(atoms))

    assert np.allclose(atoms.cell[:], back.cell[:])
    assert np.allclose(
        atoms.get_scaled_positions(), back.get_scaled_positions()
    )
    assert atoms.get_chemical_symbols() == back.get_chemical_symbols()
    print("ASE -> phonopy -> ASE roundtrip: OK")


def check_space_group():
    atoms = bulk("NaCl", "rocksalt", a=5.64)
    symbol, number = structures.space_group(atoms)
    assert (symbol, number) == ("Fm-3m", 225), (symbol, number)

    # Same answer from the PhonopyAtoms version
    cell = structures.from_ase_to_phonopy(atoms)
    assert structures.space_group(cell) == (symbol, number)
    print(f"Space group of NaCl: {symbol} ({number}): OK")


def check_paths_and_labels():
    atoms = bulk("NaCl", "rocksalt", a=5.64)
    result = structures.get_seekpath(atoms)

    # Recommended path: same nesting for coords and labels
    coords, labels = structures.band_path(result)
    assert [len(b) for b in coords] == [len(b) for b in labels]
    print(f"Recommended path of NaCl: {labels}: OK")

    # Own continuous path
    coords, labels = structures.band_path(result, ["GAMMA", "X", "L"])
    assert labels == [["GAMMA", "X", "L"]]
    assert np.allclose(coords[0][0], [0, 0, 0])

    # Own path with a jump
    coords, labels = structures.band_path(
        result, [["GAMMA", "X"], ["L", "GAMMA"]]
    )
    assert len(coords) == 2
    print(f"Own paths: {labels}: OK")

    assert structures.format_label("GAMMA") == r"$\Gamma$"
    assert structures.format_label("X_1") == r"$\mathrm{X}_{1}$"
    assert structures.format_label("SIGMA_0") == r"$\Sigma_{0}$"
    print("Labels: OK")


def print_structure_info(filename):
    atoms = read(filename)
    print(f"\n--- {filename} ---")
    print("Space group:", structures.space_group(atoms))
    for key, value in structures.lattice_parameters(atoms).items():
        print(f"{key:>6s}: {value:.4f}")
    result = structures.get_seekpath(atoms)
    print("Bravais lattice:", result["bravais_lattice"])
    print("Recommended path:", structures.band_path(result)[1])


if __name__ == "__main__":
    check_conversion_roundtrip()
    check_space_group()
    check_paths_and_labels()

    if len(sys.argv) > 1:
        print_structure_info(sys.argv[1])
