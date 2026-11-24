"""
Quick sanity checks for ssim.mace_calc (needs mace-torch installed).

Run with:  python checks/check_mace.py
Optionally pass a POSCAR/CONTCAR to relax it with MACE and print a summary:
           python checks/check_mace.py path/to/CONTCAR

The first run downloads the MACE model.
"""

import sys

import numpy as np
from ase.build import bulk
from ase.io import read
from mace.calculators import mace_mp

from ssim import mace_calc, phonons


def check_relax_silicon(calc):
    # Silicon expanded by 3%: the relaxation must shrink it back and keep
    # the diamond structure
    atoms = bulk("Si", "diamond", a=5.43 * 1.03)
    relaxed, converged = mace_calc.relax(atoms, calc, fmax=0.005)
    assert converged
    assert atoms.cell.lengths()[0] > relaxed.cell.lengths()[0]

    summary = mace_calc.relaxation_summary(atoms, relaxed, calc)
    assert summary["space_group_after"] == "Fd-3m (227)"
    assert summary["energy_per_fu_eV_after"] < summary[
        "energy_per_fu_eV_before"
    ]
    print(f"Si: a {summary['a_before']:.3f} -> {summary['a_after']:.3f} Å, "
          f"{summary['space_group_after']}: OK")
    return relaxed


def check_phonons_silicon(relaxed, calc):
    phonon = phonons.build(relaxed, [2, 2, 2])
    forces = phonons.compute_forces(phonon, calc, verbose=False)
    phonons.set_force_constants(phonon, forces)
    phonon.run_qpoints([[0, 0, 0]])
    freq = phonon.qpoints.frequencies[0]
    # Acoustic ~0, optical Si mode at Gamma ~15 THz (experiment 15.5)
    assert np.allclose(freq[:3], 0, atol=0.05), freq
    print(f"Si Gamma frequencies (THz): {freq.round(2)}: OK")


def relax_file(filename, calc):
    atoms = read(filename)
    relaxed, converged = mace_calc.relax(atoms, calc)
    summary = mace_calc.relaxation_summary(atoms, relaxed, calc)
    print(f"\n--- {filename} (converged: {converged}) ---")
    for key, value in summary.items():
        if isinstance(value, float):
            value = f"{value:.4f}"
        print(f"{key:>24s}: {value}")


if __name__ == "__main__":
    calc = mace_mp(
        model="medium-omat-0",
        device="cpu",
        dispersion=True,
        dispersion_xc="pbe",
        dispersion_damping="bj",
        default_dtype="float64",
    )

    relaxed = check_relax_silicon(calc)
    check_phonons_silicon(relaxed, calc)

    if len(sys.argv) > 1:
        relax_file(sys.argv[1], calc)