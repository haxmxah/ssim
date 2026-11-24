"""
Quick sanity checks for reading VASP outputs.

Run with:  python checks/check_vasp_outputs.py
Uses the small OUTCAR and vasprun.xml that ship with ASE's tests.
Pass your own OUTCAR or vasprun.xml to also print its summary and
write check_relaxation.pdf:
           python checks/check_vasp_outputs.py path/to/OUTCAR
"""

import sys
from pathlib import Path

import ase
import numpy as np
from ase.build import bulk

from ssim import plotting, structures, vasp_io
from ssim.style import set_style


ASE_TESTDATA = Path(ase.__file__).parent / "test" / "testdata" / "vasp"


def check_formula_units():
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)  # Na4Cl4
    assert structures.n_formula_units(atoms) == 4
    print("Formula units: OK")


def check_ase_example():
    outcar = ASE_TESTDATA / "OUTCAR_example_1"
    if not outcar.exists():
        print("ASE test OUTCAR not found, skipped")
        return

    summary = vasp_io.read_final(outcar)
    # Values written in that OUTCAR: energy(sigma->0) and
    # "external pressure = -4.46 kB"
    assert np.isclose(summary["energy_eV"], -68.23102426)
    assert np.isclose(summary["pressure_GPa"], -0.446, atol=1e-3)
    assert summary["n_formula_units"] == 18  # Ni18

    df = vasp_io.read_relaxation(outcar)
    assert len(df) == summary["n_ionic_steps"]
    print("ASE example OUTCAR (energy, pressure sign): OK")


def print_summary(filename):
    set_style()
    summary = vasp_io.read_final(filename)
    print(f"\n--- {filename} ---")
    for key, value in summary.items():
        if isinstance(value, float):
            value = f"{value:.6f}"
        print(f"{key:>22s}: {value}")

    df = vasp_io.read_relaxation(filename)
    fig, _ = plotting.plot_relaxation(df)
    fig.savefig("check_relaxation.pdf", bbox_inches="tight")
    print("Wrote check_relaxation.pdf")


if __name__ == "__main__":
    check_formula_units()
    check_ase_example()

    if len(sys.argv) > 1:
        print_summary(sys.argv[1])
