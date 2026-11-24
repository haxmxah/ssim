"""
Quick visual check for ssim.plotting.

Run with:  python checks/check_plotting.py
Writes check_*.pdf files in the current folder to look at.
"""

from ase.build import bulk
from ase.calculators.emt import EMT

from ssim import phonons, plotting
from ssim.style import set_style


def make_phonon(a):
    phonon = phonons.build(bulk("Cu", "fcc", a=a), [4, 4, 4])
    forces = phonons.compute_forces(phonon, EMT(), verbose=False)
    phonons.set_force_constants(phonon, forces)
    return phonon


if __name__ == "__main__":
    set_style()

    phonon = make_phonon(3.6)
    # A path with a jump, to check the "U|K" label
    path = [["GAMMA", "X", "U"], ["K", "GAMMA", "L"]]
    labels = phonons.run_bands(phonon, path)
    mesh = phonons.run_pdos(phonon, dq=0.2)

    fig, _ = plotting.bands_and_pdos(phonon, labels)
    fig.savefig("check_bands_pdos.pdf", bbox_inches="tight")

    # Comparison of two phonons (here two lattice constants)
    other = make_phonon(3.7)
    phonons.run_bands(other, path)
    ax = plotting.plot_bands({"a = 3.6": phonon, "a = 3.7": other}, labels)
    ax.figure.savefig("check_bands_compare.pdf", bbox_inches="tight")

    df = phonons.thermal_properties(phonon, mesh)
    fig, _ = plotting.plot_thermal(df)
    fig.savefig("check_thermal.pdf", bbox_inches="tight")

    print("Wrote check_bands_pdos.pdf, check_bands_compare.pdf, "
          "check_thermal.pdf")
