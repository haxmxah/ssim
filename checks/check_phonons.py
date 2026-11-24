"""
Quick sanity checks for ssim.phonons and ssim.vasp_io.

Run with:  python checks/check_phonons.py
Optionally pass a finished VASP phonon folder (with phonopy_disp.yaml and
disp-XXX/vasprun.xml) to also test reading real forces:
           python checks/check_phonons.py path/to/phonons_2x2x1
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import phonopy
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from ssim import phonons, structures, vasp_io


def check_calculator_workflow():
    # EMT is a cheap built-in ASE calculator; MACE is used the same way
    atoms = bulk("Cu", "fcc", a=3.6)
    phonon = phonons.build(atoms, [3, 3, 3])
    forces = phonons.compute_forces(phonon, EMT(), verbose=False)

    n_disp = len(phonon.supercells_with_displacements)
    assert forces.shape == (n_disp, len(phonon.supercell), 3)

    phonons.set_force_constants(phonon, forces)
    phonon.run_qpoints([[0, 0, 0]])
    freq_gamma = phonon.qpoints.frequencies[0]

    # The three acoustic modes must be ~0 at Gamma
    assert np.allclose(freq_gamma[:3], 0, atol=1e-2), freq_gamma
    print(f"EMT Cu: {n_disp} displacements, Gamma freqs {freq_gamma.round(3)}")
    print("Calculator workflow: OK")


def check_lengths():
    # Relaxation mesh from R_k (orthorhombic cell: d_i = |a_i|)
    atoms = Atoms("Cu", cell=[5.0, 7.5, 16.0], pbc=True)
    assert list(vasp_io.kpoint_mesh(atoms, 30)) == [6, 4, 2]

    # Displacement supercell mesh from the relaxation mesh
    assert list(vasp_io.supercell_kpoints([4, 4, 2], [4, 2, 2])) == [1, 2, 1]

    # Supercell choice: lengths vs spacings
    assert list(phonons.suggest_supercell(atoms, 15)) == [3, 2, 1]

    # Your cmc21 primitive cell: a and b are ~147 deg apart
    lattice = [
        [2.14736904, -7.1573987, 0.0],
        [2.14736904, 7.1573987, 0.0],
        [0.0, 0.0, 16.53783969],
    ]
    primitive = Atoms("Sn", cell=lattice, pbc=True)
    by_length = phonons.suggest_supercell(primitive, 15)
    by_spacing = phonons.suggest_supercell(primitive, 15, use_spacings=True)
    assert list(by_length) == [3, 3, 1], by_length
    assert list(by_spacing) == [4, 4, 1], by_spacing
    print(f"cmc21, L = 15 A: lengths -> {by_length}, spacings -> {by_spacing}")
    print("k-point meshes and supercell choice: OK")


def check_write_displacements():
    atoms = bulk("Cu", "fcc", a=3.6)
    phonon = phonons.build(atoms, [2, 2, 2])

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        template = tmp / "template"
        template.mkdir()
        (template / "INCAR").write_text("IBRION = -1\n")
        (template / "POTCAR").write_text("fake potcar\n")

        out_dir = tmp / "phonons_2x2x2"
        folders = vasp_io.write_displacements(
            phonon, out_dir, [2, 2, 2], template_dir=template
        )

        for folder in folders:
            for name in ("POSCAR", "KPOINTS", "INCAR", "POTCAR"):
                assert (folder / name).exists(), folder / name

        # The saved yaml must give back the same displacements
        loaded = phonopy.load(out_dir / "phonopy_disp.yaml", produce_fc=False)
        assert len(loaded.supercells_with_displacements) == len(folders)

        # No vasprun.xml yet: reading must fail with a clear message
        try:
            phonons.read_vasp_forces(loaded, out_dir)
        except FileNotFoundError as error:
            print(str(error).splitlines()[0])
        else:
            raise AssertionError("Missing vasprun.xml was not detected")

    print(f"Wrote {len(folders)} displacement folders: OK")


def check_bands_dos_thermal():
    atoms = bulk("Cu", "fcc", a=3.6)
    phonon = phonons.build(atoms, [4, 4, 4])
    forces = phonons.compute_forces(phonon, EMT(), verbose=False)
    phonons.set_force_constants(phonon, forces)

    labels = phonons.run_bands(phonon, ["GAMMA", "X", "W", "GAMMA"])
    assert labels == [["GAMMA", "X", "W", "GAMMA"]]
    assert len(phonon.band_structure.frequencies) == 3  # 3 segments

    mesh = phonons.run_pdos(phonon, dq=0.2)
    assert phonon.projected_dos.projected_dos.shape[0] == 1  # 1 atom

    df = phonons.thermal_properties(phonon, mesh, t_max=1000, t_step=100)
    # Dulong-Petit: C_v -> 3 k_B per atom at high T
    k_b = 8.617333e-5  # eV/K
    cv_high = df["heat_capacity_eV_K"].iloc[-1]
    assert abs(cv_high / (3 * k_b) - 1) < 0.02, cv_high / (3 * k_b)
    print(f"Bands, PDOS (mesh {mesh}), thermal: C_v(1000 K) = "
          f"{cv_high / (3 * k_b):.3f} x 3k_B: OK")


def check_commensurability():
    atoms = bulk("Cu", "fcc", a=3.6)
    result = structures.get_seekpath(atoms)
    df = phonons.qpoint_commensurability(result, [2, 2, 2])
    print(df.to_string(index=False))
    gamma = df[df["label"] == "GAMMA"].iloc[0]
    assert gamma["exact"] and gamma["min_supercell"] == [1, 1, 1]
    print("q-point commensurability: OK")


def check_nac():
    atoms = bulk("Cu", "fcc", a=3.6)
    phonon = phonons.build(atoms, [2, 2, 2])
    with tempfile.TemporaryDirectory() as tmp:
        born = Path(tmp) / "BORN"
        born.write_text(
            "default\n"
            "5 0 0 0 5 0 0 0 5\n"
            "1 0 0 0 1 0 0 0 1\n"
        )
        phonons.set_nac(phonon, born)
    assert phonon.nac_params["born"].shape == (1, 3, 3)
    assert phonon.nac_params["factor"] is not None
    print("NAC from BORN: OK")


def check_real_vasp_folder(run_dir):
    run_dir = Path(run_dir)
    phonon = phonopy.load(run_dir / "phonopy_disp.yaml", produce_fc=False)
    forces = phonons.read_vasp_forces(phonon, run_dir)
    phonons.set_force_constants(phonon, forces)
    phonon.run_qpoints([[0, 0, 0]])
    print(f"\n--- {run_dir} ---")
    print("Forces shape:", forces.shape)
    print("Gamma frequencies (THz):", phonon.qpoints.frequencies[0].round(3))


if __name__ == "__main__":
    check_calculator_workflow()
    check_lengths()
    check_write_displacements()
    check_bands_dos_thermal()
    check_commensurability()
    check_nac()

    if len(sys.argv) > 1:
        check_real_vasp_folder(sys.argv[1])