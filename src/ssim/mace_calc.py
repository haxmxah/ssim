"""Structure relaxation with any ASE calculator (e.g. MACE)."""
import pandas as pd

from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS

from ssim.structures import lattice_parameters, n_formula_units, space_group


def relax(
    atoms,
    calc,
    fmax=0.01,
    max_steps=500,
    relax_cell=True,
    fix_symmetry=False,
    symprec=1e-3,
    trajectory=None,
):
    """
    Relax the positions (and the cell) with BFGS.

    The input atoms are not modified; a relaxed copy is returned.

    Parameters
    ----------
    atoms : ASE Atoms
    calc : ASE calculator
    fmax : float
        Force convergence criterion in eV/Å.
    max_steps : int
    relax_cell : bool
        Also relax the cell (FrechetCellFilter, zero pressure).
    fix_symmetry : bool
        Keep the initial space group during the relaxation (FixSymmetry).
    symprec : float
        Tolerance used by FixSymmetry.
    trajectory : str or Path, optional
        File to save every step, e.g. "relax.traj".

    Returns
    -------
    relaxed : ASE Atoms, with calc attached.
    converged : bool, False if max_steps was reached first.
    """
    relaxed = atoms.copy()
    relaxed.calc = calc
    if fix_symmetry:
        relaxed.set_constraint(FixSymmetry(relaxed, symprec=symprec))

    target = FrechetCellFilter(relaxed) if relax_cell else relaxed
    optimizer = BFGS(target, logfile=None, trajectory=trajectory)
    converged = optimizer.run(fmax=fmax, steps=max_steps)

    # The constraint is only for the relaxation; later steps (phonons,
    # displacements) need free atoms
    relaxed.set_constraint()
    return relaxed, bool(converged)


def relaxation_summary(before, after, calc, symprec=1e-3):
    """
    Compare a structure before and after relaxation.

    Both energies are computed with calc, so they are comparable.

    Returns
    -------
    dict with space groups, energies per formula unit (eV), lattice
    parameters before/after, their change (%) and the volume change (%).
    """
    n_fu = n_formula_units(before)
    summary = {}
    for name, atoms in (("before", before), ("after", after)):
        atoms = atoms.copy()
        atoms.calc = calc
        symbol, number = space_group(atoms, symprec=symprec)
        lattice = lattice_parameters(atoms)
        summary[f"space_group_{name}"] = f"{symbol} ({number})"
        summary[f"energy_per_fu_eV_{name}"] = float(
            atoms.get_potential_energy() / n_fu
        )
        for key in ("a", "b", "c", "volume"):
            summary[f"{key}_{name}"] = float(lattice[key])

    for key in ("a", "b", "c", "volume"):
        old, new = summary[f"{key}_before"], summary[f"{key}_after"]
        summary[f"{key}_change_percent"] = 100 * (new - old) / old

    rows = {
        "Space group": [
            summary["space_group_before"],
            summary["space_group_after"],
            "",
        ],
        "Energy (eV/f.u.)": [
            summary["energy_per_fu_eV_before"],
            summary["energy_per_fu_eV_after"],
            "",
        ],
        "a (Å)": [
            summary["a_before"],
            summary["a_after"],
            summary["a_change_percent"],
        ],
        "b (Å)": [
            summary["b_before"],
            summary["b_after"],
            summary["b_change_percent"],
        ],
        "c (Å)": [
            summary["c_before"],
            summary["c_after"],
            summary["c_change_percent"],
        ],
        "Volume (Å³)": [
            summary["volume_before"],
            summary["volume_after"],
            summary["volume_change_percent"],
        ],
    }

    df = pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=["Before", "After", "Change (%)"],
    )

    return df