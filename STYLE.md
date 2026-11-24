# ssim coding style

Short rules so the code stays readable and easy to own.

## What goes into the library

- A function moves from a notebook into `ssim` only if it is used in at least
  two notebooks, or if it is logic that must never be wrong twice
  (parsing, unit conversions).
- Notebooks keep the paths, the settings and the story of the analysis.
  The library keeps the reusable steps.

## Functions

- One function = one recognisable step (read, convert, compute, plot).
- At most one level of helpers: a public function may call a small private
  helper (`_name`), but helpers do not call other helpers.
- A function should be readable in about a minute. Long is fine if it reads
  top to bottom like a recipe.
- No global variables and no hard-coded paths. Everything comes in as an
  argument (with a sensible default if useful).
- Compute functions return data. Plot functions take data, an optional `ax`,
  and return the `ax` (or `fig, ax`). A function does not compute and plot
  at the same time.

## Inputs and outputs

- Plain types: NumPy arrays, ASE `Atoms`, phonopy objects, pandas DataFrames,
  dicts. No custom classes unless there is real state to carry.
- Units go in variable names when they are not obvious:
  `energy_ev`, `freq_thz`, `length_ang`, `time_ps`.
- Tables are pandas DataFrames.

## Readability

- Code in English, PEP8.
- Simple over clever: no decorators, no metaprogramming, no long
  comprehensions.
- Short NumPy-style docstrings that state units and shapes.
- Comments explain *why* (often the physics), not *what*.
- Light type hints in signatures only.
- Explicit imports. Never `from module import *`.

## Modules

| Module          | Contents                                                  |
|-----------------|-----------------------------------------------------------|
| `style.py`      | Matplotlib style and species colours                      |
| `structures.py` | ASE <-> phonopy conversion, symmetry, lattice, k-paths    |
| `vasp_io.py`    | Read VASP outputs, write VASP inputs                      |
| `mace_calc.py`  | MACE calculator and relaxation                            |
| `phonons.py`    | Phonopy setup, forces, bands, DOS, supercell choice       |
| `distortions.py`| Imaginary modes, modulated structures, E(Q) scans         |
| `plotting.py`   | Shared plots                                              |

## Workflow

- One module per step, one commit per step.
- Every new function is read and understood before it is merged.
- Each module has a small check script in `checks/` that can be run with
  `python checks/check_<module>.py`.
