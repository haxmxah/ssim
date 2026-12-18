"""Shared plots: phonon bands, projected DOS and thermal properties."""

import math
import re
import string
from collections import defaultdict
from itertools import cycle

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ssim.structures import format_label
from ssim.style import SPECIES_COLORS

import pandas as pd
import seaborn as sns
import numpy as np

from ase.data import chemical_symbols
from ase_ga.ofp_comparator import OFPComparator

BAND_COLORS = ["#487611", "#FF1500", "#0073FF", "#3A2D2D"]
BAND_LINESTYLES = ["-", (0, (4, 2)), ":", "-."]


def plot_bands(phonons, labels, ax=None, show_min=True, legend=True):
    """
    Plot the phonon bands of one or several phonon objects.

    Call ssim.phonons.run_bands() on each phonon first, with the same path.

    Parameters
    ----------
    phonons : Phonopy, or dict {name: Phonopy}
        e.g. {"VASP": ph_vasp, "MACE": ph_mace}.
    labels : list of lists of seekpath labels
        As returned by run_bands().
    ax : matplotlib Axes, optional
    show_min : bool
        Draw a dash-dot line at the lowest frequency along the path.
    legend : bool

    Returns
    -------
    ax
    """
    if not isinstance(phonons, dict):
        phonons = {None: phonons}
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))

    for phonon in phonons.values():
        if phonon.band_structure is None:
            raise RuntimeError("Call ssim.phonons.run_bands() first.")

    # The x axis (distance along the path in 1/Å) depends on the lattice.
    # Use the first phonon's distances for all of them, so cells with
    # slightly different lattices (e.g. VASP vs MACE) line up at the
    # high-symmetry points. This needs the same path and npoints.
    reference = next(iter(phonons.values())).band_structure.distances

    for i, (name, phonon) in enumerate(phonons.items()):
        bands = phonon.band_structure
        color = BAND_COLORS[i % len(BAND_COLORS)]
        linestyle = BAND_LINESTYLES[i % len(BAND_LINESTYLES)]
        for distances, frequencies in zip(reference, bands.frequencies):
            ax.plot(distances, frequencies, color=color, ls=linestyle,
                    lw=0.85, zorder=2 + i)
        if name is not None:
            # One legend entry per phonon, not one per band
            ax.plot([], [], color=color, ls=linestyle, lw=1.2, label=name)

        if show_min:
            freq_min = min(f.min() for f in bands.frequencies)
            min_color = "red" if len(phonons) == 1 else color
            ax.axhline(freq_min, color=min_color, ls="-.", lw=0.8,
                       label=f"{freq_min:.3f} THz")

    # One tick per segment boundary; at a jump the end of one segment and
    # the start of the next share the same x
    ticks = _path_ticks(reference)
    tick_labels = _flatten_labels(labels)
    if len(ticks) != len(tick_labels):
        raise ValueError(
            f"{len(ticks)} ticks but {len(tick_labels)} labels; "
            "use the labels returned by run_bands()."
        )

    for x in ticks:
        ax.axvline(x, color="black", lw=1, zorder=0)
    ax.axhline(0, color="black", ls="--", lw=1)

    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_ylabel("Frequency (THz)")

    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    return ax


def plot_pdos(phonon, ax=None, colors=None, legend=True):
    """
    Plot the species-projected DOS with frequency on the y axis.

    Call ssim.phonons.run_pdos() first.

    Parameters
    ----------
    phonon : Phonopy
    ax : matplotlib Axes, optional
    colors : dict {species: color}, optional
        Overrides ssim.style.SPECIES_COLORS.
    legend : bool

    Returns
    -------
    ax
    """
    pdos = phonon.projected_dos
    if pdos is None:
        raise RuntimeError("Call ssim.phonons.run_pdos() first.")
    if ax is None:
        _, ax = plt.subplots(figsize=(1.5, 4))

    colors = {**SPECIES_COLORS, **(colors or {})}
    fallback = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])

    # Sum the DOS of all atoms of the same species
    indices = defaultdict(list)
    for i, symbol in enumerate(phonon.primitive.symbols):
        indices[symbol].append(i)

    for species, atoms in indices.items():
        dos = pdos.projected_dos[atoms].sum(axis=0)
        color = colors.get(species) or next(fallback)
        ax.plot(dos, pdos.frequency_points, color=color, lw=1.2,
                label=species)
        ax.fill_betweenx(pdos.frequency_points, 0, dos, color=color,
                         alpha=0.25, lw=0)

    ax.axhline(0, color="black", ls="--", lw=1)
    ax.set_xlabel("PDOS")
    ax.set_xlim(left=0)
    ax.set_xticks([])

    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1), frameon=False)
    return ax


def bands_and_pdos(phonon, labels, ylim=None, show_min=True):
    """
    Plot bands (left) and projected DOS (right) with a shared y axis.

    Call ssim.phonons.run_bands() and run_pdos() first.

    Returns
    -------
    fig, (ax_bands, ax_dos)
    """
    fig, (ax_bands, ax_dos) = plt.subplots(
        1, 2,
        figsize=(5, 4),
        sharey=True,
        gridspec_kw={"width_ratios": [3.2, 1], "wspace": 0.05},
    )
    plot_bands(phonon, labels, ax=ax_bands, show_min=show_min, legend=False)
    plot_pdos(phonon, ax=ax_dos, legend=False)

    # One legend on the right with species and the lowest frequency
    handles, names = ax_dos.get_legend_handles_labels()
    band_handles, band_names = ax_bands.get_legend_handles_labels()
    ax_dos.legend(handles + band_handles, names + band_names,
                  loc="upper left", bbox_to_anchor=(1.05, 1), frameon=False)

    if ylim is not None:
        ax_bands.set_ylim(*ylim)
    return fig, (ax_bands, ax_dos)


def plot_thermal(df):
    """
    Plot F, S and C_v against temperature in three panels.

    The three quantities have very different magnitudes in eV, so they
    get one panel each.

    Parameters
    ----------
    df : pd.DataFrame
        As returned by ssim.phonons.thermal_properties().

    Returns
    -------
    fig, axes
    """
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.3), sharex=True)
    columns = [
        ("free_energy_eV", r"$F_v$ (eV)"),
        ("entropy_eV_K", r"$S_v$ (meV/K)"),
        ("heat_capacity_eV_K", r"$C_v$ (meV/K)"),
    ]
    for ax, (column, ylabel) in zip(axes, columns):
        values = df[column]
        if column != "free_energy_eV":
            values = values * 1000  # eV/K -> meV/K, easier to read
        ax.plot(df["temperature_K"], values, color="#0073FF", lw=1.2)
        ax.axhline(0, color="black", ls="--", lw=0.8)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Temperature (K)")

    fig.tight_layout()
    return fig, axes


def plot_relaxation(df):
    """
    Plot how a relaxation converged, step by step.

    Panels: energy relative to the last step (meV/f.u.), max force
    (log scale), pressure and volume per formula unit.

    Parameters
    ----------
    df : pd.DataFrame
        As returned by ssim.vasp_io.read_relaxation().

    Returns
    -------
    fig, axes
    """
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4), sharex=True)
    (ax_energy, ax_force), (ax_pressure, ax_volume) = axes
    step = df["step"]
    style = {"color": "#0073FF", "lw": 1.2, "marker": "o", "ms": 2.5}

    energy = df["energy_per_fu_eV"]
    energy_mev = 1000 * (energy - energy.iloc[-1])
    ax_energy.plot(step, energy_mev, **style)
    ax_energy.set_ylabel(r"$E - E_\mathrm{final}$ (meV/f.u.)")

    ax_force.semilogy(step, df["max_force_eV_ang"], **style)
    ax_force.set_ylabel(r"Max force (eV/$\mathrm{\AA}$)")

    ax_pressure.plot(step, df["pressure_GPa"], **style)
    ax_pressure.axhline(0, color="black", ls="--", lw=0.8)
    ax_pressure.set_ylabel("Pressure (GPa)")

    ax_volume.plot(step, df["volume_per_fu_ang3"], **style)
    ax_volume.set_ylabel(r"Volume ($\mathrm{\AA}^3$/f.u.)")

    for ax in (ax_pressure, ax_volume):
        ax.set_xlabel("Ionic step")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.tight_layout()
    return fig, axes


def plot_energy_scans(df_scan, df_relax=None, ncols=4, ylim=None,
                      xlabel=None):
    """
    One panel per distortion: energy along the input amplitude, its minimum,
    and (optionally) the energy after relaxation.

    Parameters
    ----------
    df_scan : pd.DataFrame
        Columns tag, label, amplitude, dE_meV_atom, and either bands
        (legacy) or mode_index and direction_index (symmetry-adapted).
    df_relax : pd.DataFrame, optional
        Columns tag, space_group, dE_relaxed_meV_atom (NaN when the mode
        has no well).
    ncols : int
    ylim : (float, float), optional

    Returns
    -------
    fig, axes
    """
    tags = list(df_scan["tag"].unique())
    if not tags:
        raise ValueError("No energy scans to plot")
    nrows = math.ceil(len(tags) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(7, 2.1 * nrows + 0.6),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    relaxed = None if df_relax is None else df_relax.set_index("tag")

    for i, (ax, tag) in enumerate(zip(axes.flat, tags)):
        data = df_scan[df_scan["tag"] == tag].sort_values("amplitude")
        i_min = data["dE_meV_atom"].idxmin()

        ax.plot(data["amplitude"], data["dE_meV_atom"], color="C0", lw=1.3)
        ax.plot(data.loc[i_min, "amplitude"], data.loc[i_min, "dE_meV_atom"],
                "o", ms=4, color="C3", mec="white", mew=0.4, zorder=4)
        ax.axhline(0, color="0.45", lw=0.7, ls=":")

        result = "no well"
        if relaxed is not None and tag in relaxed.index:
            row = relaxed.loc[tag]
            if row["dE_relaxed_meV_atom"] == row["dE_relaxed_meV_atom"]:
                de = row["dE_relaxed_meV_atom"]
                result = format_space_group(row["space_group"])
                ax.axhline(de, color="C2", lw=1.1, ls="--")
                ax.annotate(f"{de:.1f}", xy=(0.97, de),
                            xycoords=("axes fraction", "data"),
                            xytext=(0, 3), textcoords="offset points",
                            ha="right", va="bottom", fontsize=7, color="C2",
                            annotation_clip=True, clip_on=True)

        label = format_label(data["label"].iloc[0])
        if "mode_index" in data:
            m = data["mode_index"].iloc[0]
            d = data["direction_index"].iloc[0]
            mode = f"{label} m{m} d{d}"
        else:
            mode = f"{label} {data['bands'].iloc[0]}"
        panel = string.ascii_lowercase[i] if i < 26 else str(i + 1)
        ax.set_title(
            f"({panel}) {mode} $\\rightarrow$ {result}",
            fontsize=8.5,
        )
        if ylim is not None:
            ax.set_ylim(*ylim)

    for ax in axes.flat[len(tags):]:
        ax.axis("off")

    if xlabel is None:
        xlabel = (r"Signed maximum displacement ($\AA$)"
                  if "mode_index" in df_scan else r"Phonopy input amplitude")
    fig.supxlabel(xlabel, fontsize=10)
    fig.supylabel(r"$\Delta E$ (meV/atom)", fontsize=10)
    handles = [
        Line2D([], [], color="C0", lw=1.3, label="Single point energy"),
        Line2D([], [], marker="o", color="none", mfc="C3", mec="C3", ms=4,
               label="Scan minimum"),
        Line2D([], [], color="C2", lw=1.1, ls="--", label="Relaxed energy"),
        Line2D([], [], color="0.45", lw=0.7, ls=":", label="Reference"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, axes


def format_space_group(space_group):
    """
    Format subscripts of a space-group symbol for matplotlib.

    Example: "P2_1/c (14)" -> "P2$_{1}$/c (14)"
    """
    return re.sub(r"_(\d+)", r"$_{\1}$", str(space_group))


def _flatten_labels(labels):
    """
    Turn nested path labels into one tick label per boundary.

    Works with branches or with seekpath segment pairs:
    [[GAMMA, X, U], [K, GAMMA]]   -> [Γ, X, U|K, Γ]
    [[GAMMA, X], [X, U], [K, GAMMA]] -> [Γ, X, U|K, Γ]
    """
    if isinstance(labels, str) or isinstance(labels[0], str):
        labels = [labels]  # one flat branch

    tick_labels = []
    previous = None  # raw label at the end of the last branch
    for branch in labels:
        formatted = [format_label(label) for label in branch]
        if not tick_labels:
            tick_labels.extend(formatted)
        elif branch[0] == previous:
            # Continuous path: the shared point already has its tick
            tick_labels.extend(formatted[1:])
        else:
            # Discontinuity: both points share one x
            tick_labels[-1] = f"{tick_labels[-1]}|{formatted[0]}"
            tick_labels.extend(formatted[1:])
        previous = branch[-1]
    return tick_labels

def _path_ticks(reference):
    """Tick positions: the start of each segment and the end of the last.

    At a discontinuity phonopy starts the next segment at the same
    distance where the previous one ended, so that x appears only once.
    """
    return [d[0] for d in reference] + [reference[-1][-1]]


def plot_distance_matrix(
    matrix: pd.DataFrame,
    ax=None,
    title: str = "",
    label: str = "",
    fmt: str = ".4f",
    cmap: str = "viridis",
):
    """Plot a pairwise distance matrix."""

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        square=True,
        ax=ax,
        cbar_kws={"label": label},
    )

    ax.set_title(title)

    return ax

def plot_fp_overlay(
    fp_a,
    fp_b,
    comparator: OFPComparator,
    label_a: str = "A",
    label_b: str = "B",
    ncols: int = 4,
    title: str | None = None,
):
    """Overlay Oganov fingerprints, one panel per species pair."""

    keys = sorted(fp_a.keys())
    nrows = int(np.ceil(len(keys) / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3 * ncols, 2.2 * nrows),
        sharex=True,
        squeeze=False,
        constrained_layout=True,
    )

    for i, (ax, key) in enumerate(zip(axes.flat, keys)):

        r = (np.arange(len(fp_a[key])) + 1) * comparator.binwidth

        ax.plot(r, fp_a[key], label=label_a)
        ax.plot(r, fp_b[key], "--", label=label_b)
        ax.axhline(0, color="grey", lw=0.3)

        symbol_a, symbol_b = map(chemical_symbols.__getitem__, key)
        ax.set_title(f"{symbol_a}–{symbol_b}")

        if i % ncols == 0:
            ax.set_ylabel(r"$F_{AB}(r)$")

        if i + ncols >= len(keys):
            ax.set_xlabel(r"$r$ (Å)")

    for ax in axes.flat[len(keys):]:
        ax.axis("off")

    axes.flat[0].legend(fontsize=8)

    if title is not None:
        fig.suptitle(title)

    return fig