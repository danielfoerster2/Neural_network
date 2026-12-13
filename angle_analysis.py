#!/usr/bin/env python3

import os
import pickle
import sys

import matplotlib               as mpl
import matplotlib.pyplot        as plt
import numpy                    as np

from matplotlib.lines           import Line2D
from matplotlib.patches         import Patch
from matplotlib.ticker          import MultipleLocator, AutoMinorLocator, MaxNLocator
from scipy.sparse               import coo_matrix
from scipy.sparse.csgraph       import connected_components, breadth_first_order
from scipy.spatial              import cKDTree
from scipy.stats                import binned_statistic, binned_statistic_2d
from sklearn.model_selection    import train_test_split



##################
### PARAMETERS ###
##################

TRAINING_SIZE = 0.8
VALIDATION_SIZE = 0.1
TEST_SIZE = 0.1
PARAMETERS = ["n_atoms", "composition", "coreshell_index"]
DIR_NAME = "resnet50_muon"


#############
### STYLE ###
#############

FIG_RECT = (6.0, 4.6)
FIG_WIDE = (10.5, 4.4)
FIG_SQUARE = (4.6, 4.6)
BLUE = "#4C72B0"
ORANGE = "#DD8452"
RED = "#C44E52"
DARK_BLUE = "#2E5A87"

mpl.rcParams.update({
    # Fonts
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.cal": "sans",
    #"axes.labelsize": 12,
    "axes.labelsize": 15,
    #"xtick.labelsize": 10,
    #"ytick.labelsize": 10,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 10,
    # Frame and ticks
    "axes.linewidth": 0.7,
    "axes.edgecolor": "0.2",
    "axes.labelpad": 4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    # Legend
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.8",
    "legend.fancybox": False,
    # Lines
    "lines.linewidth": 1.5,
    # Output
    "figure.constrained_layout.use": True,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

def add_minor_ticks(ax, x=True, y=True):
    if x:
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if y:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

def dot_handle(color, label):
    """ Opaque legend marker (the scatter itself is semi-transparent) """
    return Line2D([], [], marker='o', ls="none", ms=5, mfc=color, mec="none", label=label)


#################
### FUNCTIONS ###
#################

def largest_cluster(pos, box, cutoff=1.5 * 2.889):
    n = len(pos)
    pos = np.mod(pos, box)
    pos[pos >= box] = 0.0
    pairs = cKDTree(pos, boxsize=box).query_pairs(cutoff, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    _, labels = connected_components(graph, directed=False)
    keep = np.flatnonzero(labels == np.argmax(np.bincount(labels)))
    order, pred = breadth_first_order(graph, keep[0], directed=False)
    unwrapped = np.zeros_like(pos)
    unwrapped[order[0]] = pos[order[0]]
    for i in order[1:]:
        d = pos[i] - pos[pred[i]]
        unwrapped[i] = unwrapped[pred[i]] + d - box * np.rint(d / box)
    return keep, unwrapped[keep]



############
### PLOT ###
############

def cs_vs_angle(alpha, y_true, err):
    order = np.argsort(err[:, 2])
    fig, ax = plt.subplots(figsize=FIG_RECT)
    sc = ax.scatter(alpha[order], y_true[order, 2], c=err[order, 2], cmap='viridis', s=4, edgecolor='none', rasterized=True)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
    cbar.set_label('Error on coreshell index prediction', labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    ax.set_xlabel("Angle between COM axis and z-axis (degrees)")
    ax.set_ylabel('True core-shell index')
    ax.set_xlim(0, 90)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    add_minor_ticks(ax, x=False)
    plt.savefig("cs_vs_angle.png")
    plt.close()


def error_vs_angle_hist2d(alpha, err):
    e = err[:, 2]
    zoom = e < 0.2
    
    fig, ax = plt.subplots(2, 2, figsize=(12, 9.8), sharex=True)
    bins = 90
    H, xedges, yedges = np.histogram2d(alpha, e, bins=bins, range=[[0, 90], [e.min(), e.max()]])
    norm = mpl.colors.Normalize(vmin=0)
    label = 'Number of images'
    cm = mpl.colormaps['viridis'].copy()
    cm.set_bad(color="#f2f2f2")
    mesh = ax[0, 0].pcolormesh(xedges, yedges, np.ma.masked_invalid(H).T, cmap=cm, norm=norm, shading="flat", rasterized=True)
    cbar = fig.colorbar(mesh, ax=ax[0, 0], pad=0.02, fraction=0.05)
    cbar.set_label(label, labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    ax[0, 0].set_ylabel(r"Error on coreshell index prediction $\left| \hat{y} - y \right|$")
    ax[0, 0].set_xlim(0, 90)
    ax[0, 0].xaxis.set_major_locator(MultipleLocator(10))
    add_minor_ticks(ax[0, 0], x=False)
    
    col_max = H.max(axis=1, keepdims=True)
    H = np.divide(H, col_max, out=np.full_like(H, np.nan), where=col_max > 0)
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    label = 'Normalized density per column'
    cm = mpl.colormaps['viridis'].copy()
    cm.set_bad(color="#f2f2f2")
    mesh = ax[1, 0].pcolormesh(xedges, yedges, np.ma.masked_invalid(H).T, cmap=cm, norm=norm, shading="flat", rasterized=True)
    cbar = fig.colorbar(mesh, ax=ax[1, 0], pad=0.02, fraction=0.05)
    cbar.set_label(label, labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    ax[1, 0].set_xlabel("Angle between COM axis and z-axis (degrees)")
    ax[1, 0].set_ylabel(r"Error on coreshell index prediction $\left| \hat{y} - y \right|$")
    ax[1, 0].set_xlim(0, 90)
    ax[1, 0].xaxis.set_major_locator(MultipleLocator(10))
    add_minor_ticks(ax[1, 0], x=False)
    
    bins = 45
    alpha = alpha[zoom]
    e = e[zoom]
    H, xedges, yedges = np.histogram2d(alpha, e, bins=bins, range=[[0, 90], [e.min(), e.max()]])
    norm = mpl.colors.Normalize(vmin=0)
    label = 'Number of images'
    cm = mpl.colormaps['viridis'].copy()
    cm.set_bad(color="#f2f2f2")
    mesh = ax[0, 1].pcolormesh(xedges, yedges, np.ma.masked_invalid(H).T, cmap=cm, norm=norm, shading="flat", rasterized=True)
    cbar = fig.colorbar(mesh, ax=ax[0, 1], pad=0.02, fraction=0.05)
    cbar.set_label(label, labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    ax[0, 1].set_xlim(0, 90)
    ax[0, 1].xaxis.set_major_locator(MultipleLocator(10))
    add_minor_ticks(ax[0, 1], x=False)
        
    col_max = H.max(axis=1, keepdims=True)
    H = np.divide(H, col_max, out=np.full_like(H, np.nan), where=col_max > 0)
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    label = 'Normalized density per column'
    cm = mpl.colormaps['viridis'].copy()
    cm.set_bad(color="#f2f2f2")
    mesh = ax[1, 1].pcolormesh(xedges, yedges, np.ma.masked_invalid(H).T, cmap=cm, norm=norm, shading="flat", rasterized=True)
    cbar = fig.colorbar(mesh, ax=ax[1, 1], pad=0.02, fraction=0.05)
    cbar.set_label(label, labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    ax[1, 1].set_xlabel("Angle between COM axis and z-axis (degrees)")
    ax[1, 1].set_xlim(0, 90)
    ax[1, 1].xaxis.set_major_locator(MultipleLocator(10))
    add_minor_ticks(ax[1, 1], x=False)
        
    plt.savefig("error_vs_angle_hist2d.png")
    plt.close()

        
def plot_mean_error_vs_angle_hist(alpha, err):
    width = 10
    edges = np.arange(0, 90 + width, width)
    e = err[:, 2]
    mean_err, _, _ = binned_statistic(alpha, e, statistic='mean', bins=edges)
    std, _, _ = binned_statistic(alpha, e, statistic='std', bins=edges)
    counts, _, _ = binned_statistic(alpha, e, statistic='count', bins=edges)
    counts = counts.astype(int)
    sem = np.divide(std, np.sqrt(counts), out=np.full(len(counts), np.nan), where=counts > 0)
    
    i_best = np.nanargmin(mean_err)
    colors = [BLUE] * len(mean_err)
    #colors[i_best] = RED
    ymax = 1.25 * np.nanmax(mean_err + sem)
    
    fig, ax = plt.subplots(figsize=FIG_RECT)
    bars = ax.bar(edges[:-1], mean_err, width=width, align="edge", color=colors, edgecolor="white", lw=0.6, yerr=sem, capsize=3, ecolor="0.15", error_kw=dict(lw=1))
    ax.set_ylim(0, ymax)
    for rect, m, s , n in zip(bars, mean_err, sem, counts):
        if np.isnan(m):
            continue
        txt = f"{m:.3f}\n\n{n}\n data"
        x = rect.get_x() + rect.get_width() / 2
        if m >= 0.18 * ymax:
            ax.text(x, m / 2, txt, ha='center', va='center', fontsize=10, color='white', fontweight='bold')
        else:
            ax.text(x, m + 0.01 * ymax, txt, ha='center', va='bottom', fontsize=10, color='0.2')
    ax.set_xlabel("Angle between COM axis and z-axis (degrees)")
    ax.set_ylabel(r"Mean absolute error on core-shell index $\left| \hat{y} - y \right|$")
    ax.set_xlim(0, 90)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    add_minor_ticks(ax, x=False)
    #ax.legend(handles=[Patch(color=BLUE, label=f"Angle interval ({width}°)"),
    #                   Patch(color=RED, label="Minimum mean error")], loc='upper right')
    plt.savefig("mean_error_vs_angle.png")
    plt.close()


def plot_mean_error_vs_angle_hist2(alpha, err):
    width = 10
    edges = np.arange(0, 90 + width, width)
    e = err[:, 2]
    mean_err, _, _ = binned_statistic(alpha, e, statistic='mean', bins=edges)
    std, _, _ = binned_statistic(alpha, e, statistic='std', bins=edges)
    counts, _, _ = binned_statistic(alpha, e, statistic='count', bins=edges)
    counts = counts.astype(int)
    sem = np.divide(std, np.sqrt(counts), out=np.full(len(counts), np.nan), where=counts > 0)

    colors = [BLUE] * len(mean_err)
    ymax = 1.35 * np.nanmax(mean_err + sem)

    fig, ax = plt.subplots(figsize=FIG_RECT)
    bars = ax.bar(edges[:-1], mean_err, width=width, align="edge", color=colors, edgecolor="white",
                  lw=0.6, yerr=sem, capsize=3, ecolor="0.15", error_kw=dict(lw=1))
    ax.set_ylim(0, ymax)

    for rect, m, s, n in zip(bars, mean_err, sem, counts):
        if np.isnan(m):
            continue
        x = rect.get_x() + rect.get_width() / 2
        top = m + (0 if np.isnan(s) else s)

        # Mean value (horizontal), just above the error bar
        ax.text(x, top + 0.015 * ymax, f"{m:.3f}", ha='center', va='bottom',
                fontsize=10, color='0.2', fontweight='bold')

        # Number of data points (vertical)
        txt = f"n = {n}"
        if m >= 0.25 * ymax:   # tall bar: inside, at the base
            ax.text(x, 0.02 * ymax, txt, ha='center', va='bottom', rotation=90,
                    fontsize=9, color='white', fontweight='bold')
        else:                  # short bar: above the mean value
            ax.text(x, top + 0.075 * ymax, txt, ha='center', va='bottom', rotation=90,
                    fontsize=9, color='0.2')

    ax.set_xlabel("Angle between COM axis and z-axis (degrees)")
    ax.set_ylabel(r"Mean absolute error on core-shell index $\left| \hat{y} - y \right|$")
    ax.set_xlim(0, 90)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    add_minor_ticks(ax, x=False)
    plt.savefig("mean_error_vs_angle2.png")
    plt.close()


def error_map_angle_vs_cs(alpha, y_true, err):
    n_alpha = 18
    n_cs = 20
    min_count = 5
    e = err[:, 2]
    cs = y_true[:, 2]
    xbins = np.linspace(0, 90, n_alpha + 1)
    ybins = np.linspace(cs.min(), cs.max(), n_cs + 1)
    
    mean_err, _, _, _ = binned_statistic_2d(alpha, cs, e, statistic='mean', bins=[xbins, ybins])
    counts, _, _, _ = binned_statistic_2d(alpha, cs, e, statistic='count', bins=[xbins, ybins])
    mean_err = np.where(counts >= min_count, mean_err, np.nan)
    
    fig, ax = plt.subplots(figsize=FIG_RECT)
    cm = mpl.colormaps['viridis'].copy()
    cm.set_bad(color="#f2f2f2")
    mesh = ax.pcolormesh(xbins, ybins, np.ma.masked_invalid(mean_err).T, cmap=cm, shading="flat", rasterized=True)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.05)
    cbar.set_label(r"Mean error on core-shell index prediction $\left| \hat{y} - y \right|$", labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    ax.set_xlabel("Angle between COM axis and z-axis (degrees)")
    ax.set_ylabel("True core-shell index")
    ax.set_xlim(0, 90)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    add_minor_ticks(ax, x=False)
    plt.savefig("error_map_angle_vs_cs.png")
    plt.close()


def coreshell_predictions_small_vs_large(y_true, y_pred, alpha, small=10, large=95):
    x = y_true[:, 2]
    y = y_pred[:, 2]
    e = np.abs(y - x)
    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    pad = 0.02 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    m_small = alpha < small
    m_large = alpha > large
    fig, axes = plt.subplots(1, 2, figsize=FIG_WIDE, sharex=True, sharey=True)
    groups = [(BLUE, m_small, f"Angle < {small}°"),
              (ORANGE, m_large, rf"Angle > {large}°")]
    for ax, (color, m, name) in zip(axes, groups):
        ax.plot([lo, hi], [lo, hi], c=RED, ls='--', lw=1.2, zorder=1)
        ax.scatter(x, y, c="0.85", s=3, edgecolor='none', rasterized=True, zorder=2)
        ax.scatter(x[m], y[m], c=color, s=4, edgecolor='white', linewidth=0.3, zorder=3,
                   label=f"{name} (n={m.sum()})")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect('equal', adjustable='box')
        add_minor_ticks(ax)
        ax.set_xlabel('True core-shell index')
        ax.text(0.05, 0.9, f"{name} (n={m.sum()})", transform=ax.transAxes, fontsize=10, color=color, fontweight='bold', va='top', ha='left')
        #ax.legend(loc='upper left')
    axes[0].set_ylabel('Predicted core-shell index')
    plt.savefig("predictions_coreshell_small_vs_large.png")
    plt.close()
    
    
def coreshell_predictions_vs_angle(y_true, y_pred, alpha, err):
    x = y_true[:, 2]
    y = y_pred[:, 2]
    #e = np.abs(y - x)
    small = 10
    large = 89
    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    pad = 0.02 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    m_small = alpha < small
    m_large = alpha > large
    
    fig = plt.figure(figsize=(15.5, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.2])
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1], sharex=ax_a, sharey=ax_a)
    ax_c = fig.add_subplot(gs[2])
    
    groups = [(ax_a, BLUE, m_small, f"Angle < {small}°"),
              (ax_b, ORANGE, m_large, rf"Angle > {large}°")]
    for ax, color, m, name in groups:
        ax.plot([lo, hi], [lo, hi], c=RED, ls='--', lw=1.2, zorder=1)
        ax.scatter(x, y, c="0.85", s=3, edgecolor='none', rasterized=True, zorder=2)
        ax.scatter(x[m], y[m], c=color, s=4, edgecolor='white', linewidth=0.3, zorder=3,
                   label=f"{name} (n={m.sum()})")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect('equal', adjustable='box')
        add_minor_ticks(ax)
        ax.set_xlabel('True core-shell index')
        ax.text(0.05, 0.9, f"{name} (n={m.sum()})", transform=ax.transAxes, fontsize=15, color=color, fontweight='bold', va='top', ha='left', bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85), zorder=5)
        #ax.legend(loc='upper left')
    ax_a.set_ylabel('Predicted core-shell index')
    ax_b.tick_params(labelleft=False)
    
    n_alpha = 18
    n_cs = 20
    min_count = 5
    e = err[:, 2]
    #cs = y_true[:, 2]
    xbins = np.linspace(0, 90, n_alpha + 1)
    ybins = np.linspace(x.min(), x.max(), n_cs + 1)
    
    mean_err, _, _, _ = binned_statistic_2d(alpha, x, e, statistic='mean', bins=[xbins, ybins])
    counts, _, _, _ = binned_statistic_2d(alpha, x, e, statistic='count', bins=[xbins, ybins])
    mean_err = np.where(counts >= min_count, mean_err, np.nan)
    
    #fig, ax = plt.subplots(figsize=FIG_RECT)
    cm = mpl.colormaps['viridis'].copy()
    cm.set_bad(color="#f2f2f2")
    mesh = ax_c.pcolormesh(xbins, ybins, np.ma.masked_invalid(mean_err).T, cmap=cm, shading="flat", rasterized=True)
    ax_c.set_xlim(0, 90)
    ax_c.set_ylim(ybins[0], ybins[-1])
    ax_c.set_box_aspect(1)
    ax_c.xaxis.set_major_locator(MultipleLocator(10))
    add_minor_ticks(ax_c, x=False)
    ax_c.set_xlabel("Angle between COM axis and z-axis (degrees)")
    ax_c.set_ylabel("True core-shell index")
    cbar = fig.colorbar(mesh, ax=ax_c, pad=0.03, fraction=0.046, shrink=0.8)
    cbar.set_label(r"Mean error $\left| \hat{y} - y \right|$", labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)

    
    plt.savefig("predictions_coreshell_vs_angle.png")
    plt.close()
    


    
###############
### PROGRAM ###
###############

def main():
    data_hrtem = np.load("all_data.npy", mmap_mode="r")
    meta = np.load("meta.npy")
    if len(meta) != len(data_hrtem):
        sys.exit(f"Error: meta.npy ({len(meta)} records) and all_data.npy ({len(data_hrtem)}) do not match; run load_data.py again")

    groups = meta["id_sim"] // 10
    train_groups, test_groups = train_test_split(np.unique(groups), train_size=TRAINING_SIZE, random_state=42)
    val_groups, test_groups = train_test_split(test_groups, train_size=round(VALIDATION_SIZE / (VALIDATION_SIZE + TEST_SIZE), 2), random_state=42)
    test_idx = np.flatnonzero(np.isin(groups, test_groups))

    y = np.column_stack([meta[p] for p in PARAMETERS]).astype(np.float32)

    if os.path.exists(f"{DIR_NAME}/data_angle.npy"):
        angle_data = np.load(f"{DIR_NAME}/data_angle.npy") # Load precomputed angles if they exist
    else:
        id_sim = meta["id_sim"][test_idx]
        n_digits = np.floor(np.log10(id_sim)).astype(np.int64) + 1
        power = 10 ** (n_digits - 1)
        sub_database = id_sim // power # Get the sub-database number (e.g., 1 for Dataset1, 2 for Dataset2, etc.)
        id_initial = id_sim % power # Get the initial ID within the sub-database
        snapshot = id_initial // 10 + 1 # Get the snapshot number (id_sim = 0 => snapshot = 1.xyz) 
        # In HRTEM code: id_sim = (id_sim-1) * 10 + i - 1 (i=rotation index and 10 is the number of rotations per snapshot) 
    
        key = sub_database * 10**6 + snapshot # Create a unique key for each (sub_database, snapshot) pair to group them together (because the same snapshot can appear many times due to rotations)
        _, inverse = np.unique(key, return_inverse=True) # inverse give the index in the unique array for each element in key (unique, inverse = np.unique(key, reverse=True))
        order = np.argsort(inverse, kind='stable') # Give the order of indices that would sort the inverse array (kind='stable' to keep the order of equal elements)
        members_list = np.split(order, np.cumsum(np.bincount(inverse))[:-1]) # bincount counts the number of occurrences of each snapshot, cumsum gives the cumulative sum (we remove the last element) and split will separate each snapshot group
        # members_list is a list of arrays, each arrays contains the indices of the images in test_idx that belong to the same snapshot group (same sub_database and snapshot)

        n_atoms_test = meta["n_atoms"][test_idx]        
        angle = np.zeros(len(test_idx))
        phi = meta["phi"][test_idx]
        theta = meta["theta"][test_idx]
        psi = meta["psi"][test_idx]
        
        for members in members_list:
            database = sub_database[members[0]]
            snap = snapshot[members[0]]
            with open(f"/home/victor/Data/MD_Data/AgCo/Dataset{database}/XYZ/{snap}.xyz", "r") as f:
                n_atoms = int(f.readline())
                comment = f.readline()
                index1 = comment.index('Lattice="') + len('Lattice="')
                index2 = comment.index('"', index1)
                lattice = np.array(comment[index1:index2].split(), dtype=float)
                box = np.array([lattice[0], lattice[4], lattice[8]])
                pos = np.zeros((n_atoms, 3))
                rows = [f.readline().split() for _ in range(n_atoms)]
            species = np.array([r[0] for r in rows])
            pos = np.array([r[1:4] for r in rows], dtype=float)
            keep, pos = largest_cluster(pos, box)
            species = np.array(species)[keep]

            n_meta = np.unique(n_atoms_test[members])
            if len(n_meta) != 1 or len(keep) != n_meta[0]:
                sys.exit(f"Warning: Snapshot {snap} in Dataset{database} has {len(keep)} atoms in the largest cluster, but {n_meta[0]} atoms in meta.npy")
            
            mass_center_nat1 = np.mean(pos[np.where(species == 'Ag')], axis=0)
            mass_center_nat2 = np.mean(pos[np.where(species == 'Co')], axis=0)
            v = mass_center_nat2 - mass_center_nat1

            for j in members:
                cp = np.cos(phi[j])
                sp = np.sin(phi[j])
                ct = np.cos(theta[j])
                st = np.sin(theta[j])
                cs = np.cos(psi[j])
                ss = np.sin(psi[j])
                rot_matrix = np.array([
                    [cp*ct*cs - sp*ss,  -cp*ct*ss - sp*cs,  cp*st], 
                    [sp*ct*cs + cp*ss,  -sp*ct*ss + cp*cs,  sp*st], 
                    [-st*cs,            st*ss,              ct]
                ])
                v_rotated = v @ rot_matrix.T
                cos_alpha = np.abs(np.dot(v_rotated, [0, 0, 1])) / np.linalg.norm(v_rotated)
                angle[j] = np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0)))
        
        angle_data = np.zeros(len(test_idx), dtype=[('id_sim', int), ('n_atoms', int), ('composition', float), ('coreshell_index', float), ('angle', float)])
        angle_data['id_sim'] = meta["id_sim"][test_idx]
        angle_data['n_atoms'] = meta["n_atoms"][test_idx]
        angle_data['composition'] = meta["composition"][test_idx]
        angle_data['coreshell_index'] = meta["coreshell_index"][test_idx]
        angle_data['angle'] = angle
        np.save(f"{DIR_NAME}/data_angle.npy", angle_data)
        

    y_pred = pickle.load(open(f"{DIR_NAME}/predictions.pkl", "rb"))
    y_true = y[test_idx]
    err = np.abs(y_pred - y_true)
    
    cs_vs_angle(angle_data['angle'], y_true, err)
    error_vs_angle_hist2d(angle_data['angle'], err)
    plot_mean_error_vs_angle_hist(angle_data['angle'], err)
    error_map_angle_vs_cs(angle_data['angle'], y_true, err)
    coreshell_predictions_small_vs_large(y_true, y_pred, angle_data['angle'], small=10, large=89)
    coreshell_predictions_vs_angle(y_true, y_pred, angle_data['angle'], err)

    plot_mean_error_vs_angle_hist2(angle_data['angle'], err)
    
    
if __name__ == "__main__":
    main()
    
    
