#!/usr/bin/env python3

import pickle
import sys

import matplotlib           as mpl
import matplotlib.pyplot    as plt
import numpy                as np
import pandas               as pd

from matplotlib.lines           import Line2D
from matplotlib.ticker          import MaxNLocator, AutoMinorLocator
from scipy.stats                import binned_statistic, binned_statistic_2d
from sklearn.metrics            import r2_score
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
    "axes.labelsize": 15,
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



############
### PLOT ###
############

def plot_training_loss(history, log_scale=False):
    fig, ax = plt.subplots(figsize=FIG_RECT)
    epochs = np.arange(1, len(history) + 1)
    ax.plot(epochs, history["loss"], c=BLUE, lw=1.5, label='Training')
    ax.plot(epochs, history["val_loss"], c=ORANGE, lw=1.5, label='Validation')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE')
    ax.set_axisbelow(True)
    if log_scale:
        ax.set_yscale('log')
        add_minor_ticks(ax, y=False)
    else:
        add_minor_ticks(ax)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    #ax.legend(loc='upper right')
    if log_scale:
        plt.savefig("training_loss_log.png") 
    else:
        plt.savefig("training_loss.png")
    plt.close()


def predictions(y_true, y_pred, corr_coeff):
    
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
    
    x = y_true[:,0]
    y = y_pred[:,0]
    r2 = corr_coeff[0]
    lims = (np.min([np.min(x), np.min(y), 0]), np.max([np.max(x), np.max(y), 5000]))
    pad = 0.02 * (lims[1] - lims[0])
    lo, hi = lims[0] - pad, lims[1] + pad
    ax[0].plot([lo, hi], [lo, hi], c=RED, ls='--', lw=1.2, zorder=1)
    ax[0].scatter(x, y, c=BLUE, s=4, alpha=.25, edgecolor='none', rasterized=True, zorder=2)
    ax[0].text(0.04, 0.96, rf"$R^2$ = {r2:.3f}", transform=ax[0].transAxes, ha='left', va='top', fontsize=15)
    ax[0].set_xlim(lo, hi)
    ax[0].set_ylim(lo, hi)
    ax[0].set_aspect('equal', adjustable='box')
    ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    add_minor_ticks(ax[0])
    ax[0].set_xlabel(f'True number of atoms')
    ax[0].set_ylabel(f'Predicted number of atoms')
    
    x = y_true[:,1]
    y = y_pred[:,1]
    r2 = corr_coeff[1]
    lims = (min(x.min(), y.min(), 0), max(x.max(), y.max(), 1))
    pad = 0.02 * (lims[1] - lims[0])
    lo, hi = lims[0] - pad, lims[1] + pad
    ax[1].plot([lo, hi], [lo, hi], c=RED, ls='--', lw=1.2, zorder=1)
    ax[1].scatter(x, y, c=BLUE, s=4, alpha=.25, edgecolor='none', rasterized=True, zorder=2)
    ax[1].text(0.04, 0.96, rf"$R^2$ = {r2:.3f}", transform=ax[1].transAxes, ha='left', va='top', fontsize=15)
    ax[1].set_xlim(lo, hi)
    ax[1].set_ylim(lo, hi)
    ax[1].set_aspect('equal', adjustable='box')
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    add_minor_ticks(ax[1])
    ax[1].set_xlabel(f'True composition')
    ax[1].set_ylabel(f'Predicted composition')
    
    x = y_true[:,2]
    y = y_pred[:,2]
    r2 = corr_coeff[2]
    lims = (min(x.min(), y.min(), -0.5), max(x.max(), y.max(), 2))
    pad = 0.02 * (lims[1] - lims[0])
    lo, hi = lims[0] - pad, lims[1] + pad
    ax[2].plot([lo, hi], [lo, hi], c=RED, ls='--', lw=1.2, zorder=1)
    ax[2].scatter(x, y, c=BLUE, s=4, alpha=.25, edgecolor='none', rasterized=True, zorder=2)
    ax[2].text(0.04, 0.96, rf"$R^2$ = {r2:.3f}", transform=ax[2].transAxes, ha='left', va='top', fontsize=15)
    ax[2].set_xlim(lo, hi)
    ax[2].set_ylim(lo, hi)
    ax[2].set_aspect('equal', adjustable='box')
    ax[2].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[2].yaxis.set_major_locator(MaxNLocator(integer=True))
    add_minor_ticks(ax[2])
    ax[2].set_xlabel(f'True core-shell index')
    ax[2].set_ylabel(f'Predicted core-shell index')

    plt.savefig("predictions.png")
    plt.close()
    

def error_size_predictions(y_true, err):
    size = y_true[:, 0]
    n_bins = 50
    rel_err = np.abs(err[:, 0] / size) * 100
    lo, hi = np.min([size.min(), 0]), np.max([size.max(), 5000])
    
    mean_bin, edges, _ = binned_statistic(size, rel_err, statistic='mean', bins=n_bins, range=(lo, hi))
    mean_all = rel_err.mean()
    
    fig, ax = plt.subplots(figsize=FIG_RECT)
    ax.bar(edges[:-1], mean_bin, width=np.diff(edges), align='edge', color=BLUE, alpha=0.9, edgecolor='white', lw=0.4, label='Binned mean relative error')
    ax.axhline(mean_all, c=RED, ls='--', lw=1.4, label=f'Mean relative error = {mean_all:.2f}%')
    ax.set_xlim(lo, hi)
    ax.margins(y=0.05)
    ax.set_xlabel('True number of atoms')
    ax.set_ylabel('Mean relative error (%)')
    add_minor_ticks(ax)
    #ax.legend(loc='upper right')
    plt.savefig("error_size_predictions.png")
    plt.close()
    

def coreshell_predictions_size_sample(y_true, y_pred, y_true_real, y_pred_real):
    
    size_ranges = [(0, 500), (2225, 2775), (4500, 5000)]
    rows = [("Full test set", y_true, y_pred), ("Realistic subset", y_true_real, y_pred_real)]
    cmap = mpl.colormaps["viridis"]
    rng = np.random.default_rng(seed=42)

    lims = (np.min([y_true[:,2].min(), -0.5]), np.max([y_true[:,2].max(), 2]))
    pad = 0.02 * (lims[1] - lims[0])
    lo, hi = lims[0] - pad, lims[1] + pad
    
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.2), sharex=True, sharey=True)
    for i, (row_label, yt, yp) in enumerate(rows):
        for j, (smin, smax) in enumerate(size_ranges):
            a = ax[i][j]
            mask = (yt[:, 0] >= smin) & (yt[:, 0] <= smax)
            x = yt[mask]
            y = yp[mask]
            perm = rng.permutation(len(x))
            x = x[perm]
            y = y[perm]
            r2 = r2_score(x[:,2], y[:,2]) if len(x) >= 2 else np.nan
            
            a.plot([lo, hi], [lo, hi], c="lightgray", ls='--', lw=1.2, zorder=1)
            a.scatter(x[:,2], y[:,2], c=x[:,1], cmap=cmap, vmin=0, vmax=1, s=4, alpha=.25, edgecolor='none', rasterized=True, zorder=2)
            a.text(0.04, 0.96, rf"$R^2$ = {r2:.3f}", transform=a.transAxes, ha='left', va='top', fontsize=15)
            a.set_xlim(lo, hi)
            a.set_ylim(lo, hi)
            a.set_aspect('equal', adjustable='box')
            a.xaxis.set_major_locator(MaxNLocator(integer=True))
            a.yaxis.set_major_locator(MaxNLocator(integer=True))
            add_minor_ticks(a)
            if i == 0:
                a.set_title(f"{smin}\u2013{smax} atoms")
            if i ==len(rows) - 1:
                a.set_xlabel('True core-shell index')
            if j == 0:
                a.set_ylabel(f'{row_label}\nPredicted core-shell index')
    mappable = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=0, vmax=1))
    cbar = fig.colorbar(mappable, ax=ax.ravel().tolist(), pad=0.02, fraction=0.03)
    cbar.set_label('Composition', labelpad=8)
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cbar.ax.set_yticklabels(['0.0', '0.25', '0.5', '0.75', '1.0'])
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    plt.savefig("predictions_coreshell_vs_composition.png")
    plt.close()
    
    
def coreshell_predictions_size_sample_v2(y_true, y_pred, y_true_real, y_pred_real):
    
    size_ranges = [50, 2500, 4950]
    rows = [("Full test set", y_true, y_pred), ("Realistic subset", y_true_real, y_pred_real)]
    cmap = mpl.colormaps["viridis"]
    rng = np.random.default_rng(seed=42)

    lims = (np.min([y_true[:,2].min(), -0.5]), np.max([y_true[:,2].max(), 2]))
    pad = 0.02 * (lims[1] - lims[0])
    lo, hi = lims[0] - pad, lims[1] + pad
    atoms_error = 50  # ±50 atoms for the size ranges
    
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.2), sharex=True, sharey=True)
    for i, (row_label, yt, yp) in enumerate(rows):
        for j in range(len(size_ranges)):
            a = ax[i][j]
            mask = (yt[:, 0] >= size_ranges[j] - atoms_error) & (yt[:, 0] <= size_ranges[j] + atoms_error)
            x = yt[mask]
            y = yp[mask]
            perm = rng.permutation(len(x))
            x = x[perm]
            y = y[perm]
            r2 = r2_score(x[:,2], y[:,2]) if len(x) >= 2 else np.nan
            
            a.plot([lo, hi], [lo, hi], c="lightgray", ls='--', lw=1.2, zorder=1)
            a.scatter(x[:,2], y[:,2], c=x[:,1], cmap=cmap, vmin=0, vmax=1, s=4, alpha=.25, edgecolor='none', rasterized=True, zorder=2)
            a.text(0.04, 0.96, rf"$R^2$ = {r2:.3f}", transform=a.transAxes, ha='left', va='top', fontsize=15)
            a.set_xlim(lo, hi)
            a.set_ylim(lo, hi)
            a.set_aspect('equal', adjustable='box')
            a.xaxis.set_major_locator(MaxNLocator(integer=True))
            a.yaxis.set_major_locator(MaxNLocator(integer=True))
            add_minor_ticks(a)
            if i == 0:
                a.set_title(rf"{size_ranges[j]} $\pm$ {atoms_error} atoms")
            if i ==len(rows) - 1:
                a.set_xlabel('True core-shell index')
            if j == 0:
                a.set_ylabel(f'{row_label}\nPredicted core-shell index')
    mappable = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=0, vmax=1))
    cbar = fig.colorbar(mappable, ax=ax.ravel().tolist(), pad=0.02, fraction=0.03)
    cbar.set_label('Composition', labelpad=8)
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cbar.ax.set_yticklabels(['0.0', '0.25', '0.5', '0.75', '1.0'])
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    plt.savefig("predictions_coreshell_vs_composition_v2.png")
    plt.close()


def cs_vs_size(y_true, y_pred):
    fig, ax = plt.subplots(figsize=FIG_RECT)
    ax.scatter(y_true[:,0], y_true[:,2], c=BLUE, s=4, alpha=.25, edgecolor='none', rasterized=True)
    ax.scatter(y_pred[:,0], y_pred[:,2], c=ORANGE, s=4, alpha=.25, edgecolor='none', rasterized=True)
    ax.set_xlim(np.min([y_true[:,0].min(), 0]), np.max([y_true[:,0].max(), 5000]))
    ax.set_ylim(np.min([y_true[:,2].min(), -0.5]), np.max([y_true[:,2].max(), 2]))
    ax.set_xlabel('Number of atoms')
    ax.set_ylabel('Core-shell index')
    add_minor_ticks(ax)
    ax.legend(handles=[dot_handle(BLUE, 'True values'), dot_handle(ORANGE, 'Predicted values')], loc='upper right')
    plt.savefig("coreshell_vs_size.png")
    plt.close()


def size_vs_composition_mae_normalized(y_true, err):
    x = y_true[:,0]
    y = y_true[:,1]
    e = np.mean(err / np.std(y_true, axis=0), axis=1)
    bins = 40
    min_count = 1
    cmap = 'magma'
    
    stat, xedges, yedges, _ = binned_statistic_2d(x, y, e, statistic='mean', bins=bins)
    count, _, _, _ = binned_statistic_2d(x, y, e, statistic='count', bins=[xedges, yedges])
    stat = np.ma.masked_where((count < min_count) | np.isnan(stat), stat)
    
    cm = mpl.colormaps[cmap].copy()
    cm.set_bad(color='#f2f2f2')
    norm = mpl.colors.Normalize(vmin=0, vmax=np.nanpercentile(stat.compressed(), 99))
    
    fig, ax = plt.subplots(figsize=FIG_RECT)
    pcm = ax.pcolormesh(xedges, yedges, stat.T, cmap=cm, norm=norm, shading='flat', rasterized=True)
    
    # Colorbar
    cbar = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.05, extend='max')
    cbar.set_label('Normalized MAE on all parameters', labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    
    # Axes
    ax.set_xlabel('True number of atoms')
    ax.set_ylabel('True composition')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    plt.savefig("size_vs_composition_mae_normalized.png")
    plt.close()
 
 
def map_size_vs_composition(y_true, y_pred, err):

    x = y_true[:,0]
    y = y_true[:,1]
    bins = 40
    min_count = 1
    cmap = 'magma'

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
    
    e = np.abs(err[:, 0])
    stat, xedges, yedges, _ = binned_statistic_2d(x, y, e, statistic='mean', bins=bins)
    count, _, _, _ = binned_statistic_2d(x, y, e, statistic='count', bins=[xedges, yedges])
    stat = np.ma.masked_where((count < min_count) | np.isnan(stat), stat)
    cm = mpl.colormaps[cmap].copy()
    cm.set_bad(color='#f2f2f2')
    norm = mpl.colors.Normalize(vmin=0, vmax=np.nanpercentile(stat.compressed(), 99))
    pcm = ax[0].pcolormesh(xedges, yedges, stat.T, cmap=cm, norm=norm, shading='flat', rasterized=True)
    cbar = fig.colorbar(pcm, ax=ax[0], pad=0.02, fraction=0.05, extend='max')
    cbar.set_label('MAE on number of atoms', labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    ax[0].set_xlabel('True number of atoms')
    ax[0].set_ylabel('True composition')
    ax[0].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax[0].yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax[0].xaxis.set_minor_locator(AutoMinorLocator(2))
    ax[0].yaxis.set_minor_locator(AutoMinorLocator(2))

    e = np.abs(err[:, 1])
    stat, xedges, yedges, _ = binned_statistic_2d(x, y, e, statistic='mean', bins=bins)
    count, _, _, _ = binned_statistic_2d(x, y, e, statistic='count', bins=[xedges, yedges])
    stat = np.ma.masked_where((count < min_count) | np.isnan(stat), stat)
    cm = mpl.colormaps[cmap].copy()
    cm.set_bad(color='#f2f2f2')
    norm = mpl.colors.Normalize(vmin=0, vmax=np.nanpercentile(stat.compressed(), 99))
    pcm = ax[1].pcolormesh(xedges, yedges, stat.T, cmap=cm, norm=norm, shading='flat', rasterized=True)
    cbar = fig.colorbar(pcm, ax=ax[1], pad=0.02, fraction=0.05, extend='max')
    cbar.set_label('MAE on composition', labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    ax[1].set_xlabel('True number of atoms')
    ax[1].set_ylabel('True composition')
    ax[1].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax[1].yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax[1].xaxis.set_minor_locator(AutoMinorLocator(2))
    ax[1].yaxis.set_minor_locator(AutoMinorLocator(2))
    
    e = np.abs(err[:, 2])
    stat, xedges, yedges, _ = binned_statistic_2d(x, y, e, statistic='mean', bins=bins)
    count, _, _, _ = binned_statistic_2d(x, y, e, statistic='count', bins=[xedges, yedges])
    stat = np.ma.masked_where((count < min_count) | np.isnan(stat), stat)
    cm = mpl.colormaps[cmap].copy()
    cm.set_bad(color='#f2f2f2')
    norm = mpl.colors.Normalize(vmin=0, vmax=np.nanpercentile(stat.compressed(), 99))
    pcm = ax[2].pcolormesh(xedges, yedges, stat.T, cmap=cm, norm=norm, shading='flat', rasterized=True)
    cbar = fig.colorbar(pcm, ax=ax[2], pad=0.02, fraction=0.05, extend='max')
    cbar.set_label('MAE on core-shell index', labelpad=8)
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    ax[2].set_xlabel('True number of atoms')
    ax[2].set_ylabel('True composition')
    ax[2].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax[2].yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax[2].xaxis.set_minor_locator(AutoMinorLocator(2))
    ax[2].yaxis.set_minor_locator(AutoMinorLocator(2))
    
    fig.get_layout_engine().set(wspace=0.08)
    plt.savefig("size_vs_composition_mae.png")
    plt.close()


def distribution_cs(cs_index):
    cs_index = np.asarray(cs_index)
    fig, ax = plt.subplots(figsize=FIG_RECT)
    ax.hist(cs_index, bins=50, color=BLUE, alpha=0.9, edgecolor='white', lw=0.4)
    ax.margins(x=0.02)
    ax.set_xlabel('Core-shell index')
    ax.set_ylabel('Count')
    ax.text(0.4, 0.96, f"Number of data: {len(cs_index):,}", transform=ax.transAxes, ha='left', va='top', fontsize=15)
    add_minor_ticks(ax)
    plt.savefig("distribution_coreshell.png")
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
    
    history = pd.read_csv(f"{DIR_NAME}/history.csv", index_col=0)
    y = np.column_stack([meta[p] for p in PARAMETERS]).astype(np.float32)
    y_pred = pickle.load(open(f"{DIR_NAME}/predictions.pkl", "rb"))
    y_true = y[test_idx]
    err = np.abs(y_true - y_pred)
    corr_coeff = np.diag(np.corrcoef(y_true.T, y_pred.T)[:3, 3:])
    r2 = r2_score(y_true, y_pred, multioutput='raw_values')
    
    first_digit = np.array([str(i)[0] for i in meta["id_sim"][test_idx]])
    keep = np.isin(first_digit, ["1", "4"])
    y_true_real, y_pred_real = y_true[keep], y_pred[keep]
    
    distribution_cs(meta["coreshell_index"])
    plot_training_loss(history, log_scale=True)
    plot_training_loss(history, log_scale=False)
    predictions(y_true, y_pred, r2)
    error_size_predictions(y_true, err)
    cs_vs_size(y_true, y_pred)
    map_size_vs_composition(y_true, y_pred, err)
    size_vs_composition_mae_normalized(y_true, err)
    coreshell_predictions_size_sample(y_true, y_pred, y_true_real, y_pred_real)
    coreshell_predictions_size_sample_v2(y_true, y_pred, y_true_real, y_pred_real)
    
    
    
if __name__ == "__main__":
    main()
    
    
    