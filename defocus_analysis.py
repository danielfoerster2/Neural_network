#!/usr/bin/env python3

import os
import pickle
import sys
import time

import numpy as np
import tensorflow as tf
import matplotlib as mpl
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from matplotlib.lines import Line2D
from matplotlib.ticker          import MultipleLocator, AutoMinorLocator, MaxNLocator


##################
### PARAMETERS ###
##################

TRAINING_SIZE = 0.8
VALIDATION_SIZE = 0.1
TEST_SIZE = 0.1
BATCH_SIZE = 128
PARAMETERS = ["n_atoms", "composition", "coreshell_index"]
FIELDS = ["id_sim"] + PARAMETERS
CHUNK = 100000
DIR_NAME = "resnet50_muon"

tf.keras.mixed_precision.set_global_policy("mixed_float16") # float16 on the V100 tensor cores, weights kept in float32



###############
### CLASSES ###
###############

class Batches(tf.keras.utils.PyDataset):
    # Reads one batch at a time from the memory-mapped file; images stay uint8 until the Rescaling layer, on the GPU
    def __init__(self, images, y, idx, shuffle):
        super().__init__(workers=4)
        self.images, self.y, self.idx, self.shuffle = images, y, idx.copy(), shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.idx) / BATCH_SIZE))

    def __getitem__(self, i):
        idx = np.sort(self.idx[i * BATCH_SIZE:(i + 1) * BATCH_SIZE])
        return self.images[idx][..., np.newaxis], self.y[idx]

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.idx)


@tf.keras.utils.register_keras_serializable(package="Neural_network")
class RandomTranspose(tf.keras.layers.Layer):
    # Swaps x and y in half of the images, during training only; with RandomFlip this gives the 8 symmetries of the square
    def call(self, x, training=None):
        if not training:
            return x
        swap = tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < 0.5
        return tf.where(swap, tf.transpose(x, [0, 2, 1, 3]), x)


@tf.keras.utils.register_keras_serializable(package="Neural_network")
class Denormalize(tf.keras.layers.Layer):
    # Min-max normalised outputs back to physical units; the parameters flagged in cube were fitted as their cube root
    def __init__(self, y_min, y_max, cube, **kwargs):
        super().__init__(**kwargs)
        self.y_min, self.y_max, self.cube = [float(v) for v in y_min], [float(v) for v in y_max], [bool(c) for c in cube]

    def call(self, y):
        y = y * (tf.constant(self.y_max) - tf.constant(self.y_min)) + tf.constant(self.y_min)
        return tf.where(tf.constant(self.cube), y ** 3, y)

    def get_config(self):
        return {**super().get_config(), "y_min": self.y_min, "y_max": self.y_max, "cube": self.cube}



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



############
### PLOT ###
############

def error_vs_defocus_c3(defocus, c3, err):
    defocus = np.round(defocus, 3)
    c3 = np.round(c3, 3)
    c3_raw, ci = np.unique(c3, return_inverse=True)
    df_vals, di = np.unique(defocus, return_inverse=True)
    c3_vals = c3_raw * 1e-3

    total = np.zeros((len(c3_vals), len(df_vals)))
    count = np.zeros_like(total)
    np.add.at(total, (ci, di), err[:, 2])
    np.add.at(count, (ci, di), 1)
    grid = np.full_like(total, np.nan)
    np.divide(total, count, out=grid, where=count > 0)

    # Meilleur defocus pour chaque C3 (minimum de l'erreur le long de l'axe defocus)
    valid = ~np.all(np.isnan(grid), axis=1)
    j_min = np.nanargmin(grid[valid], axis=1)
    c3_best = c3_vals[valid]
    df_best = df_vals[j_min]

    ht = 200.0
    hc = 1.2398419843320026
    e0 = 510.99895069
    wavelength = hc / np.sqrt(ht * (2.0 * e0 + ht))
    offset = 0.5 * 15.0 # nm, moitié de box_hrtem(3)
    df_scherzer = -1.2 * np.sqrt(abs(c3_vals * 1e3 * wavelength)) - offset
    #df_scherzer = -1.2 * np.sqrt(abs(c3_vals * 1e3 * wavelength))
    df_scherzer_best = -1.2 * np.sqrt(abs(c3_best * 1e3 * wavelength)) - offset
    tol = np.median(np.diff(df_vals))
    near = np.abs(df_best - df_scherzer_best) <= tol

    dx = np.median(np.diff(c3_vals))
    dy = np.median(np.diff(df_vals))
    extent = [c3_vals[0] - dx / 2, c3_vals[-1] + dx / 2, df_vals[0] - dy / 2, df_vals[-1] + dy / 2]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    mesh = ax.imshow(grid.T, cmap="viridis", aspect="auto", origin="lower", extent=extent, interpolation="nearest", rasterized=True)
    ax.plot(c3_vals, df_scherzer, color="black", lw=1.8, ls=(0, (6, 3)), zorder=4)
    ax.scatter(c3_best[~near], df_best[~near], s=28, marker="o", facecolors="white", edgecolor="black", lw=0.6, zorder=5, alpha=0.85)
    ax.scatter(c3_best[near], df_best[near], s=70, marker="D", facecolors="#ff2d95", edgecolor="black", lw=0.8, zorder=6)
    #ax.grid(alpha=0.3, c="k", zorder=5)
    ax.axvline(5, color="lightgray", lw=1.2, ls='-', zorder=4)
    ax.axvline(20, color="lightgray", lw=1.2, ls='-', zorder=4)
    ax.set_xlabel("Spherical aberration (µm)")
    ax.set_ylabel("Defocus (nm)")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])

    handles = [
        Line2D([], [], marker="o", ls="", mfc="white", mec="black", mew=0.6, markersize=6, label="Best defocus per C3"),
        Line2D([], [], marker="D", ls="", mfc="#ff2d95", mec="black", mew=0.8, markersize=8, label=rf"Best defocus within $\pm${tol:g} nm of Scherzer"),
        Line2D([], [], color="black", lw=1.8, ls=(0, (6, 3)), label="Scherzer defocus")
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.95, edgecolor="lightgray")
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.05)
    cbar.set_label(r"Mean error on core-shell index prediction $\left| \hat{y} - y \right|$")
    cbar.ax.tick_params(direction='out', length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    #fig.colorbar(mesh, ax=ax, pad=0.02, label=r"Mean error on core-shell index prediction $\left| \hat{y} - y \right|$")
    plt.savefig("error_vs_defocus_c3.png")
    plt.close()



###############
### PROGRAM ###
###############

def main():
    start_time = time.time()
    data_hrtem = np.load("all_data.npy", mmap_mode="r")
    meta = np.load("meta.npy")
    if len(meta) != len(data_hrtem):
        sys.exit(f"Error: meta.npy ({len(meta)} records) and all_data.npy ({len(data_hrtem)}) do not match; run load_data.py again")

    groups = meta["id_sim"] // 10
    train_groups, test_groups = train_test_split(np.unique(groups), train_size=TRAINING_SIZE, random_state=42)
    train_idx = np.flatnonzero(np.isin(groups, train_groups))
    
    y = np.column_stack([meta[p] for p in PARAMETERS]).astype(np.float32)
    meta_defocus = np.load("meta_defocus.npy")
    y_defocus = np.column_stack([meta_defocus[p] for p in PARAMETERS]).astype(np.float32)
    if os.path.exists(f"{DIR_NAME}/predictions_defocus.npy"):
        predictions_defocus = np.load(f"{DIR_NAME}/predictions_defocus.npy")
    else:
        data_defocus = np.load("all_data_defocus.npy", mmap_mode="r")
        y_fit_defocus = np.column_stack([np.cbrt(y_defocus[:, i]) if p == "n_atoms" else y_defocus[:, i] for i, p in enumerate(PARAMETERS)]) # N^(1/3) scales like the particle size in the image 
        y_fit = np.column_stack([np.cbrt(y[:, i]) if p == "n_atoms" else y[:, i] for i, p in enumerate(PARAMETERS)]) # N^(1/3) scales like the particle size in the image
        y_min = np.min(y_fit[train_idx], axis=0)
        y_max = np.max(y_fit[train_idx], axis=0)       
        y_norm = (y_fit_defocus - y_min) / (y_max - y_min)       

        images_defocus = data_defocus["image"]
        defocus_gen = Batches(images_defocus, y_norm, np.arange(len(images_defocus)), shuffle=False)
        model = tf.keras.models.load_model(f"{DIR_NAME}/model.keras")
        predictions_defocus = model.predict(defocus_gen, verbose=1)
        np.save(f"{DIR_NAME}/predictions_defocus.npy", predictions_defocus)


    y_pred =  predictions_defocus
    err = np.abs(y_pred - y_defocus)
    defocus = np.array(meta_defocus["defocus"])
    spherical_aberration = np.array(meta_defocus["C3"])

    error_vs_defocus_c3(defocus, spherical_aberration, err)
    
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    
    
    
if __name__ == "__main__":
    main()