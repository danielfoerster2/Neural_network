#!/usr/bin/env python3

import os
import pickle
import sys
import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.model_selection import train_test_split
#from scipy.stats import binned_statistic_2d
from matplotlib.lines import Line2D
from matplotlib.ticker          import AutoMinorLocator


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

def error_vs_noise(electronic_dose, readout_noise, err):
    electronic_dose = np.round(electronic_dose, 3)
    readout_noise = np.round(readout_noise, 3)
    dose_vals, di = np.unique(electronic_dose, return_inverse=True)
    readout_vals, ri = np.unique(readout_noise, return_inverse=True)
    total = np.zeros((len(readout_vals), len(dose_vals)))
    count = np.zeros_like(total)
    np.add.at(total, (ri, di), err[:, 2])
    np.add.at(count, (ri, di), 1)
    grid = np.full_like(total, np.nan)
    np.divide(total, count, out=grid, where=count > 0)
    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    mesh = ax.imshow(grid, cmap="viridis", aspect="auto", origin="lower",  interpolation="nearest", extent=[dose_vals[0], dose_vals[-1], readout_vals[0], readout_vals[-1]], rasterized=True)

    ax.set_xlabel(r"Electronic dose (e$^{-}$/Å²)")
    ax.set_ylabel(r"Readout noise (e$^{-}$)")
    plt.colorbar(mesh, ax=ax, pad=0.02, label=r"Mean error on core-shell index prediction $\left| \hat{y} - y \right|$")
    plt.savefig("error_vs_noise.png")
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
    #val_groups, test_groups = train_test_split(test_groups, train_size=round(VALIDATION_SIZE / (VALIDATION_SIZE + TEST_SIZE), 2), random_state=42)
    #train_idx, val_idx, test_idx = (np.flatnonzero(np.isin(groups, g)) for g in (train_groups, val_groups, test_groups))
    train_idx = np.flatnonzero(np.isin(groups, train_groups))
    
    y = np.column_stack([meta[p] for p in PARAMETERS]).astype(np.float32)
    meta_noise = np.load("meta_noise.npy")
    y_noise = np.column_stack([meta_noise[p] for p in PARAMETERS]).astype(np.float32)
    if os.path.exists(f"{DIR_NAME}/predictions_noise.npy"):
        predictions_noise = np.load(f"{DIR_NAME}/predictions_noise.npy")
    else:
        data_noise = np.load("all_data_noise.npy", mmap_mode="r")
        y_fit_noise = np.column_stack([np.cbrt(y_noise[:, i]) if p == "n_atoms" else y_noise[:, i] for i, p in enumerate(PARAMETERS)]) # N^(1/3) scales like the particle size in the image 
        y_fit = np.column_stack([np.cbrt(y[:, i]) if p == "n_atoms" else y[:, i] for i, p in enumerate(PARAMETERS)]) # N^(1/3) scales like the particle size in the image
        y_min = np.min(y_fit[train_idx], axis=0)
        y_max = np.max(y_fit[train_idx], axis=0)       
        y_norm = (y_fit_noise - y_min) / (y_max - y_min)       

        images_noise = data_noise["image"]
        noise_gen = Batches(images_noise, y_norm, np.arange(len(images_noise)), shuffle=False)
        model = tf.keras.models.load_model(f"{DIR_NAME}/model.keras")
        predictions_noise = model.predict(noise_gen, verbose=1)
        np.save(f"{DIR_NAME}/predictions_noise.npy", predictions_noise)



    y_pred =  predictions_noise
    err = np.abs(y_pred - y_noise)
    electronic_dose = np.array(meta_noise["electronic_dose"])
    readout_noise = np.array(meta_noise["readout_noise"])

    error_vs_noise(electronic_dose, readout_noise, err)
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    
    
    
if __name__ == "__main__":
    main()