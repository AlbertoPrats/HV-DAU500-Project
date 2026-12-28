"""Figures of the data analysis.

    python src/make_plots.py            # all figures
    python src/make_plots.py life pca   # only some of them"""
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from config import BEARINGS, CONDITIONS, FS, PROCESSED_DIR, condition, fault_frequencies
from features import FREQS, envelope_spectrum
from models import base_features
from plot_style import (
    BLUE,
    BLUES,
    COLUMN,
    CONDITION_COLOR,
    CONDITION_LABEL,
    DIVERGING,
    MUTED,
    ORANGE,
    PAGE,
    plt,
    save,
)
from prepare_data import read_recording, recording_path


def even_sample(data, n=100):
    """n recordings of each bearing, spread evenly over its life, so that all bearings count the same."""
    rows = [g.index[np.unique(np.linspace(0, len(g) - 1, min(n, len(g))).round().astype(int))]
            for _, g in data.groupby("bearing")]
    return data.loc[np.concatenate(rows)]


def scaled_sample(data):
    """An even sample and its standardised features, with a log scale for features with long tails."""
    sample = even_sample(data)
    x = sample[base_features(data)].copy()
    for c in x:
        if c.split("_")[1] in ("rms", "peak", "kurtosis", "crest", "impulse"):
            offset = 1 if "kurtosis" in c else 0
            x[c] = np.log(x[c] - min(0, data[c].min()) + 1e-3 + offset)
    return sample, StandardScaler().fit_transform(x)


def plot_signals(data, bearing="1_3"):
    """Raw vibration of the same bearing when healthy, worn and failing."""
    life, n = BEARINGS[bearing][0], int(.1 * FS)
    fig, axes = plt.subplots(3, 1, figsize=(COLUMN, 2.9), sharex=True, sharey=True)
    for ax, minute in zip(axes, (int(.1 * life), int(.7 * life), life)):
        x = read_recording(recording_path(bearing, minute))[:, 0]
        ax.plot(np.arange(n) / FS * 1000, x[:n], color=BLUE, lw=.5)
        ax.set_title(f"Minute {minute} of {life} (RMS {x.std():.2f} g)", loc="left")
    axes[1].set_ylabel("Horizontal acceleration [g]")
    axes[-1].set_xlabel("Time [ms]")
    save(fig, "signals")


def life_grid(data, feature, ylabel, name, scale, ticks):
    """One feature of both sensors over the life of every bearing, one panel per bearing."""
    fig, axes = plt.subplots(3, 5, figsize=(PAGE, 3.7), sharey=True)
    for ax, (bearing, g) in zip(axes.flat, data.groupby("bearing")):
        ax.plot(g.minute, g[f"h_{feature}"], color=BLUE, lw=.9, label="Horizontal")
        ax.plot(g.minute, g[f"v_{feature}"], color=ORANGE, lw=.9, label="Vertical")
        ax.set_title(f"{bearing}: {BEARINGS[bearing][1]}", loc="left", fontsize=7)
        ax.set_yscale(**scale)
        ax.locator_params(axis="x", nbins=4)
    axes[0, 0].set_yticks(ticks, [f"{t:g}" for t in ticks])
    axes[0, 0].minorticks_off()
    fig.supxlabel("Minute", fontsize=8)
    fig.supylabel(ylabel, fontsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2)
    save(fig, name)


def plot_life(data):
    """RMS over the life of every bearing, and how long before the failure it stays high."""
    life_grid(data, "rms", "RMS [g], log scale", "rms_over_life", {"value": "log"}, [.5, 1, 2, 5, 10])
    print("Warning before failure: time since the RMS of both sensors was last below 1.5 x its median "
          "in the first 10 % of the life")
    for bearing, g in data.groupby("bearing"):
        rms = g[["h_rms", "v_rms"]].to_numpy()
        healthy = np.median(rms[:max(5, len(g) // 10)], axis=0)
        warning = len(g) - 1 - np.flatnonzero((rms / healthy).max(axis=1) < 1.5).max()
        print(f"  {bearing}: {warning:4d} of {len(g):4d} min ({warning / len(g):4.0%})")


def plot_kurtosis(data):
    """Kurtosis over the life of every bearing."""
    life_grid(data, "kurtosis", "Excess kurtosis", "kurtosis_over_life",
              {"value": "symlog", "linthresh": 1}, [0, 1, 10, 100])


def plot_lifetimes(data):
    """Lifetime and fault of every bearing."""
    fig, ax = plt.subplots(figsize=(COLUMN, 3.0))
    names = list(BEARINGS)[::-1]
    for i, bearing in enumerate(names):
        life, c = BEARINGS[bearing][0], condition(bearing)
        ax.plot(life, i, "o", ms=6, color=CONDITION_COLOR[c],
                label=CONDITION_LABEL[c] if bearing.endswith("_1") else None)
        ax.annotate(f"{life:,}", (life, i), (6, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(range(len(names)), [f"{b}  {BEARINGS[b][1]}" for b in names])
    ax.set_xscale("log")
    ax.set_xlim(30, 6000)
    ax.set_xticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xlabel("Lifetime [min], log scale")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside upper left", ncols=1)
    save(fig, "lifetimes")


def plot_histograms(data):
    """Four features early and late in life. Every bearing has the same weight."""
    groups = {"First 20 % of life": (data[data.rul >= .8], BLUE),
              "Last 10 % of life": (data[data.rul <= .1], ORANGE)}
    items = [("h_rms", "RMS [g]"), ("h_kurtosis", "Excess kurtosis"),
             ("h_centroid", "Spectral centroid [kHz]"), ("h_env_BPFO", "Outer-race frequency level")]
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 1.9))
    for ax, (feature, label) in zip(axes, items):
        scale = 1000 if feature == "h_centroid" else 1
        both = np.concatenate([g[feature] for g, _ in groups.values()]) / scale
        if feature == "h_kurtosis":
            both = np.clip(both, -1, 10)            # the last bin holds everything above 10
        spacing = np.geomspace if feature == "h_rms" else np.linspace
        bins = spacing(both.min(), both.max(), 25)
        for name, (g, color) in groups.items():
            weights = 100 / g.groupby("bearing")[feature].transform("size") / g.bearing.nunique()
            values = np.clip(g[feature] / scale, bins[0], bins[-1])
            ax.hist(values, bins, weights=weights, histtype="stepfilled", color=color, alpha=.35, lw=0)
            ax.hist(values, bins, weights=weights, histtype="step", color=color, lw=1.1, label=name)
        if feature == "h_rms":
            ax.set_xscale("log")
            ax.set_xticks([.5, 1, 2, 5], ["0.5", "1", "2", "5"])
            ax.minorticks_off()
        if feature == "h_kurtosis":
            ax.set_xticks([0, 5, 10], ["0", "5", "≥10"])
        ax.set_xlabel(label)
    axes[0].set_ylabel("Share of recordings [%]")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncols=2)
    save(fig, "histograms")


def plot_spectra(data, bearing="1_1"):
    """Spectrum over the whole life, and the envelope spectrum early and late in life."""
    life = BEARINGS[bearing][0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE, 2.4), width_ratios=[1, 1.15])

    spectra = np.load(PROCESSED_DIR / "spectra.npy", mmap_mode="r")
    s = spectra[data.index[data.bearing == bearing], :, 0]
    change = 20 / np.log(10) * (s - s[:10].mean(axis=0))            # natural log -> dB
    image = left.imshow(change.T, origin="lower", aspect="auto", extent=[1, life, 0, FS / 2000],
                        cmap=DIVERGING, vmin=-30, vmax=30)
    left.set(xlabel="Minute", ylabel="Frequency [kHz]")
    left.set_title(f"(a) Bearing {bearing}: spectrum, change from the first 10 min", loc="left")
    left.grid(False)
    fig.colorbar(image, ax=left, label="Change [dB]", pad=.02).outline.set_visible(False)

    keep = (FREQS > 5) & (FREQS < 400)
    for minute, color in ((life - 5, ORANGE), (5, BLUE)):
        x = read_recording(recording_path(bearing, minute))[:, 0].astype(float)
        right.plot(FREQS[keep], envelope_spectrum(x)[keep], color=color, lw=.9, label=f"Minute {minute}")
    f0 = fault_frequencies(CONDITIONS[condition(bearing)][0])["BPFO"]
    top = right.get_ylim()[1]
    right.set_ylim(0, top * 1.12)
    for k in (1, 2, 3):
        right.axvline(k * f0, color=MUTED, lw=.6, ls=(0, (3, 3)), zorder=0)
        right.text(k * f0 + 4, top * 1.03, "BPFO" if k == 1 else f"{k}×BPFO", fontsize=7, color=MUTED)
    right.set(xlabel="Frequency [Hz]", ylabel="Envelope amplitude [g]", xlim=(0, 400))
    right.set_title("(b) Envelope spectrum early and late in life", loc="left")
    right.legend(loc="center right")
    save(fig, "spectra")


def plot_correlation(data):
    """Rank correlation between the features of the horizontal sensor."""
    columns = [c for c in base_features(data) if c.startswith("h_")]
    fig, ax = plt.subplots(figsize=(COLUMN, 3.1))
    image = ax.imshow(even_sample(data)[columns].corr("spearman"), cmap=DIVERGING, vmin=-1, vmax=1)
    names = [c[2:] for c in columns]
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(image, ax=ax, label="Spearman correlation", shrink=.8).outline.set_visible(False)
    save(fig, "correlation")


def plot_pca(data):
    """All features in two dimensions with PCA and t-SNE, coloured by remaining life and condition."""
    sample, x = scaled_sample(data)
    pca = PCA(10).fit(x)
    explained = pca.explained_variance_ratio_
    maps = {"PCA": pca.transform(x)[:, :2], "t-SNE": TSNE(perplexity=30, random_state=0).fit_transform(x)}
    order = np.random.default_rng(0).permutation(len(sample))       # no bearing hides the others
    rul = sample.rul.to_numpy()[order]
    condition_colors = [CONDITION_COLOR[c] for c in sample.condition.to_numpy()[order]]

    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 2.25))
    for i, (name, xy) in enumerate(maps.items()):
        life_ax, condition_ax = axes[2 * i], axes[2 * i + 1]
        image = life_ax.scatter(*xy[order].T, c=rul, cmap=BLUES.reversed(), s=3, lw=0)
        condition_ax.scatter(*xy[order].T, c=condition_colors, s=3, lw=0)
        life_ax.set_title(f"({'ac'[i]}) {name}, remaining life", loc="left")
        condition_ax.set_title(f"({'bd'[i]}) {name}, condition", loc="left")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    # one extreme recording is left out of the PCA panels, because it would squeeze all others
    second = maps["PCA"][:, 1]
    hidden = sample.iloc[int(np.argmax(second))]
    print(f"PCA figure without bearing {hidden.bearing}, minute {hidden.minute} (PC2 = {second.max():.1f})")
    for ax in axes[:2]:
        ax.set_ylim(second.min() - .5, np.sort(second)[-2] + .5)
        ax.set_xlabel(f"PC1 ({explained[0]:.0%})")
        ax.set_ylabel(f"PC2 ({explained[1]:.0%})", labelpad=1)
    fig.colorbar(image, ax=axes, location="bottom", shrink=.25, aspect=25, anchor=(0, 0), pad=.02,
                 label="Remaining life (1 = new, 0 = failed)").outline.set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=4, color=CONDITION_COLOR[c], label=CONDITION_LABEL[c])
               for c in CONDITIONS]
    fig.legend(handles=handles, loc="lower right", ncols=3)
    save(fig, "pca_tsne")

    bearing = sample.bearing.to_numpy()
    near = NearestNeighbors(n_neighbors=11).fit(x).kneighbors(x, return_distance=False)[:, 1:]
    same = (bearing[near] == bearing[:, None]).mean()
    chance = sum((n / len(bearing)) ** 2 for n in sample.bearing.value_counts())
    print(f"PCA: 2 components explain {explained[:2].sum():.0%}, 5 explain {explained[:5].sum():.0%}")
    print(f"10 nearest neighbours from the same bearing: {same:.0%} (by chance {chance:.0%})")


def plot_clusters(data):
    """How the share of recordings in the cluster with high vibration grows with age."""
    sample, x = scaled_sample(data)
    for k in range(2, 7):
        labels = KMeans(k, n_init=10, random_state=0).fit_predict(x)
        print(f"k-means with {k} clusters: silhouette {silhouette_score(x, labels):.2f}")
    labels = KMeans(2, n_init=10, random_state=0).fit_predict(x)
    worn = labels == np.argmax([sample.h_rms[labels == k].mean() for k in (0, 1)])
    age = 1 - sample.rul.to_numpy()
    table = pd.DataFrame({"worn": worn, "age": age, "tenth": np.clip((age * 10).astype(int), 0, 9),
                          "bearing": sample.bearing.to_numpy()})
    share = 100 * table.groupby(["tenth", "bearing"]).worn.mean().groupby("tenth").mean()

    fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
    ax.bar(share.index * 10 + 5, share, width=8.6, color=BLUE)
    for i in (0, 9):
        ax.annotate(f"{share[i]:.0f} %", (i * 10 + 5, share[i]), (0, 2), textcoords="offset points",
                    ha="center", fontsize=7)
    ax.set(xlabel="Age of the bearing [% of its life]", ylabel="In high-vibration cluster [%]",
           xlim=(0, 100), ylim=(0, 100))
    ax.set_xticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    save(fig, "clusters")
    first = (100 * table[table.worn].groupby("bearing").age.min()).round().astype(int)
    print("age [%] of the first recording in the high-vibration cluster:", first.to_dict())


PLOTS = {"signals": plot_signals, "life": plot_life, "kurtosis": plot_kurtosis, "lifetimes": plot_lifetimes,
         "histograms": plot_histograms, "spectra": plot_spectra, "correlation": plot_correlation,
         "pca": plot_pca, "clusters": plot_clusters}


def main(names):
    unknown = set(names) - set(PLOTS)
    if unknown:
        sys.exit(f"unknown figure {', '.join(sorted(unknown))}; choose from {', '.join(PLOTS)}")
    data = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    for name in names or PLOTS:
        PLOTS[name](data)


if __name__ == "__main__":
    main(sys.argv[1:])
