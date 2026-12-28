"""Predicted and true remaining life of every bearing.

    python src/plot_results.py tuned"""
import sys

from config import BEARINGS
from experiment import load_predictions
from plot_style import BLUE, INK, ORANGE, PAGE, plt, save

MODELS = {"forest": ("Random Forest", BLUE), "cnn": ("1-D CNN", ORANGE)}


def main(run):
    predictions = load_predictions(run, MODELS)
    mean = predictions.groupby(["model", "bearing", "minute"])[["true", "pred"]].mean().reset_index()
    fig, axes = plt.subplots(3, 5, figsize=(PAGE, 3.9), sharey=True)
    for ax, (bearing, (_, fault)) in zip(axes.flat, BEARINGS.items()):
        for model, (label, color) in MODELS.items():
            g = mean[(mean.model == model) & (mean.bearing == bearing)]
            smooth = g.pred.rolling(max(1, len(g) // 100), min_periods=1).mean()    # past values only
            ax.plot(g.minute, smooth, color=color, lw=.9, label=label)
        ax.plot(g.minute, g.true, color=INK, lw=.9, ls=(0, (4, 2)), label="True")
        ax.set_title(f"{bearing}: {fault}", loc="left", fontsize=7)
        ax.set_ylim(-.03, 1.03)
        ax.locator_params(axis="x", nbins=4)
    fig.supxlabel("Minute", fontsize=8)
    fig.supylabel("Remaining life (1 = new, 0 = failed)", fontsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=3)
    save(fig, f"predictions_{run}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
