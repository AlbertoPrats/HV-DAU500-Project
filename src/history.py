"""Do the models improve if they also see the previous recordings? Needs the run "tuned".

    python src/history.py forest
    python src/history.py cnn --seeds 0       # train only one seed (seeds can run in parallel)
    python src/history.py cnn                 # train what is missing, then choose

Random Forest: every feature is joined by its mean and its change over the last W recordings.
CNN: the trained CNN turns each recording into 32 numbers, and a small GRU reads the last W of them.
The other settings are those of the run "tuned". W is chosen per fold on the validation bearings, and
the result is saved as the run "history"."""
import argparse
import json
import time

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from evaluation import FOLDS, SEEDS, bearing_weights, per_bearing, split
from experiment import load_data, load_info, load_predictions, prepare_tensorflow, save_run, tuned_options
from models import feature_matrix, masks, mean_bearing_rmse, train_cnn, train_forest

WINDOWS = (10, 30, 60)
FOLDER = RESULTS_DIR / "history"


def window_rows(bearing, w):
    """Row numbers of the last w recordings of the same bearing, oldest first, for every recording.
    At the start of a life the first recording is repeated. Shape (recordings, w)."""
    out = np.empty((len(bearing), w), int)
    for b in bearing.unique():
        i = np.flatnonzero(bearing == b)
        out[i] = i[np.maximum(np.arange(len(i))[:, None] + np.arange(-w + 1, 1), 0)]
    return out


def trend_features(x, bearing, w):
    """Current values, mean of the last w recordings, and change since the oldest of them."""
    past = x[window_rows(bearing, w)]
    return np.hstack([x, past.mean(axis=1), x - past[:, 0]])


def run_forest(data, spectra, fold, seed):
    """Train a Random Forest for every W. Yields W, validation and test predictions, information."""
    train, val, test = masks(data, split(fold, seed))
    options = tuned_options("forest", fold, seed)
    x = feature_matrix(data, options)
    for w in WINDOWS:
        start = time.time()
        z = np.hstack([trend_features(x[:, :-2], data.bearing, w), x[:, -2:]])  # last: speed and load
        forest = train_forest(z[train], data.target[train], data.bearing[train], seed, options.settings)
        yield w, forest.predict(z[val]), forest.predict(z[test]), {"seconds": time.time() - start}


def run_cnn(data, spectra, fold, seed):
    """Train the CNN once and a GRU on its outputs for every W. Yields the same as run_forest."""
    import keras
    from keras import layers
    bearings = split(fold, seed)
    train, val, test = masks(data, bearings)
    start = time.time()
    cnn, inputs, _ = train_cnn(data, spectra, bearings, seed, tuned_options("cnn", fold, seed))
    signals, condition = inputs(np.ones(len(data), bool))
    encoder = keras.Model(cnn.inputs, cnn.layers[-1].input)             # everything but the last layer
    encoded = np.hstack([encoder.predict([signals, condition], verbose=0, batch_size=512), condition])
    cnn_seconds = time.time() - start

    target = data.target.to_numpy("float32")
    train_weights, val_weights = [bearing_weights(data.bearing[m]).astype("float32") for m in (train, val)]
    for w in WINDOWS:
        start = time.time()
        keras.utils.set_random_seed(seed)
        rows = window_rows(data.bearing, w)
        gru = keras.Sequential([keras.Input((w, encoded.shape[1])), layers.Dropout(.3), layers.GRU(16),
                                layers.Dropout(.3), layers.Dense(1, activation="sigmoid")])
        gru.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        stop = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
        history = gru.fit(encoded[rows[train]], target[train], sample_weight=train_weights,
                          validation_data=(encoded[rows[val]], target[val], val_weights),
                          batch_size=128, epochs=100, callbacks=[stop], verbose=0).history
        val_pred, pred = [gru.predict(encoded[rows[m]], verbose=0, batch_size=512).ravel()
                          for m in (val, test)]
        yield w, val_pred, pred, {"seconds": cnn_seconds + time.time() - start,
                                  "best_epoch": int(np.argmin(history["val_loss"])) + 1}


def path(model, w, fold, seed, suffix):
    """File of one training."""
    return FOLDER / "grid" / f"{model}_w{w}_f{fold}_s{seed}{suffix}"


def train(model, seeds):
    """Train with all windows in all folds, except what is already there."""
    (FOLDER / "grid").mkdir(parents=True, exist_ok=True)
    data, spectra = load_data()
    run = {"forest": run_forest, "cnn": run_cnn}[model]
    for seed in seeds:
        for fold in FOLDS:
            if all(path(model, w, fold, seed, ".json").exists() for w in WINDOWS):
                continue
            bearings = split(fold, seed)
            val = masks(data, bearings)[1]
            for w, val_pred, pred, info in run(data, spectra, fold, seed):
                info["val_rmse"] = mean_bearing_rmse(np.clip(val_pred, 0, 1), data.target[val],
                                                     data.bearing[val])
                np.save(path(model, w, fold, seed, ".npy"), np.clip(pred, 0, 1))
                path(model, w, fold, seed, ".json").write_text(
                    json.dumps({"fold": fold, "val": bearings[1], "window": w, **info}))
        print(f"{model} seed {seed} done", flush=True)


def test_rmse(tables):
    """RMSE over the bearings, mean of the seeds."""
    return per_bearing(pd.concat(tables)).groupby("seed").rmse.mean().mean()


def choose(model):
    """Compare the windows, pick the best one per fold and save its test predictions."""
    tuned = {seed: load_predictions("tuned", [model], [seed]) for seed in SEEDS}
    tuned_info = {seed: load_info("tuned", model, seed) for seed in SEEDS}
    info = {(w, fold, seed): json.loads(path(model, w, fold, seed, ".json").read_text())
            for w in WINDOWS for fold in FOLDS for seed in SEEDS}
    info.update({(0, fold, seed): tuned_info[seed][fold - 1] for fold in FOLDS for seed in SEEDS})
    options = (0, *WINDOWS)                             # 0 = no history

    def predictions(w, fold, seed):
        table = tuned[seed][tuned[seed].fold == fold].copy()
        if w:
            table["pred"] = np.load(path(model, w, fold, seed, ".npy"))
        return table

    def all_seeds(window_per_fold):
        return [predictions(w, fold, seed) for fold, w in zip(FOLDS, window_per_fold) for seed in SEEDS]

    val = np.array([[np.mean([info[w, fold, seed]["val_rmse"] for seed in SEEDS]) for fold in FOLDS]
                    for w in options])
    for w, errors in zip(options, val):
        print(f"{model}, window {w or 'none':>4}: validation RMSE {errors.mean():.4f}, "
              f"test RMSE {test_rmse(all_seeds([w] * len(FOLDS))):.4f}")
    best = [WINDOWS[i] for i in val[1:].argmin(axis=0)]
    free = [options[i] for i in val.argmin(axis=0)]
    print(f"{model}: chosen window per fold {best}, test RMSE {test_rmse(all_seeds(best)):.4f}")
    print(f"{model}: if no history (0) may be chosen too {free}, test RMSE {test_rmse(all_seeds(free)):.4f}")

    for w in WINDOWS:                                   # control: only average the last predictions
        tables = all_seeds([0] * len(FOLDS))
        for table in tables:
            averaged = table.groupby("bearing").pred.rolling(w, min_periods=1).mean()
            table["pred"] = averaged.droplevel("bearing")
        print(f"{model}, mean of the last {w} predictions instead: test RMSE {test_rmse(tables):.4f}")

    for seed in SEEDS:
        tables = [predictions(w, fold, seed) for fold, w in zip(FOLDS, best)]
        save_run("history", model, seed, pd.concat(tables),
                 [info[w, fold, seed] for fold, w in zip(FOLDS, best)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=["forest", "cnn"])
    parser.add_argument("--seeds", nargs="+", type=int, help="train only these seeds")
    args = parser.parse_args()
    if args.model == "cnn":
        prepare_tensorflow()
    train(args.model, args.seeds or SEEDS)
    if not args.seeds:
        choose(args.model)


if __name__ == "__main__":
    main()
