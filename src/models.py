"""The models. Each fit_* function trains one model and returns its predictions for the validation
bearings, its predictions for the test bearings and a dict with information about the training."""
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from evaluation import bearing_weights

N_TREES = 300
# settings of the first models; tune.py looks for better ones
FOREST = {"max_features": 1 / 3, "max_depth": None, "min_weight_fraction_leaf": 0.0}
CNN = {"learning_rate": 1e-3, "dropout": 0.0, "l2": 0.0}
LONG_TAILED = ("rms", "peak", "kurtosis", "crest", "impulse", "shape")


@dataclass
class Options:
    """What the models get to see and how they are set up.

    inputs:         "absolute" = as measured, "relative" = change from the bearing's own healthy
                    start, "both" = side by side
    fault_features: the same choice for the fault-frequency features, or "none" to leave them out
                    (only for ridge regression and the Random Forest)
    settings:       replaces values of FOREST or CNN"""
    inputs: str = "relative"
    fault_features: str = "none"
    settings: dict = field(default_factory=dict)


# ---------------------------------------------------------------- inputs

def masks(data, split):
    """Which rows belong to the training, validation and test bearings."""
    return [data.bearing.isin(bearings).to_numpy() for bearings in split]


def base_features(data):
    """The 34 general features, without the fault-frequency ones."""
    return [c for c in data if c.startswith(("h_", "v_")) and "_env_" not in c]


def feature_names(data, options):
    """Names of the columns of feature_matrix (not for inputs="both", which has each one twice)."""
    fault = [c for c in data if "_env_" in c] if options.fault_features != "none" else []
    return base_features(data) + fault + ["speed", "load"]


def healthy_start(values, bearing, n=10):
    """Mean of the first n recordings of the same bearing. Within those n it is the mean of the ones
    so far, so that nothing from the future is used. values: (recordings, ...) in order of time."""
    out = np.empty(values.shape, np.float32)
    for b in bearing.unique():
        i = np.flatnonzero(bearing == b)
        first = values[i[:n]].astype(np.float64)
        count = np.arange(1, len(first) + 1).reshape(-1, *[1] * (values.ndim - 1))
        so_far = first.cumsum(axis=0) / count
        out[i[:n]], out[i[n:]] = so_far, so_far[-1]
    return out


def with_inputs(x, bearing, inputs):
    """Apply Options.inputs to an array with one row per recording."""
    if inputs == "absolute":
        return x
    change = x - healthy_start(x, bearing)
    return change if inputs == "relative" else np.concatenate([x, change], axis=-1)


def feature_matrix(data, options):
    """Inputs of ridge regression and the Random Forest, one row per recording."""
    x = data[base_features(data)].copy()
    for c in x:
        if c.split("_")[-1] in LONG_TAILED:             # helps ridge regression, no effect on trees
            x[c] = np.log(x[c] + (3 if c.endswith("kurtosis") else 0))
    parts = [with_inputs(x.to_numpy(), data.bearing, options.inputs)]
    if options.fault_features != "none":
        fault = data[[c for c in data if "_env_" in c]].to_numpy()
        parts.append(with_inputs(fault, data.bearing, options.fault_features))
    return np.hstack([*parts, data[["speed", "load"]].to_numpy(float)])


# ---------------------------------------------------------------- reference models

def fit_mean(data, spectra, split, seed, options):
    """Always predicts the mean target of the training bearings."""
    train, val, test = masks(data, split)
    mean = np.average(data.target[train], weights=bearing_weights(data.bearing[train]))
    return np.full(val.sum(), mean), np.full(test.sum(), mean), {}


def fit_rule(data, spectra, split, seed, options):
    """Simple threshold rule: one value while the RMS looks healthy, another once wear is detected."""
    train, val, test = masks(data, split)
    w, worn = bearing_weights(data.bearing[train]), data.detected[train].to_numpy()
    healthy_value, worn_value = [np.average(data.target[train][m], weights=w[m]) for m in (~worn, worn)]
    val_pred, pred = [np.where(data.detected[m], worn_value, healthy_value) for m in (val, test)]
    return val_pred, pred, {}


def fit_ridge(data, spectra, split, seed, options):
    """Ridge regression. The strength of the penalty is chosen on the validation bearings."""
    train, val, test = masks(data, split)
    x, w = feature_matrix(data, options), bearing_weights(data.bearing[train])
    x = StandardScaler().fit(x[train], sample_weight=w).transform(x)
    best_error, best_alpha, best = np.inf, None, None
    for alpha in np.logspace(-1, 5, 13):
        model = Ridge(alpha).fit(x[train], data.target[train], sample_weight=w)
        error = np.average((np.clip(model.predict(x[val]), 0, 1) - data.target[val]) ** 2,
                           weights=bearing_weights(data.bearing[val]))
        if error < best_error:
            best_error, best_alpha, best = error, float(alpha), model
    return best.predict(x[val]), best.predict(x[test]), {"alpha": best_alpha}


# ---------------------------------------------------------------- Random Forest

def train_forest(x, target, bearing, seed, settings, n_jobs=4):
    """Random Forest in which every bearing has the same total weight."""
    forest = RandomForestRegressor(N_TREES, n_jobs=n_jobs, random_state=seed, **{**FOREST, **settings})
    return forest.fit(x, target, sample_weight=bearing_weights(bearing))


def fit_forest(data, spectra, split, seed, options):
    """Random Forest on the features."""
    train, val, test = masks(data, split)
    x = feature_matrix(data, options)
    forest = train_forest(x[train], data.target[train], data.bearing[train], seed, options.settings)
    return forest.predict(x[val]), forest.predict(x[test]), {}


# ---------------------------------------------------------------- 1-D CNN

def build_cnn(channels=2, dropout=0.0, l2=0.0):
    """Small 1-D CNN on the spectrum (512 bands x sensors), plus speed and load.

    Flatten is used instead of global pooling, because it matters at which frequency a pattern
    appears."""
    from keras import Input, Model, layers, regularizers

    def penalty():
        return regularizers.L2(l2) if l2 else None

    spectrum, condition = Input((512, channels), name="spectrum"), Input((2,), name="condition")
    x = spectrum
    for filters, kernel in ((16, 7), (32, 5), (64, 3)):
        x = layers.Conv1D(filters, kernel, padding="same", use_bias=False, kernel_regularizer=penalty())(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(4)(x)
    x = layers.Concatenate()([layers.Flatten()(x), condition])
    if dropout:
        x = layers.Dropout(dropout)(x)
    x = layers.Dense(32, activation="relu", kernel_regularizer=penalty())(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    return Model([spectrum, condition], layers.Dense(1, activation="sigmoid")(x), name="cnn")


def train_cnn(data, spectra, split, seed, options):
    """Train the CNN with early stopping on the validation bearings.

    Returns the network, a function that gives its inputs for a mask of rows, and information."""
    import keras
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    train, val, _ = masks(data, split)
    w = bearing_weights(data.bearing[train])
    spectra = with_inputs(spectra, data.bearing, options.inputs)
    mean = np.average(spectra[train], axis=0, weights=w)
    sd = np.sqrt(np.average((spectra[train] - mean) ** 2, axis=0, weights=w)) + 1e-6
    # speed and load scaled to -1, 0 and 1
    condition = np.stack([(data.speed - 37.5) / 2.5, data.load - 11], axis=1).astype("float32")

    def inputs(rows):
        return [((spectra[rows] - mean) / sd).astype("float32"), condition[rows]]

    target = data.target.to_numpy("float32")
    settings = {**CNN, **options.settings}
    model = build_cnn(spectra.shape[-1], settings["dropout"], settings["l2"])
    model.compile(optimizer=keras.optimizers.Adam(settings["learning_rate"]), loss="mse",
                  weighted_metrics=["mse"])
    # stop on val_mse, because val_loss would include the L2 penalty
    stop = keras.callbacks.EarlyStopping(monitor="val_mse", mode="min", patience=10,
                                         restore_best_weights=True)
    val_weights = bearing_weights(data.bearing[val]).astype("float32")
    history = model.fit(inputs(train), target[train], sample_weight=w.astype("float32"),
                        validation_data=(inputs(val), target[val], val_weights),
                        batch_size=128, epochs=100, callbacks=[stop], verbose=0).history
    best = int(np.argmin(history["val_mse"]))
    info = {"epochs": len(history["loss"]), "best_epoch": best + 1,
            "train_rmse": float(np.sqrt(history["mse"][best])), "params": model.count_params()}
    return model, inputs, info


def fit_cnn(data, spectra, split, seed, options):
    """1-D CNN on the spectrum."""
    model, inputs, info = train_cnn(data, spectra, split, seed, options)
    val_pred, pred = [model.predict(inputs(rows), verbose=0, batch_size=512).ravel()
                      for rows in masks(data, split)[1:]]
    return val_pred, pred, info


# ---------------------------------------------------------------- common entry point

MODELS = {"mean": fit_mean, "rule": fit_rule, "ridge": fit_ridge, "forest": fit_forest, "cnn": fit_cnn}


def mean_bearing_rmse(pred, true, bearing):
    """RMSE of each bearing, averaged over the bearings. true and bearing: pandas Series."""
    return float(np.sqrt(((pred - true) ** 2).groupby(bearing).mean()).mean())


def fit_predict(name, data, spectra, split, seed, options):
    """Train a model and return its test predictions (0 to 1) and information. The validation error
    in the information is the only error that may be used to choose between variants."""
    start = time.time()
    val_pred, pred, info = MODELS[name](data, spectra, split, seed, options)
    seconds, val = time.time() - start, masks(data, split)[1]
    val_rmse = mean_bearing_rmse(np.clip(val_pred, 0, 1), data.target[val], data.bearing[val])
    return np.clip(pred, 0, 1), {**info, "val_rmse": val_rmse, "seconds": seconds}
