"""Calculate the features and spectra of all recordings.

    python src/prepare_data.py

Reads the CSV files in data/raw/ and writes data/processed/features.parquet (one row per
recording) and data/processed/spectra.npy (same order of rows)."""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):    # one thread per worker process
    os.environ.setdefault(variable, "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import BEARINGS, CONDITIONS, N_SAMPLES, PROCESSED_DIR, RAW_DIR, condition
from features import recording_features


def read_recording(path):
    """Read one CSV file as an array of shape (samples, 2) and check its content."""
    x = pd.read_csv(path).to_numpy(np.float32)
    if x.shape != (N_SAMPLES, 2) or not np.isfinite(x).all():
        raise ValueError(f"unexpected content in {path}")
    return x


def bearing_folder(bearing):
    """Find the folder of a bearing anywhere inside the raw data."""
    folders = list(RAW_DIR.glob(f"**/Bearing{bearing}"))
    if len(folders) != 1:
        raise FileNotFoundError(f"found {len(folders)} folders named Bearing{bearing} in {RAW_DIR}, "
                                "expected 1 (see README.md for the download)")
    return folders[0]


def recording_path(bearing, minute):
    """Path of one recording. Minutes count from 1, like the file names."""
    return bearing_folder(bearing) / f"{minute}.csv"


def process(job):
    """Features and spectrum of one file. job: (path, shaft speed in Hz)."""
    path, shaft_hz = job
    return recording_features(read_recording(path), shaft_hz)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tables, spectra = [], []
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count())) as pool:
        for bearing, (life, fault) in BEARINGS.items():
            folder = bearing_folder(bearing)
            n_files = len(list(folder.glob("*.csv")))
            if n_files != life:
                raise ValueError(f"Bearing{bearing}: {n_files} files, expected {life}")
            shaft_hz, load = CONDITIONS[condition(bearing)]
            jobs = [(folder / f"{minute}.csv", shaft_hz) for minute in range(1, life + 1)]
            features, spectrum = zip(*pool.map(process, jobs, chunksize=8))
            minute = np.arange(1, life + 1)
            info = pd.DataFrame({"bearing": bearing, "condition": condition(bearing), "fault": fault,
                                 "minute": minute, "lifetime": life, "speed": shaft_hz, "load": load,
                                 "rul_minutes": life - minute,
                                 "rul": (life - minute) / (life - 1)})      # 1 = new, 0 = failed
            tables.append(pd.concat([info, pd.DataFrame(features)], axis=1))
            spectra.append(np.stack(spectrum))
            print(f"Bearing{bearing}: {life} recordings", flush=True)

    table, spectra = pd.concat(tables, ignore_index=True), np.concatenate(spectra)
    assert len(table) == len(spectra) and np.isfinite(spectra).all()
    assert not table.isna().any().any()
    assert np.isfinite(table.select_dtypes("number")).all().all()
    table.to_parquet(PROCESSED_DIR / "features.parquet", index=False)
    np.save(PROCESSED_DIR / "spectra.npy", spectra)
    print(f"saved {len(table)} recordings to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
