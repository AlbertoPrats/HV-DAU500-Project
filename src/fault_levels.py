"""Do the fault-frequency features and the energy in the frequency bands react to wear?

    python src/fault_levels.py

Fault frequencies: compares the level at the frequency of the bearing's own fault (mean of both
sensors, log scale) in the wear stage with its level in the first ten recordings and in the whole
stage before the wear. Only for bearings with a single named fault.
Bands: compares the mean log energy of each band in the wear stage with the stage before it."""
import pandas as pd

from config import BEARINGS, RESULTS_DIR
from experiment import load_data
from features import N_ENERGY_BANDS

FREQUENCY = {"outer race": "BPFO", "inner race": "BPFI", "cage": "FTF"}


def fault_rise(data):
    """Rise of the level at the bearing's own fault frequency, one row per bearing."""
    rows = {}
    for bearing, g in data.groupby("bearing"):
        fault = BEARINGS[bearing][1]
        if fault not in FREQUENCY:                      # several faults at once
            continue
        level = g[[f"{channel}_env_{FREQUENCY[fault]}" for channel in "hv"]].mean(axis=1)
        worn = level[g.worn].mean()
        rows[bearing] = {"fault": fault, "rise_from_first_ten": worn - level[g.minute <= 10].mean(),
                         "rise_from_healthy_stage": worn - level[~g.worn].mean()}
    return pd.DataFrame(rows).T.rename_axis("bearing").infer_objects()


def band_rise(data):
    """Rise of the log energy of every band and sensor, one row per bearing."""
    bands = [f"{channel}_band{i}" for channel in "hv" for i in range(1, N_ENERGY_BANDS + 1)]
    return pd.DataFrame({bearing: g.loc[g.worn, bands].mean() - g.loc[~g.worn, bands].mean()
                         for bearing, g in data.groupby("bearing")}).T.rename_axis("bearing")


def main():
    data, _ = load_data()
    table = fault_rise(data)
    table.to_csv(RESULTS_DIR / "fault_levels.csv")
    print(table.round(2).to_string())
    for column in ("rise_from_first_ten", "rise_from_healthy_stage"):
        print(f"{column}: higher in {(table[column] > 0).sum()} of {len(table)} bearings")

    bands = band_rise(data)
    bands.to_csv(RESULTS_DIR / "band_levels.csv")
    print(f"\nrise of the log energy per band\n{bands.round(2).to_string()}")
    print(f"all {bands.shape[1]} band energies higher in the wear stage: "
          f"{(bands > 0).all(axis=1).sum()} of {len(bands)} bearings")


if __name__ == "__main__":
    main()
