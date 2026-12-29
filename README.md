# Predicting the Remaining Life of Bearings

Term project of the course DAU500 (Topic 4: Predictive Maintenance in Smart Industry).

A bearing is run until it fails while two sensors record its vibration. Can the remaining life of a
bearing that was never seen in training be estimated from these recordings? And are features learned
by a neural network better than features designed by hand? A **Random Forest** on hand-made features
is compared with a **1-D CNN** on the vibration spectrum. The mean, a simple threshold rule and ridge
regression serve as references.

## 1. Set up

Python 3.12 is needed (tested on Linux). In a terminal, inside the project folder:

```bash
python3.12 -m venv .venv             # Windows: py -3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To train the CNN on an NVIDIA graphics card (Linux or WSL), also run
`pip install "tensorflow[and-cuda]==2.21.0"`. This is optional: the network is small and
trains almost as fast without a graphics card.

## 2. Download the dataset

1. Open <https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets> and download the XJTU-SY bearing
   datasets from one of the links there.
2. Unpack the archive. It comes in several parts: put them in one folder and unpack the first part,
   for example with 7-Zip.
3. Move the result to `data/raw/`. Further sub-folders do not matter, as long as the folders
   `Bearing1_1` to `Bearing3_5` with their files `1.csv`, `2.csv`, ... are somewhere inside:

```
data/raw/XJTU-SY_Bearing_Datasets/35Hz12kN/Bearing1_1/1.csv
```

The unpacked dataset takes 12 GB. If it is stored somewhere else, set the variable `BEARING_RAW` to
that folder instead: `export BEARING_RAW=/path/to/data` (Windows: `set BEARING_RAW=C:\path\to\data`).

## 3. Run

**Quick check** (about 3 minutes): prepare the data, draw the figures of the data analysis, and train
and test the first models.

```bash
python run_all.py data first
```

**Everything** (about 1 hour on a laptop with 16 cores and an NVIDIA RTX 5060, longer on slower
computers), mostly for the tuning of the CNN:

```bash
python run_all.py
```

The stages can also be run one by one, in this order: `data`, `first`, `improvements`, `tuning`,
`history`, `final`. If `tuning` or `history` is interrupted, starting it again continues where it
stopped. Every script can also be run on its own. The description at the top of each file, or
`python src/train.py --help`, shows how.

Tables are printed and saved in `results/`, figures in `figures/` (PDF and PNG).

## 4. Method

- **Data:** 15 bearings under 3 operating conditions, 9,216 recordings of 1.28 s, one per minute.
- **Test:** five folds, split by bearing. Every bearing is tested once by models that have never seen
  it. In each fold, 9 bearings are used for training, 3 for validation and 3 for testing, repeated
  with 3 seeds. All choices of settings use the validation bearings only.
- **Target:** 1 = healthy, 0 = failed. In the first models it falls over the whole life. After
  improvement 1 it stays at 1 until wear starts.
- **Figures of merit:** RMSE, MAE, R², the PHM 2012 score, the share of late predictions (more than
  0.2 too high while the bearing wears), and the skill: how much lower the RMSE is than that of always
  predicting the mean. Every bearing counts the same.

| Improvement | Run in `results/` |
|---|---|
| First models | `first` |
| 1. Target that stays at 1 until wear starts | `piecewise` (other thresholds: `onset_1.3`, `onset_2`) |
| 2. Inputs relative to the bearing's own healthy start | `relative` (with the measured values: `both`) |
| 3. Features at the fault frequencies of the bearing | `fault_frequencies` |
| 4. Tuning and regularisation, **final models** | `tuned` |
| 5. History of the previous recordings | `history` |
| 6. Cautious predictions with a quantile forest | `cautious` |
| Check: recordings split at random instead of by bearing | `random_split` |
| Check: a second definition of the start of wear | `second_target` |

## 5. Results

These numbers come from one complete run of `python run_all.py` with the code in this repository, on
the laptop named above. The table shows the RMSE on bearings never seen in training (mean of 3 seeds,
lower is better, best model of each run in bold):

| Run | Mean | Rule | Ridge | Random Forest | CNN |
|---|---|---|---|---|---|
| `first` | 0.291 | **0.243** | 0.257 | 0.265 | 0.259 |
| `piecewise` | 0.304 | 0.156 | **0.136** | 0.154 | 0.140 |
| `relative` | 0.304 | 0.156 | 0.123 | **0.111** | 0.126 |
| `fault_frequencies` | 0.304 | 0.156 | 0.121 | **0.110** | - |
| `tuned` (final models) | 0.304 | 0.156 | 0.123 | **0.104** | 0.119 |
| `history` | 0.304 | 0.156 | 0.123 | **0.109** | 0.126 |
| `second_target` | 0.334 | 0.209 | **0.198** | 0.205 | 0.202 |

The runs from `piecewise` to `history` use the same target and can be compared with each other. `first`
and `second_target` each use another target, so their numbers can only be compared within the row. The
results of the CNN can differ slightly on other hardware.

All figures of merit of the final models (run `tuned`):

| | Mean | Rule | Ridge | Random Forest | CNN |
|---|---|---|---|---|---|
| RMSE | 0.304 | 0.156 | 0.123 | **0.104** | 0.119 |
| Skill [%] | 0 | 49 | 60 | **66** | 61 |
| MAE | 0.255 | 0.087 | 0.083 | **0.061** | 0.070 |
| R² | -0.09 | 0.68 | 0.79 | **0.84** | 0.78 |
| PHM 2012 score (1 = perfect) | 0.40 | 0.73 | 0.69 | **0.74** | 0.73 |
| Late predictions [%] | 64 | 33 | 25 | **20** | 24 |

The cautious predictions of improvement 6 halve the late predictions of the Random Forest, from 20.4 %
to 10.1 %. In return, the RMSE rises from 0.104 to 0.132, and more predictions are too early.

The split by bearing matters: if the recordings are split at random instead, the Random Forest of the
run `first` seems to reach 0.054 instead of 0.265, because it has already seen other recordings of the
same bearings.

With the target of the final models, the Random Forest is best. With the second definition of wear,
the Random Forest, the CNN, ridge regression and the rule cannot be told apart, so the ranking depends
on how the start of wear is defined.

## 6. Files

| File | Content |
|---|---|
| `run_all.py` | runs all stages in order |
| `src/config.py` | facts about the dataset, folders |
| `src/features.py` | turns one recording into 42 features and the spectrum |
| `src/prepare_data.py` | does this for all recordings and checks them |
| `src/make_plots.py` | figures of the data analysis |
| `src/evaluation.py` | folds, start of wear, target, figures of merit, intervals |
| `src/models.py` | all models and their inputs |
| `src/experiment.py` | loading the data, running the folds, saving and summarising results |
| `src/train.py` | trains and tests the models of one run |
| `src/compare.py` | difference between two runs with 95 % intervals |
| `src/choose.py` | choice between runs on the validation bearings |
| `src/fault_levels.py` | whether the fault-frequency features and the band energies react to wear |
| `src/importance.py`, `src/bands.py` | which features and frequency bands the Random Forest uses |
| `src/random_split.py` | what happens if the recordings are split at random |
| `src/tune.py` | improvement 4 |
| `src/history.py` | improvement 5 |
| `src/cautious.py` | improvement 6 |
| `src/stages.py` | error in the healthy stage and in the wear stage |
| `src/second_target.py` | final models with the second definition of wear |
| `src/timing.py` | computing time per recording |
| `src/plot_results.py` | predicted and true remaining life |
| `src/plot_style.py` | colours and fonts of the figures |

## Sources

- Dataset: B. Wang, Y. Lei, N. Li and N. Li, "A Hybrid Prognostics Approach for Estimating Remaining
  Useful Life of Rolling Element Bearings", *IEEE Transactions on Reliability*, vol. 69, no. 1, 2020,
  doi:10.1109/TR.2018.2882682.
- Quantile forest: N. Meinshausen, "Quantile Regression Forests", *Journal of Machine Learning
  Research*, vol. 7, 2006.
