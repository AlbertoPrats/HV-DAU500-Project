"""Facts about the XJTU-SY bearing dataset and the folders used in this project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("BEARING_RAW", ROOT / "data" / "raw"))    # the downloaded dataset
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

FS = 25_600                 # sampling frequency [Hz]
N_SAMPLES = 32_768          # samples per recording (1.28 s); one recording per minute
CHANNELS = ("h", "v")       # horizontal and vertical accelerometer
CONDITIONS = {1: (35.0, 12), 2: (37.5, 11), 3: (40.0, 10)}      # shaft speed [Hz], load [kN]

# lifetime in minutes (= number of recordings) and fault, from the description of the dataset
BEARINGS = {
    "1_1": (123, "outer race"), "1_2": (161, "outer race"), "1_3": (158, "outer race"),
    "1_4": (122, "cage"), "1_5": (52, "inner + outer race"),
    "2_1": (491, "inner race"), "2_2": (161, "outer race"), "2_3": (533, "cage"),
    "2_4": (42, "outer race"), "2_5": (339, "outer race"),
    "3_1": (2538, "outer race"), "3_2": (2496, "inner, ball, cage, outer"),
    "3_3": (371, "inner race"), "3_4": (1515, "inner race"), "3_5": (114, "outer race"),
}

# geometry of the LDK UER204 bearing (contact angle 0)
BALL_DIAMETER, PITCH_DIAMETER, N_BALLS = 7.92, 34.55, 8         # [mm], [mm]


def condition(bearing):
    """Operating condition (1, 2 or 3) of a bearing such as "2_4"."""
    return int(bearing[0])


def fault_frequencies(shaft_hz):
    """Frequency [Hz] at which a defect on each part of the bearing is hit."""
    ratio = BALL_DIAMETER / PITCH_DIAMETER
    return {"BPFO": N_BALLS / 2 * shaft_hz * (1 - ratio),           # outer race
            "BPFI": N_BALLS / 2 * shaft_hz * (1 + ratio),           # inner race
            "BSF": shaft_hz / (2 * ratio) * (1 - ratio ** 2),       # ball
            "FTF": shaft_hz / 2 * (1 - ratio)}                      # cage
