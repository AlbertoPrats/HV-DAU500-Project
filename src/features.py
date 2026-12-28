"""Turn one recording (32,768 samples x 2 channels) into the inputs of the models."""
import numpy as np
from scipy import signal, stats

from config import CHANNELS, FS, N_SAMPLES, fault_frequencies

N_BANDS = 512               # spectrum for the CNN: 512 bands of 25 Hz
N_ENERGY_BANDS = 8          # band energies for the Random Forest: 8 bands of 1.6 kHz
FREQS = np.fft.rfftfreq(N_SAMPLES, 1 / FS)
WINDOW = np.hanning(N_SAMPLES)
HIGHPASS = signal.butter(4, 2000, "highpass", fs=FS, output="sos")


def log_spectrum(x):
    """Mean amplitude in 512 equally wide frequency bands, on a log scale."""
    amplitude = np.abs(np.fft.rfft((x - x.mean()) * WINDOW))[1:]        # without 0 Hz
    return np.log(amplitude.reshape(N_BANDS, -1).mean(axis=1) + 1e-6)


def envelope_spectrum(x):
    """Spectrum of the envelope: shows how often the impacts of a defect repeat."""
    envelope = np.abs(signal.hilbert(signal.sosfiltfilt(HIGHPASS, x)))
    # 4 / N gives amplitudes in g: 2 / N for a one-sided spectrum, times 2 for the Hann window
    return np.abs(np.fft.rfft((envelope - envelope.mean()) * WINDOW)) * 4 / N_SAMPLES


def time_features(x):
    """Level and shape of the vibration signal."""
    x = x - x.mean()
    size = np.abs(x)
    rms, peak, mean = np.sqrt(np.mean(x ** 2)), size.max(), size.mean()
    return {"rms": rms, "peak": peak, "kurtosis": stats.kurtosis(x), "skewness": stats.skew(x),
            "crest": peak / rms, "impulse": peak / mean, "shape": rms / mean}


def frequency_features(x):
    """Centre and entropy of the spectrum, and the log energy in 8 frequency bands."""
    freqs, power = signal.welch(x, FS, nperseg=2048)
    share = power / power.sum()
    out = {"centroid": (freqs * share).sum(), "entropy": stats.entropy(share)}
    for i, band in enumerate(np.array_split(power[1:], N_ENERGY_BANDS), start=1):
        out[f"band{i}"] = np.log(band.sum() + 1e-12)
    return out


def fault_features(x, shaft_hz):
    """Envelope peaks at the fault frequencies (3 harmonics), relative to the background.

    The search range around each harmonic allows for 2 % slip of the rolling elements."""
    envelope = envelope_spectrum(x)
    background = np.median(envelope[(FREQS > 5) & (FREQS < 1000)])
    out = {}
    for name, f0 in fault_frequencies(shaft_hz).items():
        peaks = [envelope[np.abs(FREQS - k * f0) <= 0.02 * k * f0 + 0.8].max() for k in (1, 2, 3)]
        out[f"env_{name}"] = np.log(np.mean(peaks) / background)
    return out


def recording_features(x, shaft_hz):
    """Return a dict with 42 features and the spectrum, shape (512, 2), of one recording.

    The names start with the channel (h_ or v_). The 8 fault-frequency features (*_env_*) are
    only used by the models if this is asked for."""
    features = {}
    for i, channel in enumerate(CHANNELS):
        s = x[:, i].astype(np.float64)
        parts = {**time_features(s), **frequency_features(s), **fault_features(s, shaft_hz)}
        features.update({f"{channel}_{name}": value for name, value in parts.items()})
    spectrum = np.stack([log_spectrum(x[:, i]) for i in range(len(CHANNELS))], axis=1)
    return features, spectrum.astype(np.float32)
