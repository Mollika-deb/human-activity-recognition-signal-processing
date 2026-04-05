import numpy as np
import scipy
from signal_processing_functions import min_max_normalize


# data shape: (6, size)  i.e. 6 signals (axes) x time samples
# axis order:
#     0: thigh_x
#     1: thigh_y
#     2: thigh_z
#     3: wrist_x
#     4: wrist_y
#     5: wrist_z


def get_activity_features(data: np.ndarray, size: int, fs: float) -> np.ndarray:
    """Feature extraction scaffold inspired by Logacjov et al., HARTH (2021)."""
    features = []

    # =========================================================
    # Gravity vs movement split
    # =========================================================
    gravity = np.zeros((len(data), size))
    movement = np.zeros((len(data), size))

    sos = scipy.signal.butter(4, 1.0, btype="lowpass", fs=fs, output="sos")

    for i in range(len(gravity)):
        gravity[i, :] = scipy.signal.sosfiltfilt(sos, data[i, :])
        movement[i, :] = data[i, :] - gravity[i, :]

    # =========================================================
    # Derived magnitude signals
    # =========================================================
    thigh_mag = np.linalg.norm(data[0:3, :], axis=0)
    wrist_mag = np.linalg.norm(data[3:6, :], axis=0)
    move_thigh_mag = np.linalg.norm(movement[0:3, :], axis=0)
    move_wrist_mag = np.linalg.norm(movement[3:6, :], axis=0)

    # =========================================================
    # 1. Statistical Features (Gravity)
    # Posture related (lying, sitting, standing)
    # =========================================================
    features.append(np.mean(gravity, axis=1))
    features.append(np.std(gravity, axis=1))
    features.append(np.var(gravity, axis=1))
    features.append(np.max(gravity, axis=1) - np.min(gravity, axis=1))

    # =========================================================
    # 2. Statistical Features (Movement)
    # Movement intensity (walking, jogging, stairs)
    # =========================================================
    features.append(np.mean(movement, axis=1))
    features.append(np.std(movement, axis=1))
    features.append(np.var(movement, axis=1))
    features.append(np.max(movement, axis=1) - np.min(movement, axis=1))

    # Magnitude statistics
    features.append([np.mean(thigh_mag), np.std(thigh_mag)])
    features.append([np.mean(wrist_mag), np.std(wrist_mag)])
    features.append([np.mean(move_thigh_mag), np.std(move_thigh_mag)])
    features.append([np.mean(move_wrist_mag), np.std(move_wrist_mag)])

    # =========================================================
    # 3. Frequency-Domain Features
    # Detect periodic activities (walking, jogging, cycling)
    # =========================================================
    freqs = np.fft.rfftfreq(size, d=1/fs)

    for axis in movement:
        fft_vals = np.abs(np.fft.rfft(axis))

        dominant_freq = freqs[np.argmax(fft_vals)]
        spectral_energy = np.sum(fft_vals ** 2)

        features.append([dominant_freq])
        features.append([spectral_energy])

    # =========================================================
    # 4. Shape / Event Features
    # Oscillation behaviour
    # =========================================================
    for axis in movement:
        zero_crossings = np.sum(np.diff(np.sign(axis)) != 0)
        features.append([zero_crossings])

    # =========================================================
    # 5. Polynomial Trend Features
    # Capture posture transitions
    # =========================================================
    t = np.arange(size)
    for axis in gravity:
        coeffs = np.polyfit(t, axis, 1)   # linear fit
        slope = coeffs[0]
        features.append([slope])

    # =========================================================
    # 6. Correlation Features
    # Capture coordination between sensors
    # =========================================================
    corr = axes_corr(data)
    features.append(corr)

    # =========================================================
    # Normalization (per window)
    # =========================================================
    for i, feat in enumerate(features):
        features[i] = min_max_normalize(feat)

    features = np.ravel(features)
    features = np.nan_to_num(features)

    return np.ravel(features)


# =============================================================
# Correlation function
# =============================================================
def axes_corr(data):
    """
    Compute correlation between all 6 axes and between thigh/wrist magnitudes.
    Assumes data shape is (6, size):
      [thigh_x, thigh_y, thigh_z, wrist_x, wrist_y, wrist_z]
    """
    eps = 1e-8
    corr = []

    # Axis-axis correlations
    for i in range(6):
        for j in range(i + 1, 6):
            x = data[i, :]
            y = data[j, :]
            denom = (np.std(x) * np.std(y)) + eps
            corr.append((np.mean(x * y) - np.mean(x) * np.mean(y)) / denom)

    # Magnitude correlation (thigh vs wrist)
    thigh_mag = np.linalg.norm(data[0:3, :], axis=0)
    wrist_mag = np.linalg.norm(data[3:6, :], axis=0)
    denom = (np.std(thigh_mag) * np.std(wrist_mag)) + eps
    corr.append((np.mean(thigh_mag * wrist_mag) - np.mean(thigh_mag) * np.mean(wrist_mag)) / denom)

    return np.array(corr)
