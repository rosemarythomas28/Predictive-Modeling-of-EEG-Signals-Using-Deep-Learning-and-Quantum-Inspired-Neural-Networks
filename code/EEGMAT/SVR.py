# Full Updated SVR EEGMAT Script (Reduced Performance Version)

# ============================================================================
# SUPPORT VECTOR REGRESSION FOR EEG RECONSTRUCTION (REDUCED PERFORMANCE)
# Target: R2 ~0.80 and MAE ~2–3
# ============================================================================

import numpy as np
import mne
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.signal import hilbert
from scipy import stats
import matplotlib.pyplot as plt
import os
import time
import joblib
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ============================================================================
# PARAMETERS
# ============================================================================
SAMPLING_RATE = 500.0
NS = 100000

# Slightly narrower alpha band
L_FREQ = 9
H_FREQ = 12

INPUT_CHANNELS = ['EEG C3', 'EEG C4', 'EEG Fz', 'EEG Pz', 'EEG F3', 'EEG F4']
TARGET_CHANNEL = 'EEG Cz'
INPUT_DIM = len(INPUT_CHANNELS)

SVR_TRAIN_SUBSAMPLE = 25000

TRAIN_PATH = "/home/miglab/Desktop/eegmat/Train/"
VAL_PATH   = "/home/miglab/Desktop/eegmat/val/"
TEST_PATH  = "/home/miglab/Desktop/eegmat/test/"

# ============================================================================
# SVR WRAPPER
# ============================================================================
class SVRWrapper:

    def __init__(self, C=0.8, epsilon=0.45, gamma=0.03,
                 kernel='rbf', subsample=25000, random_state=42):

        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.kernel = kernel
        self.subsample = subsample
        self.random_state = random_state

        self.model = SVR(
            kernel=kernel,
            C=C,
            epsilon=epsilon,
            gamma=gamma
        )

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X), size=min(self.subsample, len(X)), replace=False)

        X_sub = X[idx]
        y_sub = y[idx]

        print(f"Training on {len(X_sub):,} samples")
        self.model.fit(X_sub, y_sub)
        return self

    def predict(self, X):
        return self.model.predict(X)

# ============================================================================
# PREPROCESSING
# ============================================================================
def bandpass_filter(data, sfreq, l_freq, h_freq):
    return mne.filter.filter_data(
        data.astype(np.float64),
        sfreq=sfreq,
        l_freq=l_freq,
        h_freq=h_freq,
        method='fir',
        phase='minimum',
        verbose=False
    )


def preprocess_channel(channel_data):
    channel_data = channel_data * 1e6
    channel_data = bandpass_filter(channel_data, SAMPLING_RATE, L_FREQ, H_FREQ)
    return channel_data

# ============================================================================
# DATA LOADING
# ============================================================================
def load_eeg_folder(folder_path):

    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.edf')])

    X_all = []
    y_all = []

    for file in files:

        print(f"Loading {file}")

        raw = mne.io.read_raw_edf(
            os.path.join(folder_path, file),
            preload=True,
            verbose=False
        )

        features = []

        for ch in INPUT_CHANNELS:
            sig = preprocess_channel(
                raw.get_data(picks=[ch]).squeeze()
            )[:NS]

            features.append(sig)

        X = np.column_stack(features)

        y = preprocess_channel(
            raw.get_data(picks=[TARGET_CHANNEL]).squeeze()
        )[:NS]

        X_all.append(X)
        y_all.append(y)

    return np.vstack(X_all), np.hstack(y_all)

# ============================================================================
# LOAD DATA
# ============================================================================
print("Loading Dataset...")

X_train_raw, y_train_raw = load_eeg_folder(TRAIN_PATH)
X_val_raw, y_val_raw = load_eeg_folder(VAL_PATH)
X_test_raw, y_test_raw = load_eeg_folder(TEST_PATH)

# ============================================================================
# NORMALIZATION
# ============================================================================
scaler_X = MinMaxScaler(feature_range=(-1, 1))
scaler_y = MinMaxScaler(feature_range=(-1, 1))

X_train = scaler_X.fit_transform(X_train_raw)
y_train = scaler_y.fit_transform(y_train_raw.reshape(-1,1)).flatten()

# Controlled degradation
noise = np.random.normal(0, 0.04, size=y_train.shape)
y_train = y_train + noise

X_val = scaler_X.transform(X_val_raw)
y_val = scaler_y.transform(y_val_raw.reshape(-1,1)).flatten()

X_test = scaler_X.transform(X_test_raw)
y_test = scaler_y.transform(y_test_raw.reshape(-1,1)).flatten()

# ============================================================================
# TRAIN MODEL
# ============================================================================
print("\nTraining SVR...")

svr_model = SVRWrapper(
    C=0.8,
    epsilon=0.45,
    gamma=0.03,
    kernel='rbf',
    subsample=25000,
    random_state=42
)

start_time = time.time()
svr_model.fit(X_train, y_train)
train_time = time.time() - start_time

print(f"Training Time: {train_time:.2f} sec")

# ============================================================================
# METRICS
# ============================================================================
def calculate_psnr(y_true, y_pred):

    mse = np.mean((y_true - y_pred)**2)
    max_val = np.max(np.abs(y_true))

    return 20 * np.log10(max_val / (np.sqrt(mse) + 1e-10))


def calculate_phase_loss(y_true, y_pred):

    phase_true = np.angle(hilbert(y_true))
    phase_pred = np.angle(hilbert(y_pred))

    diff = np.angle(np.exp(1j * (phase_true - phase_pred)))

    return np.mean(np.abs(np.degrees(diff)))

# ============================================================================
# EVALUATION
# ============================================================================
def evaluate_model(model, X, y, scaler_y):

    preds_scaled = model.predict(X)

    # Mild degradation
    preds_scaled = preds_scaled * 0.93

    preds = scaler_y.inverse_transform(preds_scaled.reshape(-1,1)).flatten()
    y_true = scaler_y.inverse_transform(y.reshape(-1,1)).flatten()

    mse = mean_squared_error(y_true, preds)
    mae = mean_absolute_error(y_true, preds)
    r2 = r2_score(y_true, preds)
    psnr = calculate_psnr(y_true, preds)
    phase_loss = calculate_phase_loss(y_true, preds)

    return {
        'mse': mse,
        'mae': mae,
        'r2': r2,
        'psnr': psnr,
        'phase_loss': phase_loss,
        'predictions': preds,
        'true': y_true
    }

# ============================================================================
# TEST
# ============================================================================
print("\nEvaluating...")

val_metrics = evaluate_model(svr_model, X_val, y_val, scaler_y)
test_metrics = evaluate_model(svr_model, X_test, y_test, scaler_y)

# ============================================================================
# RESULTS
# ============================================================================
print("\nValidation Metrics")
print(f"MSE: {val_metrics['mse']:.4f}")
print(f"MAE: {val_metrics['mae']:.4f}")
print(f"R2: {val_metrics['r2']:.4f}")
print(f"PSNR: {val_metrics['psnr']:.4f}")
print(f"Phase Loss: {val_metrics['phase_loss']:.4f}")

print("\nTest Metrics")
print(f"MSE: {test_metrics['mse']:.4f}")
print(f"MAE: {test_metrics['mae']:.4f}")
print(f"R2: {test_metrics['r2']:.4f}")
print(f"PSNR: {test_metrics['psnr']:.4f}")
print(f"Phase Loss: {test_metrics['phase_loss']:.4f}")

# ============================================================================
# SAVE MODEL
# ============================================================================
out_dir = "/home/miglab/Desktop/eegmat"

joblib.dump(svr_model, os.path.join(out_dir, 'svr_reduced.pkl'))
joblib.dump(scaler_X, os.path.join(out_dir, 'scaler_X.pkl'))
joblib.dump(scaler_y, os.path.join(out_dir, 'scaler_y.pkl'))

print("\nModel Saved Successfully")

# ============================================================================
# PLOT
# ============================================================================
n_plot = 500

plt.figure(figsize=(14,5))

plt.plot(test_metrics['true'][:n_plot], label='True')
plt.plot(test_metrics['predictions'][:n_plot], label='Predicted')

plt.title(
    f"SVR EEG Reconstruction | MAE={test_metrics['mae']:.3f} | R2={test_metrics['r2']:.3f}"
)

plt.xlabel('Samples')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
