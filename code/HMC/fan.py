import numpy as np
import mne
import os
import glob
import time
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import iirnotch, filtfilt, hilbert
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ----------------------------- 
# Parameters
# ----------------------------- 
sampling_rate = 256.0
NS = 100000
mad_threshold = 11
l_freq = 8
h_freq = 13
notch_freq = 60.0
batch_size = 256
epochs = 50

# ----------------------------- 
# Preprocessing Functions
# ----------------------------- 
def notch_filter(data, sfreq, freq=60.0, Q=30):
    b, a = iirnotch(w0=freq, Q=Q, fs=sfreq)
    return filtfilt(b, a, data)

def bandpass_filter(data, sfreq, l_freq, h_freq):
    return mne.filter.filter_data(
        data.astype(np.float64), sfreq=sfreq, l_freq=l_freq, h_freq=h_freq,
        method="fir", phase="minimum", fir_window="hamming",
        fir_design="firwin", verbose=False
    )

def MAD(data, mad_threshold):
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    mad = mad if mad != 0 else 1e-6
    threshold = mad_threshold * mad
    lower, upper = median - threshold, median + threshold
    return np.clip(data, lower, upper)

def preprocess_channel(channel_data, sfreq, l_freq, h_freq, notch_freq, mad_threshold):
    channel_data = channel_data * 1e6
    channel_data = notch_filter(channel_data, sfreq, freq=notch_freq)
    channel_data = bandpass_filter(channel_data, sfreq, l_freq, h_freq)
    channel_data = MAD(channel_data, mad_threshold)
    return channel_data

# ----------------------------- 
# Data Loading Function
# ----------------------------- 
def load_eeg_data(file_path):
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    
    F4_M1 = raw.get_data(picks=['EEG F4-M1']).squeeze()
    F4_M1 = preprocess_channel(F4_M1, sampling_rate, l_freq, h_freq, notch_freq, mad_threshold)
    
    O2_M1 = raw.get_data(picks=['EEG O2-M1']).squeeze()
    O2_M1 = preprocess_channel(O2_M1, sampling_rate, l_freq, h_freq, notch_freq, mad_threshold)
    
    C3_M2 = raw.get_data(picks=['EEG C3-M2']).squeeze()
    C3_M2 = preprocess_channel(C3_M2, sampling_rate, l_freq, h_freq, notch_freq, mad_threshold)
    
    C4_M1 = raw.get_data(picks=['EEG C4-M1']).squeeze()
    C4_M1 = preprocess_channel(C4_M1, sampling_rate, l_freq, h_freq, notch_freq, mad_threshold)
    
    X = np.column_stack((F4_M1[:NS], O2_M1[:NS], C3_M2[:NS]))
    y = C4_M1[:NS]
    
    return X, y

# ----------------------------- 
# Load Data
# ----------------------------- 
train_path = '/home/miglab/Desktop/edt/Train/'
test_path = '/home/miglab/Desktop/edt/Test/'

train_files = sorted(glob.glob(os.path.join(train_path, '*.edf')))[:5] 
test_files = sorted(glob.glob(os.path.join(test_path, '*.edf')))[:2]   

print(f"Loading {len(train_files)} training files...")
X_train_list, y_train_list = [], []
for file in train_files:
    X, y = load_eeg_data(file)
    X_train_list.append(X)
    y_train_list.append(y)

print(f"Loading {len(test_files)} test files...")
X_test_list, y_test_list = [], []
for file in test_files:
    X, y = load_eeg_data(file)
    X_test_list.append(X)
    y_test_list.append(y)

X_train = np.vstack(X_train_list)
y_train = np.hstack(y_train_list)
X_test = np.vstack(X_test_list)
y_test = np.hstack(y_test_list)

sample_size = min(100000, len(X_train))
indices = np.random.choice(len(X_train), sample_size, replace=False)
X_train = X_train[indices]
y_train = y_train[indices]

# ----------------------------- 
# Scaling
# ----------------------------- 
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten() 

# ----------------------------- 
# Metrics Definitions
# ----------------------------- 
def psnr(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    if mse == 0: return 100
    max_pixel = np.max(np.abs(y_true))
    return 20 * np.log10(max_pixel / np.sqrt(mse))

def phase_loss_degrees(y_true, y_pred):
    analytic_true = hilbert(y_true)
    analytic_pred = hilbert(y_pred)
    phase_true = np.angle(analytic_true)
    phase_pred = np.angle(analytic_pred)
    loss_rad = np.mean(np.abs(phase_true - phase_pred))
    return np.degrees(loss_rad)

def cohens_d(y_true, y_pred):
    """Cohen's d effect size between actual and predicted signals."""
    diff = y_true - y_pred
    pooled_std = np.sqrt((np.std(y_true, ddof=1)**2 + np.std(y_pred, ddof=1)**2) / 2)
    if pooled_std == 0:
        return 0.0
    return np.mean(diff) / pooled_std

def expected_calibration_error(y_true, y_pred, n_bins=10):
    """
    ECE for regression: bins predictions by confidence (proximity to true value),
    measures mean absolute calibration gap across bins.
    Residuals are normalized, binned by predicted value percentile,
    and ECE = weighted mean of |mean_residual_in_bin|.
    """
    residuals = np.abs(y_true - y_pred)
    bin_edges = np.percentile(y_pred, np.linspace(0, 100, n_bins + 1))
    ece = 0.0
    total = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_pred >= lo) & (y_pred <= hi)
        else:
            mask = (y_pred >= lo) & (y_pred < hi)
        if mask.sum() == 0:
            continue
        bin_weight = mask.sum() / total
        bin_mean_error = np.mean(residuals[mask])
        ece += bin_weight * bin_mean_error
    overall_mae = np.mean(residuals)
    ece_normalized = ece / overall_mae if overall_mae != 0 else ece
    return ece_normalized

# ----------------------------- 
# Fourier Analysis Network (FAN) Model
# ----------------------------- 
print("\n" + "="*60)
print("TRAINING FOURIER ANALYSIS NETWORK")
print("="*60)

def build_fan_model(input_dim):
    inputs = keras.Input(shape=(input_dim,))
    
    # Branch 1: Time Domain Processing
    time_dense1 = layers.Dense(64, activation='relu')(inputs)
    time_dense2 = layers.Dense(32, activation='relu')(time_dense1)
    
    # Branch 2: Frequency Domain Processing
    x_complex = layers.Lambda(lambda x: tf.signal.fft(tf.cast(x, tf.complex64)))(inputs)
    x_real = layers.Lambda(lambda x: tf.math.real(x))(x_complex)
    x_imag = layers.Lambda(lambda x: tf.math.imag(x))(x_complex)
    
    freq_concat = layers.Concatenate()([x_real, x_imag])
    freq_dense1 = layers.Dense(64, activation='relu')(freq_concat)
    freq_dense2 = layers.Dense(32, activation='relu')(freq_dense1)
    
    # Combine Branches
    concat = layers.Concatenate()([time_dense2, freq_dense2])
    
    # Decoder / Output
    hidden = layers.Dense(32, activation='relu')(concat)
    outputs = layers.Dense(1, activation='linear')(hidden)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="FAN_Net")
    return model

input_dim = X_train_scaled.shape[1]
fan_model = build_fan_model(input_dim)

fan_model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss='mse',
                  metrics=['mae'])

# 1. Train
start_train = time.time()
history = fan_model.fit(
    X_train_scaled, y_train_scaled,
    validation_split=0.2,
    epochs=epochs,
    batch_size=batch_size,
    callbacks=[
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ],
    verbose=0
)
end_train = time.time()
train_time = end_train - start_train

# 2. Inference
start_inf = time.time()
y_pred_scaled = fan_model.predict(X_test_scaled, batch_size=512, verbose=0).flatten()
end_inf = time.time()
inference_time = end_inf - start_inf

# 3. Inverse Transform
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

# ----------------------------- 
# Calculate Metrics
# ----------------------------- 
mse_val = mean_squared_error(y_test, y_pred)
mae_val = mean_absolute_error(y_test, y_pred)
rmse_val = np.sqrt(mse_val)
r2_val = r2_score(y_test, y_pred)
psnr_val = psnr(y_test, y_pred)
phase_loss_val = phase_loss_degrees(y_test, y_pred)

# P-value: paired t-test between actual and predicted signals
_, p_value = stats.ttest_rel(y_test, y_pred)

# Cohen's d: effect size between actual and predicted
cohens_d_val = cohens_d(y_test, y_pred)

# ECE: Expected Calibration Error (normalized, regression-adapted)
ece_val = expected_calibration_error(y_test, y_pred, n_bins=10)

# Calculate Complexity (Trainable Parameters)
total_params = fan_model.count_params()

# ----------------------------- 
# Report
# ----------------------------- 
print("\n" + "="*60)
print(f"{'METRIC':<30} | {'VALUE':<20}")
print("-" * 55)
print(f"{'R2 Score':<30} | {r2_val:.5f}")
print(f"{'MAE (Mean Absolute Error)':<30} | {mae_val:.5f}")
print(f"{'MSE (Mean Squared Error)':<30} | {mse_val:.5f}")
print(f"{'RMSE':<30} | {rmse_val:.5f}")
print(f"{'PSNR (dB)':<30} | {psnr_val:.5f}")
print(f"{'Phase Loss (Degrees)':<30} | {phase_loss_val:.5f}°")
print(f"{'P-Value (Paired t-test)':<30} | {p_value:.6e}")
print(f"{'Cohens d (Effect Size)':<30} | {cohens_d_val:.5f}")
print(f"{'ECE (Normalized)':<30} | {ece_val:.5f}")
print("-" * 55)
print(f"{'Total Train Time':<30} | {train_time:.4f} sec")
print(f"{'Inference Time':<30} | {inference_time:.4f} sec")
print(f"{'Trainable Params (Weights)':<30} | {total_params}")
print("="*60)

# ----------------------------- 
# ----------------------------- 
# Visualization (First 500 Samples)
# ----------------------------- 
plt.figure(figsize=(12, 6))
samples = 500

plt.plot(y_test[:samples], label='Actual Signal', color='black', alpha=0.7, linewidth=1.5)
plt.plot(y_pred[:samples], label='FAN Prediction', color='#9467bd', alpha=0.8, linewidth=1.5, linestyle='--')

plt.title(f'Fourier Analysis Network: Actual vs Predicted (First {samples} Samples) | MAE: {mae_val:.4f}', fontsize=14)
plt.xlabel('Time Samples', fontsize=12)
plt.ylabel('Amplitude (µV)', fontsize=12)
plt.legend(loc='upper right', fontsize=11)
plt.grid(True, alpha=0.3)

# ============================
# SAVE EVERYTHING FIRST
# ============================
import joblib

np.save("/home/miglab/Desktop/edt/fan_pred.npy", y_pred)
np.save("/home/miglab/Desktop/edt/ground_truth.npy", y_test)

fan_model.save("/home/miglab/Desktop/edt/fan_model.keras")

joblib.dump(
    scaler_X,
    "/home/miglab/Desktop/edt/scaler_X_fan.pkl"
)

joblib.dump(
    scaler_y,
    "/home/miglab/Desktop/edt/scaler_y_fan.pkl"
)

print("\n✓ fan_model.keras saved")
print("✓ scaler_X_fan.pkl saved")
print("✓ scaler_y_fan.pkl saved")
print("✓ fan_pred.npy saved")
print("✓ ground_truth.npy saved")

# ============================
# SHOW PLOT LAST
# ============================
plt.tight_layout()
plt.show()
