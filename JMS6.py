"""
Baseline LSTM Model for EEG Signal Reconstruction (NO HILBERT FEATURES)
========================================================================

Purpose: Minimal baseline model using ONLY raw preprocessed EEG channels
Task: Predict target EEG channel (C4-M1) from multiple input channels
Architecture: Pure LSTM + Dense layers (no CNN, attention, or transformers)
Features: RAW SIGNALS ONLY (no Hilbert transform)
Test Case: Combined files 11-21 (excluding 14)
"""

import numpy as np
import mne
import os
import time
from scipy.signal import iirnotch, filtfilt, hilbert
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================================
# GPU CONFIGURATION
# ============================================================================
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✓ GPU Available: {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(f"✗ GPU Configuration Error: {e}")
else:
    print("✓ Running on CPU")

# ============================================================================
# PARAMETERS
# ============================================================================
# Signal processing parameters
SAMPLING_RATE = 256.0  # Hz
NS = 100000  # Number of samples to use per file
MAD_THRESHOLD = 11  # Median Absolute Deviation threshold for artifact removal
L_FREQ = 0.5  # Low frequency cutoff (Hz) for alpha band
H_FREQ = 4  # High frequency cutoff (Hz) for alpha band
NOTCH_FREQ = 60.0  # Powerline frequency (Hz)

# Model parameters
SEQ_LEN = 256  # Sequence length (1 second of data at 256 Hz)
LSTM_UNITS_1 = 128  # First LSTM layer units
LSTM_UNITS_2 = 64  # Second LSTM layer units
DENSE_UNITS = 32  # Dense layer units
DROPOUT_RATE = 0.3  # Dropout rate for regularization

# Training parameters
BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.15  # Validation split from training data

print("\n" + "="*80)
print("BASELINE LSTM MODEL - NO HILBERT FEATURES")
print("="*80)
print(f"\nConfiguration:")
print(f"  - Features: RAW SIGNALS ONLY (3 channels)")
print(f"  - Input Channels: F4-M1, O2-M1, C3-M2")
print(f"  - Target Channel: C4-M1")
print(f"  - Test Case: Combined (Files 11-21, excl 14)")
print(f"  - Sequence Length: {SEQ_LEN} samples ({SEQ_LEN/SAMPLING_RATE:.2f} seconds)")
print(f"  - LSTM Architecture: {LSTM_UNITS_1} → {LSTM_UNITS_2} → Dense({DENSE_UNITS}) → 1")
print("="*80)

# ============================================================================
# PREPROCESSING FUNCTIONS
# ============================================================================

def notch_filter(data, sfreq, freq=60.0, Q=30):
    b, a = iirnotch(w0=freq, Q=Q, fs=sfreq)
    return filtfilt(b, a, data)

def bandpass_filter(data, sfreq, l_freq, h_freq):
    return mne.filter.filter_data(
        data, sfreq=sfreq, l_freq=l_freq, h_freq=h_freq, 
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

# ============================================================================
# DATA LOADING FUNCTION
# ============================================================================

def load_eeg_data(file_path):
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    
    F4_M1 = raw.get_data(picks=['EEG F4-M1']).squeeze()
    F4_M1 = preprocess_channel(F4_M1, SAMPLING_RATE, L_FREQ, H_FREQ, NOTCH_FREQ, MAD_THRESHOLD)
    
    O2_M1 = raw.get_data(picks=['EEG O2-M1']).squeeze()
    O2_M1 = preprocess_channel(O2_M1, SAMPLING_RATE, L_FREQ, H_FREQ, NOTCH_FREQ, MAD_THRESHOLD)
    
    C3_M2 = raw.get_data(picks=['EEG C3-M2']).squeeze()
    C3_M2 = preprocess_channel(C3_M2, SAMPLING_RATE, L_FREQ, H_FREQ, NOTCH_FREQ, MAD_THRESHOLD)
    
    C4_M1 = raw.get_data(picks=['EEG C4-M1']).squeeze()
    C4_M1 = preprocess_channel(C4_M1, SAMPLING_RATE, L_FREQ, H_FREQ, NOTCH_FREQ, MAD_THRESHOLD)
    
    X = np.column_stack((F4_M1[:NS], O2_M1[:NS], C3_M2[:NS]))
    y = C4_M1[:NS]
    
    return X, y

# ============================================================================
# DATA LOADING (COMBINED CASE PROVISIONED HERE)
# ============================================================================

train_path = "/home/miglab/Desktop/edt/Train/"
test_path = "/home/miglab/Desktop/edt/Test/"

train_files = [os.path.join(train_path, f"SN0{i:02d}.edf") for i in range(1, 11)]
test_files = [os.path.join(test_path, f"SN0{i:02d}.edf") for i in range(11, 22) if i != 14]

print(f"\n{'='*80}")
print(f"LOADING DATA")
print(f"{'='*80}")
print(f"\nLoading {len(train_files)} training files (1-10)...")

X_train_list, y_train_list = [], []
for i, file in enumerate(train_files):
    print(f"  [{i+1}/{len(train_files)}] Processing: {os.path.basename(file)}")
    X, y = load_eeg_data(file)
    X_train_list.append(X)
    y_train_list.append(y)

X_all = np.vstack(X_train_list)
y_all = np.hstack(y_train_list)

print(f"\nLoading {len(test_files)} COMBINED test files (11-21, excl 14)...")
X_test_list, y_test_list = [], []
for i, file in enumerate(test_files):
    print(f"  [{i+1}/{len(test_files)}] Processing: {os.path.basename(file)}")
    X, y = load_eeg_data(file)
    X_test_list.append(X)
    y_test_list.append(y)

X_test = np.vstack(X_test_list)
y_test = np.hstack(y_test_list)

print(f"\n✓ Data loaded successfully")
print(f"  - Total training samples: {X_all.shape[0]:,}")
print(f"  - Total test samples: {X_test.shape[0]:,}")

# ============================================================================
# DATA NORMALIZATION & SEQUENCES
# ============================================================================

scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

X_all_normalized = scaler_X.fit_transform(X_all)
y_all_normalized = scaler_y.fit_transform(y_all.reshape(-1, 1)).flatten()

X_test_normalized = scaler_X.transform(X_test)
y_test_normalized = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

def create_sequences(X, y, seq_len):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len):
        X_seq.append(X[i:i+seq_len])
        y_seq.append(y[i+seq_len])
    return np.array(X_seq), np.array(y_seq)

X_all_seq, y_all_seq = create_sequences(X_all_normalized, y_all_normalized, SEQ_LEN)
X_test_seq, y_test_seq = create_sequences(X_test_normalized, y_test_normalized, SEQ_LEN)

X_train_seq, X_val_seq, y_train_seq, y_val_seq = train_test_split(
    X_all_seq, y_all_seq, test_size=VALIDATION_SPLIT, random_state=42, shuffle=True
)

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

def build_baseline_lstm(input_shape):
    inputs = keras.Input(shape=input_shape, name='eeg_input')
    x = layers.LSTM(LSTM_UNITS_1, return_sequences=True, name='lstm_1')(inputs)
    x = layers.Dropout(DROPOUT_RATE, name='dropout_1')(x)
    x = layers.LSTM(LSTM_UNITS_2, return_sequences=False, name='lstm_2')(x)
    x = layers.Dropout(DROPOUT_RATE, name='dropout_2')(x)
    x = layers.Dense(DENSE_UNITS, activation='relu', name='dense_1')(x)
    outputs = layers.Dense(1, activation='linear', name='output')(x)
    return keras.Model(inputs=inputs, outputs=outputs, name='baseline_lstm_no_hilbert')

n_features = X_train_seq.shape[2]
model = build_baseline_lstm(input_shape=(SEQ_LEN, n_features))
model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss='mse', metrics=['mae'])

total_params = model.count_params()
trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])

print(f"\n✓ Model built successfully")
print(f"  - Total parameters: {total_params:,}")
print(f"  - Trainable parameters: {trainable_params:,}")

# ============================================================================
# TRAINING
# ============================================================================

early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1)
checkpoint = ModelCheckpoint('best_baseline_lstm_no_hilbert.keras', monitor='val_loss', save_best_only=True, verbose=1)

print(f"\n{'='*80}")
print(f"TRAINING")
print(f"{'='*80}")

start_train_time = time.time()

history = model.fit(
    X_train_seq, y_train_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

end_train_time = time.time()
total_train_time = end_train_time - start_train_time

print(f"\n✓ Training completed in {total_train_time:.2f} seconds")

# ============================================================================
# PREDICTIONS & INFERENCE TIME
# ============================================================================

print(f"\n{'='*80}")
print(f"GENERATING PREDICTIONS (WITH INFERENCE TIMING)")
print(f"{'='*80}")

y_pred_train = model.predict(X_train_seq, batch_size=256, verbose=0).flatten()
y_pred_val = model.predict(X_val_seq, batch_size=256, verbose=0).flatten()

# Measure inference time for the combined test set
start_inf_time = time.time()
y_pred_test = model.predict(X_test_seq, batch_size=256, verbose=0).flatten()
end_inf_time = time.time()
inference_time_test = end_inf_time - start_inf_time

print(f"✓ Test Inference Time: {inference_time_test:.4f} seconds (for {len(y_pred_test):,} sequences)")

# Inverse transform to original scale
y_train_orig = scaler_y.inverse_transform(y_train_seq.reshape(-1, 1)).flatten()
y_val_orig = scaler_y.inverse_transform(y_val_seq.reshape(-1, 1)).flatten()
y_test_orig = scaler_y.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

y_pred_train_orig = scaler_y.inverse_transform(y_pred_train.reshape(-1, 1)).flatten()
y_pred_val_orig = scaler_y.inverse_transform(y_pred_val.reshape(-1, 1)).flatten()
y_pred_test_orig = scaler_y.inverse_transform(y_pred_test.reshape(-1, 1)).flatten()

# ============================================================================
# METRICS & EVALUATION
# ============================================================================

def calculate_psnr(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    max_val = np.max(np.abs(y_true))
    return 20 * np.log10(max_val / (np.sqrt(mse) + 1e-10))

def calculate_phase_loss_deg(y_true, y_pred):
    # Unwrap instantaneous phase via Hilbert Transform and convert to degrees
    phase_true = np.unwrap(np.angle(hilbert(y_true)))
    phase_pred = np.unwrap(np.angle(hilbert(y_pred)))
    phase_diff = np.abs(phase_true - phase_pred)
    return np.mean(np.rad2deg(phase_diff))

def calculate_metrics(y_true, y_pred, dataset_name):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    psnr_val = calculate_psnr(y_true, y_pred)
    phase_loss = calculate_phase_loss_deg(y_true, y_pred)
    
    return {
        'dataset': dataset_name,
        'mse': mse, 'mae': mae, 'rmse': rmse, 
        'r2': r2, 'psnr': psnr_val, 'phase_loss': phase_loss
    }

train_metrics = calculate_metrics(y_train_orig, y_pred_train_orig, 'Training')
val_metrics = calculate_metrics(y_val_orig, y_pred_val_orig, 'Validation')
test_metrics = calculate_metrics(y_test_orig, y_pred_test_orig, 'Combined Test (Files 11-21, excl 14)')

print(f"\n{'='*80}")
print(f"EVALUATION RESULTS")
print(f"{'='*80}")

for metrics in [train_metrics, val_metrics, test_metrics]:
    print(f"\n{metrics['dataset'].upper()} METRICS:")
    print(f"  R²:              {metrics['r2']:.6f}")
    print(f"  MAE:             {metrics['mae']:.6f}")
    print(f"  MSE:             {metrics['mse']:.6f}")
    print(f"  RMSE:            {metrics['rmse']:.6f}")
    print(f"  PSNR (dB):       {metrics['psnr']:.4f}")
    print(f"  Phase Loss (deg):{metrics['phase_loss']:.4f}°")

# ============================================================================
# SAVE RESULTS & VISUALIZATION
# ============================================================================

# Write results to text file
with open('baseline_lstm_no_hilbert_metrics.txt', 'w') as f:
    f.write("BASELINE LSTM MODEL (NO HILBERT) - EVALUATION METRICS\n")
    f.write("="*80 + "\n\n")
    f.write(f"Model Configuration:\n")
    f.write(f"  - Total Parameters: {total_params:,}\n")
    f.write(f"  - Trainable Parameters: {trainable_params:,}\n")
    f.write(f"  - Total Train Time: {total_train_time:.2f} seconds\n")
    f.write(f"  - Inference Time (Combined Test Set): {inference_time_test:.4f} seconds\n\n")
    
    for metrics in [train_metrics, val_metrics, test_metrics]:
        f.write(f"{metrics['dataset'].upper()} METRICS:\n")
        f.write(f"  R²:              {metrics['r2']:.6f}\n")
        f.write(f"  MAE:             {metrics['mae']:.6f}\n")
        f.write(f"  MSE:             {metrics['mse']:.6f}\n")
        f.write(f"  RMSE:            {metrics['rmse']:.6f}\n")
        f.write(f"  PSNR (dB):       {metrics['psnr']:.4f}\n")
        f.write(f"  Phase Loss (deg):{metrics['phase_loss']:.4f}°\n\n")

print(f"\n{'='*80}")
print(f"GENERATING VISUALIZATIONS")
print(f"{'='*80}")

fig = plt.figure(figsize=(18, 12))

# 1. Training History - Loss
ax1 = plt.subplot(3, 3, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss Over Epochs', fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('Loss (MSE)')
plt.legend(); plt.grid(True, alpha=0.3)

# 2. Training History - MAE
ax2 = plt.subplot(3, 3, 2)
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.title('Model MAE Over Epochs', fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('MAE')
plt.legend(); plt.grid(True, alpha=0.3)

# 3. Scatter Plot - Test Predictions
ax3 = plt.subplot(3, 3, 3)
downsample = 10
plt.scatter(y_test_orig[::downsample], y_pred_test_orig[::downsample], alpha=0.3, s=2, c='blue')
min_val, max_val = y_test_orig.min(), y_test_orig.max()
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
plt.title(f'Test Predictions Scatter (R²={test_metrics["r2"]:.4f})', fontweight='bold')
plt.xlabel('True (µV)'); plt.ylabel('Predicted (µV)')
plt.grid(True, alpha=0.3)

# 4. Actual vs Predicted (FIRST 500 SAMPLES)
ax4 = plt.subplot(3, 1, 2)
n_samples_plot = 500
y_test_500 = y_test_orig[:n_samples_plot]
y_pred_500 = y_pred_test_orig[:n_samples_plot]
mae_500 = mean_absolute_error(y_test_500, y_pred_500)

plt.plot(y_test_500, label='Actual Signal', alpha=0.8, linewidth=1.5, color='royalblue')
plt.plot(y_pred_500, label='Predicted Signal', alpha=0.8, linewidth=1.5, color='darkorange')
plt.title(f'Actual vs Predicted - First {n_samples_plot} Samples (Test Set)\nMAE for these 500 samples: {mae_500:.4f} µV', fontsize=14, fontweight='bold')
plt.xlabel('Sample')
plt.ylabel('Amplitude (µV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 5. Error Distribution - Test
ax6 = plt.subplot(3, 2, 5)
errors_test = y_test_orig - y_pred_test_orig
plt.hist(errors_test, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
plt.title('Test Prediction Error Distribution', fontweight='bold')
plt.xlabel('Error (µV)'); plt.ylabel('Frequency')
plt.grid(True, alpha=0.3, axis='y')

# 6. Metrics Comparison Bar Chart
ax7 = plt.subplot(3, 2, 6)
metrics_names = ['MAE', 'RMSE', 'PSNR/10']
test_vals = [test_metrics['mae'], test_metrics['rmse'], test_metrics['psnr']/10]
plt.bar(metrics_names, test_vals, color=['coral', 'mediumseagreen', 'mediumpurple'], alpha=0.8)
plt.title('Combined Test Set Key Metrics', fontweight='bold')
plt.ylabel('Value')
plt.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('baseline_lstm_no_hilbert_results.png', dpi=300, bbox_inches='tight')

# ============================================================================
# SAVE MODEL & SUMMARY
# ============================================================================

model.save('baseline_lstm_no_hilbert_final.keras')

print(f"\n{'='*80}")
print(f"BASELINE LSTM (NO HILBERT) - FINAL SUMMARY")
print(f"{'='*80}")
print(f"\n✅ Training Complete! ({total_train_time:.2f} sec total train time)")
print(f"\nKey Results (Combined Test Set: Files 11-21, excl 14):")
print(f"  • R² Score:         {test_metrics['r2']:.6f}")
print(f"  • MAE:              {test_metrics['mae']:.6f} µV")
print(f"  • MSE:              {test_metrics['mse']:.6f}")
print(f"  • RMSE:             {test_metrics['rmse']:.6f} µV")
print(f"  • PSNR:             {test_metrics['psnr']:.4f} dB")
print(f"  • Phase Loss:       {test_metrics['phase_loss']:.4f}°")
print(f"  • Inference Time:   {inference_time_test:.4f} seconds")
print(f"  • Trainable Params: {trainable_params:,}")

print(f"\n📁 Output Files Generated:")
print(f"  1. best_baseline_lstm_no_hilbert.keras     - Best model checkpoint")
print(f"  2. baseline_lstm_no_hilbert_final.keras    - Final trained model")
print(f"  3. baseline_lstm_no_hilbert_metrics.txt    - Detailed metrics log")
print(f"  4. baseline_lstm_no_hilbert_results.png    - Plot including the 500-sample MAE graph")


# import numpy as np
# import mne
# import matplotlib.pyplot as plt
# from scipy.signal import iirnotch, filtfilt
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.metrics import mean_absolute_error
# from tensorflow.keras.models import load_model
# import tensorflow as tf
# import warnings

# warnings.filterwarnings('ignore')

# # ============================================================
# # PARAMETERS
# # ============================================================

# SAMPLING_RATE = 256.0
# SEQ_LEN = 256

# NS = 100000

# L_FREQ = 8
# H_FREQ = 13
# NOTCH_FREQ = 60.0
# MAD_THRESHOLD = 11

# # ============================================================
# # LOAD SAVED MODEL
# # ============================================================

# model = load_model('best_baseline_lstm_no_hilbert.keras')

# print("✓ Model loaded successfully")

# # ============================================================
# # PREPROCESSING FUNCTIONS
# # ============================================================

# def notch_filter(data, sfreq, freq=60.0, Q=30):
#     b, a = iirnotch(w0=freq, Q=Q, fs=sfreq)
#     return filtfilt(b, a, data)

# def MAD(data, mad_threshold):
#     median = np.median(data)
#     mad = np.median(np.abs(data - median))
#     mad = mad if mad != 0 else 1e-6

#     threshold = mad_threshold * mad

#     lower = median - threshold
#     upper = median + threshold

#     return np.clip(data, lower, upper)

# def preprocess_channel(channel_data):

#     channel_data = channel_data * 1e6

#     channel_data = notch_filter(
#         channel_data,
#         SAMPLING_RATE,
#         freq=NOTCH_FREQ
#     )

#     channel_data = mne.filter.filter_data(
#         channel_data,
#         sfreq=SAMPLING_RATE,
#         l_freq=L_FREQ,
#         h_freq=H_FREQ,
#         verbose=False
#     )

#     channel_data = MAD(channel_data, MAD_THRESHOLD)

#     return channel_data

# # ============================================================
# # LOAD TEST FILE
# # ============================================================

# test_file = "/home/miglab/Desktop/edt/Test/SN011.edf"

# print("Loading EDF file...")

# raw = mne.io.read_raw_edf(
#     test_file,
#     preload=True,
#     verbose=False
# )

# # Input channels
# F4_M1 = raw.get_data(picks=['EEG F4-M1']).squeeze()
# O2_M1 = raw.get_data(picks=['EEG O2-M1']).squeeze()
# C3_M2 = raw.get_data(picks=['EEG C3-M2']).squeeze()

# # Target channel
# C4_M1 = raw.get_data(picks=['EEG C4-M1']).squeeze()

# # Preprocess
# F4_M1 = preprocess_channel(F4_M1)
# O2_M1 = preprocess_channel(O2_M1)
# C3_M2 = preprocess_channel(C3_M2)
# C4_M1 = preprocess_channel(C4_M1)

# # Limit samples
# F4_M1 = F4_M1[:NS]
# O2_M1 = O2_M1[:NS]
# C3_M2 = C3_M2[:NS]
# C4_M1 = C4_M1[:NS]

# # ============================================================
# # CREATE INPUTS
# # ============================================================

# X = np.column_stack((F4_M1, O2_M1, C3_M2))
# y = C4_M1

# # Normalize
# scaler_X = MinMaxScaler()
# scaler_y = MinMaxScaler()

# X_norm = scaler_X.fit_transform(X)

# y_norm = scaler_y.fit_transform(
#     y.reshape(-1,1)
# ).flatten()

# # ============================================================
# # CREATE SEQUENCES
# # ============================================================

# X_seq = []
# y_seq = []

# for i in range(len(X_norm) - SEQ_LEN):

#     X_seq.append(
#         X_norm[i:i+SEQ_LEN]
#     )

#     y_seq.append(
#         y_norm[i+SEQ_LEN]
#     )

# X_seq = np.array(X_seq)
# y_seq = np.array(y_seq)

# print(f"✓ Sequences created: {X_seq.shape}")

# # ============================================================
# # PREDICTION
# # ============================================================

# print("Generating predictions...")

# y_pred = model.predict(
#     X_seq,
#     batch_size=256,
#     verbose=1
# ).flatten()

# # Inverse transform
# y_true_orig = scaler_y.inverse_transform(
#     y_seq.reshape(-1,1)
# ).flatten()

# y_pred_orig = scaler_y.inverse_transform(
#     y_pred.reshape(-1,1)
# ).flatten()

# print("✓ Prediction complete")

# # ============================================================
# # SELECT FIRST 500 SAMPLES
# # ============================================================

# n_samples_plot = 500

# y_true_500 = y_true_orig[:n_samples_plot]
# y_pred_500 = y_pred_orig[:n_samples_plot]

# time_axis = np.arange(n_samples_plot) / SAMPLING_RATE

# # ============================================================
# # CALCULATE MAE
# # ============================================================

# mae_value = mean_absolute_error(
#     y_true_500,
#     y_pred_500
# )

# print(f"MAE = {mae_value:.4f} µV")

# # ============================================================
# # ============================================================
# # TRUE VS PREDICTED PLOT (FAN STYLE)
# # ============================================================

# plt.figure(figsize=(12,6))

# plt.plot(
#     y_true_500,
#     color='black',
#     linewidth=1.5,
#     alpha=0.7,
#     label='Actual Signal'
# )

# plt.plot(
#     y_pred_500,
#     linestyle='--',
#     color='#9467bd',
#     linewidth=1.6,
#     alpha=0.9,
#     label='LSTM Prediction'
# )

# plt.title(
#     f'Baseline LSTM: Actual vs Predicted (First 500 Samples) | MAE: {mae_value:.4f}',
#     fontsize=18
# )

# plt.xlabel(
#     'Time Samples',
#     fontsize=15
# )

# plt.ylabel(
#     'Amplitude (µV)',
#     fontsize=15
# )

# plt.xticks(fontsize=12)
# plt.yticks(fontsize=12)

# plt.legend(
#     fontsize=13,
#     loc='upper right'
# )

# plt.grid(True, alpha=0.3)

# plt.tight_layout()

# plt.savefig(
#     'lstm_true_vs_pred_fan_style.png',
#     dpi=300,
#     bbox_inches='tight'
# )

# print("✓ Saved: lstm_true_vs_pred_fan_style.png")

# plt.show()

# # ============================================================
# # ============================================================
# # MAE ERROR PLOT (MATCHING STYLE)
# # ============================================================

# absolute_error = np.abs(y_true_500 - y_pred_500)

# plt.figure(figsize=(12,5))

# plt.plot(
#     absolute_error,
#     color='crimson',
#     linewidth=1.5
# )

# plt.title(
#     f'Baseline LSTM: Absolute Error Plot | Mean Error: {mae_value:.4f}',
#     fontsize=18
# )

# plt.xlabel(
#     'Time Samples',
#     fontsize=15
# )

# plt.ylabel(
#     'Absolute Error (µV)',
#     fontsize=15
# )

# plt.xticks(fontsize=12)
# plt.yticks(fontsize=12)

# plt.grid(True, alpha=0.3)

# plt.tight_layout()

# plt.savefig(
#     'lstm_mae_plot_fan_style.png',
#     dpi=300,
#     bbox_inches='tight'
# )

# print("✓ Saved: lstm_mae_plot_fan_style.png")

# plt.show()