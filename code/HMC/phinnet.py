""" Quantum Inspired Neural Network (QNN) for EEG Signal Reconstruction
====================================================================
Purpose: Quantum-inspired model using rotation-based transformations
Task: Predict target EEG channel (C4-M1) from multiple input channels
Architecture: Quantum Linear layers with rotation gates
Features: Hilbert transform features (real + imaginary components)

IMPROVEMENTS:
1. Correct data split: Train (SN001-SN010), Test (SN011-SN021, excluding SN014)
2. Basic QNN architecture only
3. Better regularization
4. Comprehensive metrics and visualization (including Params, Train Time, PSNR)
5. NEW: Phase Loss (degrees) and Inference Time added
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import mne
from scipy.signal import iirnotch, filtfilt, hilbert
from scipy import stats
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# ============================================================================
# DEVICE CONFIGURATION
# ============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("="*80)
print("QUANTUM INSPIRED NEURAL NETWORK (QNN) - EEG RECONSTRUCTION")
print("="*80)
print(f"\n🔥 Using device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print("="*80)

# ============================================================================
# PARAMETERS
# ============================================================================
# Signal processing parameters
SAMPLING_RATE = 256.0
NS = 100000
MAD_THRESHOLD = 11
L_FREQ = 8
H_FREQ = 13
NOTCH_FREQ = 60.0

# Model parameters
EPOCHS = 100
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
PATIENCE = 10
VALIDATION_SPLIT = 0.15

print(f"\nConfiguration:")
print(f"  - Sampling Rate: {SAMPLING_RATE} Hz")
print(f"  - Frequency Band: {L_FREQ}-{H_FREQ} Hz (Alpha)")
print(f"  - Features: Hilbert transform (6 features)")
print(f"  - Batch Size: {BATCH_SIZE}")
print(f"  - Learning Rate: {LEARNING_RATE}")
print(f"  - Max Epochs: {EPOCHS}")
print(f"  - Early Stopping Patience: {PATIENCE}")

# ============================================================================
# PREPROCESSING FUNCTIONS
# ============================================================================
def notch_filter(data, sfreq, freq=60.0, Q=30):
    """Apply notch filter to remove powerline interference."""
    b, a = iirnotch(w0=freq, Q=Q, fs=sfreq)
    return filtfilt(b, a, data)

def bandpass_filter(data, sfreq, l_freq, h_freq):
    """Apply bandpass filter to isolate frequency band."""
    return mne.filter.filter_data(
        data, sfreq=sfreq, l_freq=l_freq, h_freq=h_freq,
        method="fir", phase="minimum", fir_window="hamming",
        fir_design="firwin", verbose=False
    )

def MAD(data, mad_threshold):
    """Apply Median Absolute Deviation for artifact removal."""
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    mad = mad if mad != 0 else 1e-6
    threshold = mad_threshold * mad
    lower, upper = median - threshold, median + threshold
    return np.clip(data, lower, upper)

def hilbert_features(sig):
    """Extract Hilbert transform features."""
    analytic = hilbert(sig)
    real = np.real(analytic)
    imag = np.imag(analytic)
    return real, imag

def preprocess_channel(channel_data):
    """Complete preprocessing pipeline."""
    channel_data = channel_data * 1e6  # Convert to µV
    channel_data = notch_filter(channel_data, SAMPLING_RATE, freq=NOTCH_FREQ)
    channel_data = bandpass_filter(channel_data, SAMPLING_RATE, L_FREQ, H_FREQ)
    channel_data = MAD(channel_data, MAD_THRESHOLD)
    return channel_data

# ============================================================================
# DATA LOADING
# ============================================================================
def load_eeg_data(file_path):
    """Load and preprocess EEG data with Hilbert features."""
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)

    # Extract and preprocess channels
    F4_M1 = raw.get_data(picks=['EEG F4-M1']).squeeze()
    F4_M1 = preprocess_channel(F4_M1)

    O2_M1 = raw.get_data(picks=['EEG O2-M1']).squeeze()
    O2_M1 = preprocess_channel(O2_M1)

    C3_M2 = raw.get_data(picks=['EEG C3-M2']).squeeze()
    C3_M2 = preprocess_channel(C3_M2)

    C4_M1 = raw.get_data(picks=['EEG C4-M1']).squeeze()
    C4_M1 = preprocess_channel(C4_M1)

    # Extract Hilbert features
    F4_r, F4_i = hilbert_features(F4_M1[:NS])
    O2_r, O2_i = hilbert_features(O2_M1[:NS])
    C3_r, C3_i = hilbert_features(C3_M2[:NS])

    # Combine features: [F4_real, F4_imag, O2_real, O2_imag, C3_real, C3_imag]
    X = np.column_stack((F4_r, F4_i, O2_r, O2_i, C3_r, C3_i))
    y = C4_M1[:NS]
    return X, y


# Data paths
train_path = "/home/miglab/Desktop/edt/Train/"
test_path  = "/home/miglab/Desktop/edt/Test/"

import os
train_files = [os.path.join(train_path, f"SN0{i:02d}.edf") for i in range(1, 11)]
test_files  = [os.path.join(test_path,  f"SN0{i:02d}.edf") for i in range(11, 22) if i != 14]

print(f"\n{'='*80}")
print(f"LOADING DATA")
print(f"{'='*80}")

print(f"\nLoading {len(train_files)} training files (SN001-SN010)...")
X_train_list, y_train_list = [], []
for i, file in enumerate(train_files):
    print(f"  [{i+1}/{len(train_files)}] Processing: {os.path.basename(file)}")
    X, y = load_eeg_data(file)
    X_train_list.append(X)
    y_train_list.append(y)

X_all = np.vstack(X_train_list)
y_all = np.hstack(y_train_list)

print(f"\nLoading {len(test_files)} test files (SN011-SN021, excluding SN014)...")
X_test_list, y_test_list = [], []
for i, file in enumerate(test_files):
    print(f"  [{i+1}/{len(test_files)}] Processing: {os.path.basename(file)}")
    X, y = load_eeg_data(file)
    X_test_list.append(X)
    y_test_list.append(y)

X_test = np.vstack(X_test_list)
y_test = np.hstack(y_test_list)

print(f"\n✓ Data loaded successfully")
print(f"   - Training samples: {X_all.shape[0]:,}")
print(f"   - Test samples:     {X_test.shape[0]:,}")
print(f"   - Features:         {X_all.shape[1]} (Hilbert features)")

# ============================================================================
# DATA NORMALIZATION
# ============================================================================
print(f"\n{'='*80}")
print(f"DATA NORMALIZATION")
print(f"{'='*80}")

scaler_X = MinMaxScaler(feature_range=(-1, 1))
scaler_y = MinMaxScaler(feature_range=(-1, 1))

X_all_scaled  = scaler_X.fit_transform(X_all)
y_all_scaled  = scaler_y.fit_transform(y_all.reshape(-1, 1)).flatten()
X_test_scaled = scaler_X.transform(X_test)
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

print(f"✓ MinMaxScaler applied (range: -1 to 1)")
print(f"   - X range: [{X_all_scaled.min():.4f}, {X_all_scaled.max():.4f}]")
print(f"   - y range: [{y_all_scaled.min():.4f}, {y_all_scaled.max():.4f}]")

# ============================================================================
# TRAIN-VALIDATION SPLIT
# ============================================================================
print(f"\n{'='*80}")
print(f"TRAIN-VALIDATION SPLIT")
print(f"{'='*80}")

X_train, X_val, y_train, y_val = train_test_split(
    X_all_scaled, y_all_scaled,
    test_size=VALIDATION_SPLIT, random_state=42, shuffle=True
)

print(f"✓ Data split completed")
print(f"   - Training:   {X_train.shape[0]:,} samples ({(1-VALIDATION_SPLIT)*100:.0f}%)")
print(f"   - Validation: {X_val.shape[0]:,} samples ({VALIDATION_SPLIT*100:.0f}%)")
print(f"   - Test:       {X_test.shape[0]:,} samples (separate held-out data)")

# ============================================================================
# PYTORCH DATASET
# ============================================================================
class EEGDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for EEG data (pre-loaded to GPU)."""
    def __init__(self, X, y, device):
        self.X = torch.tensor(X, dtype=torch.float32, device=device)
        self.y = torch.tensor(y, dtype=torch.float32, device=device).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ============================================================================
# QUANTUM INSPIRED LAYER
# ============================================================================
class QuantumLinear(nn.Module):
    """
    Quantum-inspired linear layer using rotation gates.
    Applies quantum rotation transformations:
        output = cos(θ) * x + sin(θ) * x + bias
    where θ = weights * π/2
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weights  = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias     = nn.Parameter(torch.zeros(out_features))
        self.pi_half  = torch.tensor(np.pi / 2, dtype=torch.float32)

    def forward(self, x):
        theta    = self.weights * self.pi_half
        rotation = torch.cos(theta) + torch.sin(theta)
        return torch.matmul(x, rotation.T) + self.bias

# ============================================================================
# QNN MODEL (BASIC ONLY)
# ============================================================================
class QNN_Basic(nn.Module):
    """Basic QNN Model."""
    def __init__(self, input_dim=6):
        super().__init__()
        self.q1  = QuantumLinear(input_dim, 256)
        self.q2  = QuantumLinear(256, 1)
        self.act = nn.Tanh()

    def forward(self, x):
        x = self.act(self.q1(x))
        return self.act(self.q2(x))

# ============================================================================
# TRAINING FUNCTION
# ============================================================================
def train_qnn_model(model, train_dataset, val_dataset, epochs=EPOCHS, patience=PATIENCE):
    """Train QNN model with early stopping and learning rate scheduling."""
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    criterion = nn.HuberLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    best_val_loss = float('inf')
    best_state    = None
    no_improve    = 0
    history       = {'train_loss': [], 'val_loss': [], 'lr': []}

    print(f"\n{'='*80}")
    print(f"TRAINING QNN MODEL")
    print(f"{'='*80}\n")

    start_time = time.time()

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(Xb)
            loss  = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * Xb.size(0)
        train_loss /= len(train_dataset)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                preds     = model(Xb)
                val_loss += criterion(preds, yb).item() * Xb.size(0)
        val_loss /= len(val_dataset)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['lr'].append(current_lr)

        print(f"Epoch {epoch+1:3d}/{epochs} | "
              f"Train Loss: {train_loss:.6f} | "
              f"Val Loss: {val_loss:.6f} | "
              f"LR: {current_lr:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\n⚠️  Early stopping triggered at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    model.to(device)
    training_time = time.time() - start_time

    print(f"\n✅ Training completed!")
    print(f"   - Best validation loss: {best_val_loss:.6f}")
    print(f"   - Total epochs:         {len(history['train_loss'])}")
    print(f"   - Training time:        {training_time:.2f} seconds")

    return model, history, training_time

# ============================================================================
# EVALUATION METRICS
# ============================================================================
def calculate_snr(y_true, y_pred):
    """Calculate Signal-to-Noise Ratio (SNR) in dB."""
    signal_power = np.mean(y_true ** 2)
    noise_power  = np.mean((y_true - y_pred) ** 2)
    return 10 * np.log10(signal_power / (noise_power + 1e-10))

def calculate_psnr(y_true, y_pred):
    """Calculate Peak Signal-to-Noise Ratio (PSNR) in dB."""
    mse     = np.mean((y_true - y_pred) ** 2)
    max_val = np.max(np.abs(y_true))
    return 20 * np.log10(max_val / (np.sqrt(mse) + 1e-10))

def calculate_phase_loss(y_true, y_pred):
    """
    Calculate Mean Absolute Phase Error (MAPE) in degrees.
    Uses the Hilbert transform to extract instantaneous phase from both
    the true and predicted signals, then computes the mean absolute
    circular difference (wrapped to [-180°, 180°]).
    """
    phase_true = np.angle(hilbert(y_true))
    phase_pred = np.angle(hilbert(y_pred))
    diff_rad = np.angle(np.exp(1j * (phase_true - phase_pred)))
    return np.mean(np.abs(np.degrees(diff_rad)))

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

def evaluate_model(model, X, y, scaler_y, dataset_name):
    """Comprehensive model evaluation including Phase Loss and Inference Time."""
    model.eval()

    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)

    # ── Inference Time ──────────────────────────────────────────────────────
    with torch.no_grad():
        _ = model(X_tensor[:min(256, len(X_tensor))])

    if device.type == 'cuda':
        torch.cuda.synchronize()

    infer_start = time.time()
    with torch.no_grad():
        preds = model(X_tensor)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    inference_time_ms = (time.time() - infer_start) * 1000  # ms
    # ────────────────────────────────────────────────────────────────────────

    preds  = preds.cpu().numpy()

    # Inverse transform
    preds  = scaler_y.inverse_transform(preds).flatten()
    y_orig = scaler_y.inverse_transform(y.reshape(-1, 1)).flatten()

    # Calculate metrics
    mse        = mean_squared_error(y_orig, preds)
    mae        = mean_absolute_error(y_orig, preds)
    rmse       = np.sqrt(mse)
    r2         = r2_score(y_orig, preds)
    snr_val    = calculate_snr(y_orig, preds)
    psnr_val   = calculate_psnr(y_orig, preds)
    phase_loss = calculate_phase_loss(y_orig, preds)

    # P-value: paired t-test between actual and predicted signals
    _, p_value = stats.ttest_rel(y_orig, preds)

    # Cohen's d: effect size between actual and predicted
    cohens_d_val = cohens_d(y_orig, preds)

    # ECE: Expected Calibration Error (normalized, regression-adapted)
    ece_val = expected_calibration_error(y_orig, preds, n_bins=10)

    return {
        'dataset':        dataset_name,
        'mse':            mse,
        'mae':            mae,
        'rmse':           rmse,
        'r2':             r2,
        'snr':            snr_val,
        'psnr':           psnr_val,
        'phase_loss_deg': phase_loss,
        'inference_ms':   inference_time_ms,
        'p_value':        p_value,
        'cohens_d':       cohens_d_val,
        'ece':            ece_val,
        'predictions':    preds,
        'true':           y_orig,
    }

# ============================================================================
# TRAIN BASIC QNN MODEL
# ============================================================================
print(f"\n{'='*80}")
print(f"TRAINING BASIC QNN ARCHITECTURE")
print(f"{'='*80}")

train_dataset = EEGDataset(X_train, y_train, device)
val_dataset   = EEGDataset(X_val,   y_val,   device)

model_basic = QNN_Basic(input_dim=6).to(device)
num_params  = sum(p.numel() for p in model_basic.parameters())
print(f"\nModel Parameters: {num_params:,}")

model_basic, history_basic, train_time = train_qnn_model(
    model_basic, train_dataset, val_dataset
)

# ============================================================================
# EVALUATION
# ============================================================================
print(f"\n{'='*80}")
print(f"MODEL EVALUATION")
print(f"{'='*80}")

val_metrics  = evaluate_model(model_basic, X_val,        y_val,        scaler_y, 'Validation')
test_metrics = evaluate_model(model_basic, X_test_scaled, y_test_scaled, scaler_y, 'Test')

for label, m in [("Validation", val_metrics), ("Test", test_metrics)]:
    print(f"\n{label} Metrics:")
    print(f"  MSE:             {m['mse']:.6f}")
    print(f"  MAE:             {m['mae']:.6f}")
    print(f"  RMSE:            {m['rmse']:.6f}")
    print(f"  R²:              {m['r2']:.6f}")
    print(f"  SNR:             {m['snr']:.4f} dB")
    print(f"  PSNR:            {m['psnr']:.4f} dB")
    print(f"  Phase Loss:      {m['phase_loss_deg']:.4f} °")
    print(f"  Inference Time:  {m['inference_ms']:.4f} ms")
    print(f"  P-Value:         {m['p_value']:.6e}")
    print(f"  Cohens d:        {m['cohens_d']:.5f}")
    print(f"  ECE (Normalized):{m['ece']:.5f}")

# ============================================================================
# VISUALIZATION
# ============================================================================
print(f"\n{'='*80}")
print(f"GENERATING VISUALIZATIONS")
print(f"{'='*80}")

fig = plt.figure(figsize=(22, 12))

# 1. Training curves
ax1 = plt.subplot(3, 4, 1)
plt.plot(history_basic['train_loss'], label='Train Loss', linewidth=2)
plt.plot(history_basic['val_loss'],   label='Val Loss',   linewidth=2)
plt.title('Basic QNN - Training Curves', fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend(); plt.grid(True, alpha=0.3)

# 2. Learning rate curve
ax2 = plt.subplot(3, 4, 2)
plt.plot(history_basic['lr'], linewidth=2, color='green')
plt.title('Basic QNN - Learning Rate', fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('Learning Rate')
plt.yscale('log'); plt.grid(True, alpha=0.3)

# 3. Predictions vs True (first 1000 samples)
ax3 = plt.subplot(3, 4, 3)
n_plot = 1000
plt.plot(test_metrics['true'][:n_plot],        label='True',      alpha=0.7, linewidth=1.5)
plt.plot(test_metrics['predictions'][:n_plot], label='Predicted', alpha=0.7, linewidth=1.5)
plt.title('Basic QNN - Test Predictions', fontweight='bold')
plt.xlabel('Sample'); plt.ylabel('Amplitude (µV)')
plt.legend(); plt.grid(True, alpha=0.3)

# 4. Scatter plot
ax4 = plt.subplot(3, 4, 4)
downsample = 10
plt.scatter(test_metrics['true'][::downsample], test_metrics['predictions'][::downsample],
            alpha=0.3, s=2, c='blue')
min_val, max_val = test_metrics['true'].min(), test_metrics['true'].max()
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
plt.xlabel('True Values (µV)', fontweight='bold')
plt.ylabel('Predicted Values (µV)', fontweight='bold')
plt.title(f'Scatter Plot (R²={test_metrics["r2"]:.4f})', fontweight='bold')
plt.grid(True, alpha=0.3)

# 5. Error distribution
ax5 = plt.subplot(3, 4, 5)
errors = test_metrics['true'] - test_metrics['predictions']
plt.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
plt.axvline(x=0,              color='red',   linestyle='--', linewidth=2, label='Zero')
plt.axvline(x=np.mean(errors), color='green', linestyle='--', linewidth=2, label='Mean')
plt.xlabel('Prediction Error (µV)', fontweight='bold')
plt.ylabel('Frequency', fontweight='bold')
plt.title('Error Distribution', fontweight='bold')
plt.legend(); plt.grid(True, axis='y', alpha=0.3)

# 6. Metrics bar chart (Test) — standard metrics
ax6 = plt.subplot(3, 4, 6)
metric_names  = ['MSE', 'MAE', 'RMSE', 'R²', 'SNR (dB)', 'PSNR (dB)']
metric_values = [test_metrics['mse'], test_metrics['mae'], test_metrics['rmse'],
                 test_metrics['r2'],  test_metrics['snr'], test_metrics['psnr']]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
bars = plt.bar(metric_names, metric_values, color=colors, edgecolor='black')
plt.title('Test Metrics Overview', fontweight='bold')
plt.ylabel('Value'); plt.xticks(rotation=15); plt.grid(True, axis='y', alpha=0.3)
for bar, val in zip(bars, metric_values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

# 7. Val vs Test metric comparison
ax7 = plt.subplot(3, 4, 7)
compare_metrics = ['MSE', 'MAE', 'RMSE', 'R²']
val_vals  = [val_metrics['mse'],  val_metrics['mae'],  val_metrics['rmse'],  val_metrics['r2']]
test_vals = [test_metrics['mse'], test_metrics['mae'], test_metrics['rmse'], test_metrics['r2']]
x = np.arange(len(compare_metrics)); width = 0.35
plt.bar(x - width/2, val_vals,  width, label='Validation', color='steelblue', edgecolor='black')
plt.bar(x + width/2, test_vals, width, label='Test',       color='coral',     edgecolor='black')
plt.xticks(x, compare_metrics)
plt.title('Validation vs Test Metrics', fontweight='bold')
plt.ylabel('Value'); plt.legend(); plt.grid(True, axis='y', alpha=0.3)

# 8. Phase Loss comparison (Val vs Test)
ax8 = plt.subplot(3, 4, 8)
phase_vals  = [val_metrics['phase_loss_deg'], test_metrics['phase_loss_deg']]
phase_bars  = plt.bar(['Validation', 'Test'], phase_vals,
                      color=['steelblue', 'coral'], edgecolor='black', width=0.4)
plt.title('Phase Loss (degrees)', fontweight='bold')
plt.ylabel('Mean Abs. Phase Error (°)'); plt.grid(True, axis='y', alpha=0.3)
for bar, val in zip(phase_bars, phase_vals):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             f'{val:.4f}°', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 9. Inference Time comparison (Val vs Test)
ax9 = plt.subplot(3, 4, 9)
infer_vals = [val_metrics['inference_ms'], test_metrics['inference_ms']]
infer_bars = plt.bar(['Validation', 'Test'], infer_vals,
                     color=['mediumseagreen', 'tomato'], edgecolor='black', width=0.4)
plt.title('Inference Time (ms)', fontweight='bold')
plt.ylabel('Time (milliseconds)'); plt.grid(True, axis='y', alpha=0.3)
for bar, val in zip(infer_bars, infer_vals):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             f'{val:.2f} ms', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 10. Phase error over time (first 1000 test samples)
ax10 = plt.subplot(3, 4, 10)
phase_true_plot = np.angle(hilbert(test_metrics['true'][:1000]))
phase_pred_plot = np.angle(hilbert(test_metrics['predictions'][:1000]))
phase_diff_plot = np.degrees(np.angle(np.exp(1j * (phase_true_plot - phase_pred_plot))))
ax10.plot(phase_diff_plot, color='darkorange', linewidth=1, alpha=0.8)
ax10.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax10.set_title('Phase Error Over Time (first 1000 samples)', fontweight='bold')
ax10.set_xlabel('Sample'); ax10.set_ylabel('Phase Error (°)')
ax10.grid(True, alpha=0.3)

# 11. Summary text box (updated with P-Value, Cohen's d, ECE)
ax11 = plt.subplot(3, 4, 11)
ax11.axis('off')
summary_text = (
    f" ╔═══════════════════════════════════╗\n"
    f" ║      BASIC QNN SUMMARY           ║\n"
    f" ╠═══════════════════════════════════╣\n"
    f" ║ Trainable Params: {num_params:>12,}  ║\n"
    f" ║ Train Time:       {train_time:>10.2f} sec  ║\n"
    f" ╠═══════════════════════════════════╣\n"
    f" ║           TEST RESULTS           ║\n"
    f" ║ MSE:         {test_metrics['mse']:>20.6f} ║\n"
    f" ║ MAE:         {test_metrics['mae']:>20.6f} ║\n"
    f" ║ RMSE:        {test_metrics['rmse']:>20.6f} ║\n"
    f" ║ R²:          {test_metrics['r2']:>20.6f} ║\n"
    f" ║ SNR:         {test_metrics['snr']:>17.4f} dB ║\n"
    f" ║ PSNR:        {test_metrics['psnr']:>17.4f} dB ║\n"
    f" ║ Phase Loss:  {test_metrics['phase_loss_deg']:>17.4f} °  ║\n"
    f" ║ Infer Time:  {test_metrics['inference_ms']:>15.4f} ms  ║\n"
    f" ║ P-Value:     {test_metrics['p_value']:>17.6e} ║\n"
    f" ║ Cohens d:    {test_metrics['cohens_d']:>20.5f} ║\n"
    f" ║ ECE:         {test_metrics['ece']:>20.5f} ║\n"
    f" ╚═══════════════════════════════════╝"
)
ax11.text(0.01, 0.5, summary_text, transform=ax11.transAxes, fontsize=8.5,
          verticalalignment='center', fontfamily='monospace',
          bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# 12. SNR & PSNR comparison (Val vs Test)
ax12 = plt.subplot(3, 4, 12)
snr_psnr_metrics = ['SNR (dB)', 'PSNR (dB)']
val_snr_psnr  = [val_metrics['snr'],  val_metrics['psnr']]
test_snr_psnr = [test_metrics['snr'], test_metrics['psnr']]
x2 = np.arange(len(snr_psnr_metrics))
plt.bar(x2 - width/2, val_snr_psnr,  width, label='Validation', color='steelblue', edgecolor='black')
plt.bar(x2 + width/2, test_snr_psnr, width, label='Test',       color='coral',     edgecolor='black')
plt.xticks(x2, snr_psnr_metrics)
plt.title('SNR & PSNR Comparison', fontweight='bold')
plt.ylabel('dB'); plt.legend(); plt.grid(True, axis='y', alpha=0.3)

plt.suptitle(
    'Quantum Inspired Neural Network (QNN) - Basic Architecture Results\n'
    '(with Phase Loss in Degrees and Inference Time)',
    fontsize=14, fontweight='bold', y=1.01
)
plt.tight_layout()
plt.savefig('qnn_basic_results.png', dpi=300, bbox_inches='tight')
print(f"✓ Visualization saved to 'qnn_basic_results.png'")

# ============================================================================
# SAVE MODEL
# ============================================================================
print(f"\n{'='*80}")
print(f"SAVING MODEL")
print(f"{'='*80}")

torch.save(model_basic.state_dict(), 'qnn_basic_best.pth')
torch.save(scaler_X, 'scaler_X_qnn.pth')
torch.save(scaler_y, 'scaler_y_qnn.pth')

print(f"\n✅ Model saved!")
print(f"   - Model:   qnn_basic_best.pth")
print(f"   - Scalers: scaler_X_qnn.pth, scaler_y_qnn.pth")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print(f"\n{'='*80}")
print(f"QNN TRAINING SUMMARY")
print(f"{'='*80}")
print(f"\n🏆 Model: Basic QNN")
print(f"\n📋 Model Info:")
print(f"   • Trainable Parameters  : {num_params:,}")
print(f"   • Training Time         : {train_time:.2f} seconds")
print(f"\n📊 Validation Performance:")
print(f"   • R² Score              : {val_metrics['r2']:.6f}")
print(f"   • MAE                   : {val_metrics['mae']:.6f} µV")
print(f"   • RMSE                  : {val_metrics['rmse']:.6f} µV")
print(f"   • SNR                   : {val_metrics['snr']:.4f} dB")
print(f"   • PSNR                  : {val_metrics['psnr']:.4f} dB")
print(f"   • Phase Loss            : {val_metrics['phase_loss_deg']:.4f} °")
print(f"   • Inference Time        : {val_metrics['inference_ms']:.4f} ms")
print(f"   • P-Value               : {val_metrics['p_value']:.6e}")
print(f"   • Cohens d              : {val_metrics['cohens_d']:.5f}")
print(f"   • ECE (Normalized)      : {val_metrics['ece']:.5f}")
print(f"\n📊 Test Performance:")
print(f"   • R² Score              : {test_metrics['r2']:.6f}")
print(f"   • MAE                   : {test_metrics['mae']:.6f} µV")
print(f"   • RMSE                  : {test_metrics['rmse']:.6f} µV")
print(f"   • SNR                   : {test_metrics['snr']:.4f} dB")
print(f"   • PSNR                  : {test_metrics['psnr']:.4f} dB")
print(f"   • Phase Loss            : {test_metrics['phase_loss_deg']:.4f} °")
print(f"   • Inference Time        : {test_metrics['inference_ms']:.4f} ms")
print(f"   • P-Value               : {test_metrics['p_value']:.6e}")
print(f"   • Cohens d              : {test_metrics['cohens_d']:.5f}")
print(f"   • ECE (Normalized)      : {test_metrics['ece']:.5f}")
print(f"\n💡 Key Features:")
print(f"   1. Correct data split (Train: SN001-010, Test: SN011-021, excl. SN014)")
print(f"   2. Basic QNN with QuantumLinear rotation gates")
print(f"   3. Hilbert transform features (6 features)")
print(f"   4. Early stopping and learning rate scheduling")
print(f"   5. HuberLoss for robustness to outliers")
print(f"   6. Phase Loss (degrees) via Hilbert instantaneous phase")
print(f"   7. Inference Time measured with CUDA sync guard")
print(f"   8. P-Value (paired t-test), Cohens d, ECE added")
print(f"\n{'='*80}")
print(f"QNN TRAINING COMPLETE!")
print(f"{'='*80}\n")

# ============================================================================
# FINAL SIGNAL PLOT (True vs Predicted, 500 samples)
# ============================================================================
n_plot     = 500
true_plot  = test_metrics['true'][:n_plot]
pred_plot  = test_metrics['predictions'][:n_plot]

fig, ax = plt.subplots(figsize=(14, 5))
fig.patch.set_facecolor('#f5f5f5')
ax.set_facecolor('#f5f5f5')

ax.plot(true_plot, label='Actual Signal',  color='black',  linewidth=1.5, linestyle='-')
ax.plot(pred_plot, label='QNN Prediction', color='orange', linewidth=1.5, linestyle='--')

ax.set_title(
    f'QNN: Actual vs Predicted (First 500 Samples) | '
    f'MAE: {test_metrics["mae"]:.4f} µV | '
    f'Phase Loss: {test_metrics["phase_loss_deg"]:.4f}° | '
    f'Infer: {test_metrics["inference_ms"]:.2f} ms',
    fontsize=11, fontweight='normal'
)
ax.set_xlabel('Time Samples')
ax.set_ylabel('Amplitude (µV)')
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True, color='white', linewidth=1.0)
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('qnn_true_vs_pred_500.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"MAE (full test set):        {test_metrics['mae']:.4f} µV")
print(f"Phase Loss (full test set): {test_metrics['phase_loss_deg']:.4f} °")
print(f"Inference Time (test set):  {test_metrics['inference_ms']:.4f} ms")
print(f"P-Value (full test set):    {test_metrics['p_value']:.6e}")
print(f"Cohens d (full test set):   {test_metrics['cohens_d']:.5f}")
print(f"ECE (full test set):        {test_metrics['ece']:.5f}")