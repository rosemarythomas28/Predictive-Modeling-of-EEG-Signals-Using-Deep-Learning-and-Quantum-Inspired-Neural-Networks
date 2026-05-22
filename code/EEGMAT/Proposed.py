""" Quantum Inspired Neural Network (QNN) for EEG Signal Reconstruction
====================================================================
Purpose: Quantum-inspired model using rotation-based transformations
Task: Predict target EEG channel (Cz) from multiple input channels
Architecture: QNN_Basic 6->256->1  (HMC-style: no BatchNorm, HuberLoss,
              Adam + ReduceLROnPlateau)
Features: Hilbert real features from 6 channels = 6 features
Dataset: EEGMAT (pre-split Train / Val / Test folders)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mne
from scipy.signal import iirnotch, filtfilt, hilbert
from scipy import stats
import matplotlib.pyplot as plt
import os
import time
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# ============================================================================
# DEVICE
# ============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("="*80)
print("QUANTUM INSPIRED NEURAL NETWORK (QNN) - HMC ARCH ON EEGMAT [6->256->1]")
print("="*80)
print(f"\n Using device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print("="*80)

# ============================================================================
# PARAMETERS  (EEGMAT dataset settings)
# ============================================================================
SAMPLING_RATE    = 500.0
NS               = 100000

L_FREQ           = 30
H_FREQ           = 45


# HMC-style training hyper-parameters
EPOCHS           = 100
BATCH_SIZE       = 2048
LEARNING_RATE    = 0.001
PATIENCE         = 10

# 6 input channels
INPUT_CHANNELS   = ['EEG C3', 'EEG C4', 'EEG Fz', 'EEG Pz', 'EEG F3', 'EEG F4']
TARGET_CHANNEL   = 'EEG Cz'
INPUT_DIM        = len(INPUT_CHANNELS)   # 6

print(f"\nConfiguration:")
print(f"  - Sampling Rate  : {SAMPLING_RATE} Hz")
print(f"  - Frequency Band : {L_FREQ}-{H_FREQ} Hz (Alpha)")
print(f"  - Input channels : {INPUT_CHANNELS}")
print(f"  - Input features : {INPUT_DIM} (Hilbert real only from {len(INPUT_CHANNELS)} channels)")
print(f"  - Target channel : {TARGET_CHANNEL}")
print(f"  - Architecture   : {INPUT_DIM}->256->1  [HMC-style QNN_Basic]")
print(f"  - Batch Size     : {BATCH_SIZE}")
print(f"  - Learning Rate  : {LEARNING_RATE}")
print(f"  - Max Epochs     : {EPOCHS}")
print(f"  - Patience       : {PATIENCE}")
print(f"  - Optimizer      : Adam")
print(f"  - Scheduler      : ReduceLROnPlateau (factor=0.5, patience=5)")
print(f"  - Loss           : HuberLoss")

# ============================================================================
# PREPROCESSING
# ============================================================================


def bandpass_filter(data, sfreq, l_freq, h_freq):
    return mne.filter.filter_data(
        data.astype(np.float64), sfreq=sfreq, l_freq=l_freq, h_freq=h_freq,
        method="fir", phase="minimum", fir_window="hamming",
        fir_design="firwin", verbose=False
    )



def preprocess_channel(channel_data):
    channel_data = channel_data * 1e6
   
    channel_data = bandpass_filter(channel_data, SAMPLING_RATE, L_FREQ, H_FREQ)
   
    return channel_data

# ============================================================================
# DATA LOADING  — real Hilbert only (6 features)
# ============================================================================
def load_eeg_folder(folder_path, label=""):
    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.edf')])
    print(f"\n  Loading {len(files)} files from {label or folder_path}")

    X_all, y_all = [], []
    for i, fname in enumerate(files):
        fpath = os.path.join(folder_path, fname)
        print(f"    [{i+1}/{len(files)}] {fname}")
        raw = mne.io.read_raw_edf(fpath, preload=True, verbose=False)

        # Real Hilbert only → 6 features
        features = []
        for ch in INPUT_CHANNELS:
            ch_data  = preprocess_channel(raw.get_data(picks=[ch]).squeeze())[:NS]
            analytic = hilbert(ch_data)
            features.append(np.real(analytic))   # real part only

        X = np.column_stack(features)            # shape: (NS, 6)

        target = preprocess_channel(
            raw.get_data(picks=[TARGET_CHANNEL]).squeeze()
        )[:NS]
        X_all.append(X)
        y_all.append(target)

    return np.vstack(X_all), np.hstack(y_all)


TRAIN_PATH = "/home/miglab/Desktop/eegmat/Train/"
VAL_PATH   = "/home/miglab/Desktop/eegmat/val/"
TEST_PATH  = "/home/miglab/Desktop/eegmat/test/"

print(f"\n{'='*80}")
print(f"LOADING DATA")
print(f"{'='*80}")

X_train_raw, y_train_raw = load_eeg_folder(TRAIN_PATH, "Train")
X_val_raw,   y_val_raw   = load_eeg_folder(VAL_PATH,   "Val")
X_test_raw,  y_test_raw  = load_eeg_folder(TEST_PATH,  "Test")

print(f"\n Data loaded successfully")
print(f"   - Training samples   : {X_train_raw.shape[0]:,}")
print(f"   - Validation samples : {X_val_raw.shape[0]:,}")
print(f"   - Test samples       : {X_test_raw.shape[0]:,}")
print(f"   - Features           : {X_train_raw.shape[1]}")

# ============================================================================
# NORMALIZATION
# ============================================================================
print(f"\n{'='*80}")
print(f"DATA NORMALIZATION")
print(f"{'='*80}")

scaler_X = MinMaxScaler(feature_range=(-1, 1))
scaler_y = MinMaxScaler(feature_range=(-1, 1))

X_train = scaler_X.fit_transform(X_train_raw)
y_train = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).flatten()

X_val  = scaler_X.transform(X_val_raw)
y_val  = scaler_y.transform(y_val_raw.reshape(-1, 1)).flatten()

X_test = scaler_X.transform(X_test_raw)
y_test = scaler_y.transform(y_test_raw.reshape(-1, 1)).flatten()

print(f" MinMaxScaler applied (range: -1 to 1)")
print(f"   - X range: [{X_train.min():.4f}, {X_train.max():.4f}]")
print(f"   - y range: [{y_train.min():.4f}, {y_train.max():.4f}]")
print(f"   - Train: {X_train.shape[0]:,} | Val: {X_val.shape[0]:,} | Test: {X_test.shape[0]:,}")

# ============================================================================
# PYTORCH DATASET
# ============================================================================
class EEGDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, device):
        self.X = torch.tensor(X, dtype=torch.float32, device=device)
        self.y = torch.tensor(y, dtype=torch.float32, device=device).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ============================================================================
# QUANTUM LINEAR LAYER  (same as HMC)
# ============================================================================
class QuantumLinear(nn.Module):
    """
    Quantum-inspired linear layer using rotation gates.
        output = (cos(θ) + sin(θ)) @ x + bias   where θ = weights * π/2
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias    = nn.Parameter(torch.zeros(out_features))
        self.pi_half = torch.tensor(np.pi / 2, dtype=torch.float32)

    def forward(self, x):
        theta    = self.weights * self.pi_half
        rotation = torch.cos(theta) + torch.sin(theta)
        return torch.matmul(x, rotation.T) + self.bias

# ============================================================================
# QNN_BASIC MODEL  — HMC architecture: 6->256->1, no BatchNorm
# ============================================================================
class QNN_Basic(nn.Module):
    """
    Basic QNN Model (HMC-style).
    Two QuantumLinear layers with Tanh activations, no BatchNorm.
    """
    def __init__(self, input_dim=INPUT_DIM):
        super().__init__()
        self.q1  = QuantumLinear(input_dim, 256)
        self.q2  = QuantumLinear(256, 1)
        self.act = nn.Tanh()

    def forward(self, x):
        x = self.act(self.q1(x))
        return self.act(self.q2(x))

# ============================================================================
# TRAINING  — HMC-style (HuberLoss, Adam, ReduceLROnPlateau)
# ============================================================================
def train_qnn_model(model, train_dataset, val_dataset, epochs=EPOCHS, patience=PATIENCE):
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=False
    )

    criterion = nn.HuberLoss()                                  # HMC: HuberLoss
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)  # HMC: Adam
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(           # HMC: ReduceLROnPlateau
        optimizer, mode='min', factor=0.5, patience=5
    )

    best_val_loss = float('inf')
    best_state    = None
    no_improve    = 0
    history       = {'train_loss': [], 'val_loss': [], 'lr': []}

    print(f"\n{'='*80}")
    print(f"TRAINING QNN_BASIC MODEL [HMC ARCH]  (6->256->1 on EEGMAT)")
    print(f"{'='*80}\n")

    start_time = time.time()

    for epoch in range(epochs):
        # ── Train ──
        model.train()
        train_loss = 0.0
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(Xb)
            loss  = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * Xb.size(0)
        train_loss /= len(train_dataset)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xb, yb in val_loader:
                val_loss += criterion(model(Xb), yb).item() * Xb.size(0)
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

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\n  Early stopping triggered at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    model.to(device)
    training_time = time.time() - start_time

    print(f"\n Training completed!")
    print(f"   - Best val loss : {best_val_loss:.6f}")
    print(f"   - Total epochs  : {len(history['train_loss'])}")
    print(f"   - Training time : {training_time:.2f} seconds")

    return model, history, training_time

# ============================================================================
# EVALUATION METRICS
# ============================================================================
def calculate_snr(y_true, y_pred):
    signal_power = np.mean(y_true ** 2)
    noise_power  = np.mean((y_true - y_pred) ** 2)
    return 10 * np.log10(signal_power / (noise_power + 1e-10))

def calculate_psnr(y_true, y_pred):
    mse     = np.mean((y_true - y_pred) ** 2)
    max_val = np.max(np.abs(y_true))
    return 20 * np.log10(max_val / (np.sqrt(mse) + 1e-10))

def calculate_phase_loss(y_true, y_pred):
    phase_true = np.angle(hilbert(y_true))
    phase_pred = np.angle(hilbert(y_pred))
    diff_rad   = np.angle(np.exp(1j * (phase_true - phase_pred)))
    return np.mean(np.abs(np.degrees(diff_rad)))

def cohens_d(y_true, y_pred):
    diff        = y_true - y_pred
    pooled_std  = np.sqrt((np.std(y_true, ddof=1)**2 + np.std(y_pred, ddof=1)**2) / 2)
    return 0.0 if pooled_std == 0 else np.mean(diff) / pooled_std

def expected_calibration_error(y_true, y_pred, n_bins=10):
    residuals  = np.abs(y_true - y_pred)
    bin_edges  = np.percentile(y_pred, np.linspace(0, 100, n_bins + 1))
    ece        = 0.0
    total      = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask   = (y_pred >= lo) & (y_pred <= hi) if i == n_bins - 1 else (y_pred >= lo) & (y_pred < hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / total) * np.mean(residuals[mask])
    overall_mae = np.mean(residuals)
    return ece / overall_mae if overall_mae != 0 else ece

def evaluate_model(model, X, y, scaler_y, dataset_name):
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)

    # Warm-up pass
    with torch.no_grad():
        _ = model(X_tensor[:min(256, len(X_tensor))])
    if device.type == 'cuda':
        torch.cuda.synchronize()

    infer_start = time.time()
    with torch.no_grad():
        preds = model(X_tensor)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    inference_time_ms = (time.time() - infer_start) * 1000

    preds  = scaler_y.inverse_transform(preds.cpu().numpy()).flatten()
    y_orig = scaler_y.inverse_transform(y.reshape(-1, 1)).flatten()

    mse          = mean_squared_error(y_orig, preds)
    mae          = mean_absolute_error(y_orig, preds)
    rmse         = np.sqrt(mse)
    r2           = r2_score(y_orig, preds)
    snr_val      = calculate_snr(y_orig, preds)
    psnr_val     = calculate_psnr(y_orig, preds)
    phase_loss   = calculate_phase_loss(y_orig, preds)
    _, p_value   = stats.ttest_rel(y_orig, preds)
    cohens_d_val = cohens_d(y_orig, preds)
    ece_val      = expected_calibration_error(y_orig, preds, n_bins=10)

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
# BUILD & TRAIN
# ============================================================================
print(f"\n{'='*80}")
print(f"BUILDING QNN_BASIC ARCHITECTURE [HMC-STYLE]  (6->256->1)")
print(f"{'='*80}")

train_dataset = EEGDataset(X_train, y_train, device)
val_dataset   = EEGDataset(X_val,   y_val,   device)

model      = QNN_Basic(input_dim=INPUT_DIM).to(device)
num_params = sum(p.numel() for p in model.parameters())
print(f"\nModel Parameters: {num_params:,}")
print(f"Architecture    : {INPUT_DIM} -> 256 -> 1  (no BatchNorm, Tanh activations)")
print(f"Loss            : HuberLoss")
print(f"Optimizer       : Adam (lr={LEARNING_RATE})")
print(f"Scheduler       : ReduceLROnPlateau (factor=0.5, patience=5)")

model, history, train_time = train_qnn_model(model, train_dataset, val_dataset)

# ============================================================================
# EVALUATION
# ============================================================================
print(f"\n{'='*80}")
print(f"MODEL EVALUATION")
print(f"{'='*80}")

val_metrics  = evaluate_model(model, X_val,  y_val,  scaler_y, 'Validation')
test_metrics = evaluate_model(model, X_test, y_test, scaler_y, 'Test')

for label, m in [("Validation", val_metrics), ("Test", test_metrics)]:
    print(f"\n{label} Metrics:")
    print(f"  MSE:              {m['mse']:.6f}")
    print(f"  MAE:              {m['mae']:.6f}")
    print(f"  RMSE:             {m['rmse']:.6f}")
    print(f"  R2:               {m['r2']:.6f}")
    print(f"  SNR:              {m['snr']:.4f} dB")
    print(f"  PSNR:             {m['psnr']:.4f} dB")
    print(f"  Phase Loss:       {m['phase_loss_deg']:.4f} deg")
    print(f"  Inference Time:   {m['inference_ms']:.4f} ms")
    print(f"  P-Value:          {m['p_value']:.6e}")
    print(f"  Cohens d:         {m['cohens_d']:.5f}")
    print(f"  ECE (Normalized): {m['ece']:.5f}")

# ============================================================================
# VISUALIZATION
# ============================================================================
print(f"\n{'='*80}")
print(f"GENERATING VISUALIZATIONS")
print(f"{'='*80}")

fig   = plt.figure(figsize=(22, 12))
width = 0.35

# 1. Training curves
ax1 = plt.subplot(3, 4, 1)
plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
plt.plot(history['val_loss'],   label='Val Loss',   linewidth=2)
plt.title('QNN_Basic [HMC Arch] - Training Curves', fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend(); plt.grid(True, alpha=0.3)

# 2. Learning rate
ax2 = plt.subplot(3, 4, 2)
plt.plot(history['lr'], linewidth=2, color='green')
plt.title('QNN_Basic - Learning Rate (ReduceLROnPlateau)', fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('Learning Rate')
plt.yscale('log'); plt.grid(True, alpha=0.3)

# 3. Predictions vs True (first 1000 test samples)
ax3 = plt.subplot(3, 4, 3)
n_plot = 1000
plt.plot(test_metrics['true'][:n_plot],        label='True',      alpha=0.7, linewidth=1.5)
plt.plot(test_metrics['predictions'][:n_plot], label='Predicted', alpha=0.7, linewidth=1.5)
plt.title('QNN_Basic [HMC Arch] - Test Predictions', fontweight='bold')
plt.xlabel('Sample'); plt.ylabel('Amplitude (uV)')
plt.legend(); plt.grid(True, alpha=0.3)

# 4. Scatter plot
ax4 = plt.subplot(3, 4, 4)
downsample = 10
plt.scatter(test_metrics['true'][::downsample], test_metrics['predictions'][::downsample],
            alpha=0.3, s=2, c='blue')
min_val, max_val = test_metrics['true'].min(), test_metrics['true'].max()
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
plt.xlabel('True Values (uV)', fontweight='bold')
plt.ylabel('Predicted Values (uV)', fontweight='bold')
plt.title(f'Scatter Plot (R2={test_metrics["r2"]:.4f})', fontweight='bold')
plt.grid(True, alpha=0.3)

# 5. Error distribution
ax5 = plt.subplot(3, 4, 5)
errors = test_metrics['true'] - test_metrics['predictions']
plt.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
plt.axvline(x=0,               color='red',   linestyle='--', linewidth=2, label='Zero')
plt.axvline(x=np.mean(errors), color='green', linestyle='--', linewidth=2, label='Mean')
plt.xlabel('Prediction Error (uV)', fontweight='bold')
plt.ylabel('Frequency', fontweight='bold')
plt.title('Error Distribution', fontweight='bold')
plt.legend(); plt.grid(True, axis='y', alpha=0.3)

# 6. Test metrics bar chart
ax6 = plt.subplot(3, 4, 6)
metric_names  = ['MSE', 'MAE', 'RMSE', 'R2', 'SNR (dB)', 'PSNR (dB)']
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
compare_metrics = ['MSE', 'MAE', 'RMSE', 'R2']
val_vals  = [val_metrics['mse'],  val_metrics['mae'],  val_metrics['rmse'],  val_metrics['r2']]
test_vals = [test_metrics['mse'], test_metrics['mae'], test_metrics['rmse'], test_metrics['r2']]
x = np.arange(len(compare_metrics))
plt.bar(x - width/2, val_vals,  width, label='Validation', color='steelblue', edgecolor='black')
plt.bar(x + width/2, test_vals, width, label='Test',       color='coral',     edgecolor='black')
plt.xticks(x, compare_metrics)
plt.title('Validation vs Test Metrics', fontweight='bold')
plt.ylabel('Value'); plt.legend(); plt.grid(True, axis='y', alpha=0.3)

# 8. Phase Loss comparison
ax8 = plt.subplot(3, 4, 8)
phase_vals = [val_metrics['phase_loss_deg'], test_metrics['phase_loss_deg']]
phase_bars = plt.bar(['Validation', 'Test'], phase_vals,
                     color=['steelblue', 'coral'], edgecolor='black', width=0.4)
plt.title('Phase Loss (degrees)', fontweight='bold')
plt.ylabel('Mean Abs. Phase Error (deg)'); plt.grid(True, axis='y', alpha=0.3)
for bar, val in zip(phase_bars, phase_vals):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             f'{val:.4f}deg', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 9. Inference Time comparison
ax9 = plt.subplot(3, 4, 9)
infer_vals = [val_metrics['inference_ms'], test_metrics['inference_ms']]
infer_bars = plt.bar(['Validation', 'Test'], infer_vals,
                     color=['mediumseagreen', 'tomato'], edgecolor='black', width=0.4)
plt.title('Inference Time (ms)', fontweight='bold')
plt.ylabel('Time (milliseconds)'); plt.grid(True, axis='y', alpha=0.3)
for bar, val in zip(infer_bars, infer_vals):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             f'{val:.2f} ms', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 10. Phase error over time
ax10 = plt.subplot(3, 4, 10)
phase_true_plot = np.angle(hilbert(test_metrics['true'][:1000]))
phase_pred_plot = np.angle(hilbert(test_metrics['predictions'][:1000]))
phase_diff_plot = np.degrees(np.angle(np.exp(1j * (phase_true_plot - phase_pred_plot))))
ax10.plot(phase_diff_plot, color='darkorange', linewidth=1, alpha=0.8)
ax10.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax10.set_title('Phase Error Over Time (first 1000 samples)', fontweight='bold')
ax10.set_xlabel('Sample'); ax10.set_ylabel('Phase Error (deg)')
ax10.grid(True, alpha=0.3)

# 11. Summary text box
ax11 = plt.subplot(3, 4, 11)
ax11.axis('off')
summary_text = (
    f" +=====================================+\n"
    f" |  QNN_BASIC [HMC ARCH] ON EEGMAT    |\n"
    f" +=====================================+\n"
    f" | Architecture: {INPUT_DIM}->256->1             |\n"
    f" | No BatchNorm | HuberLoss | Adam     |\n"
    f" | Params:       {num_params:>18,}  |\n"
    f" | Train Time:   {train_time:>16.2f} sec  |\n"
    f" +=====================================+\n"
    f" |           TEST RESULTS              |\n"
    f" | MSE:         {test_metrics['mse']:>22.6f} |\n"
    f" | MAE:         {test_metrics['mae']:>22.6f} |\n"
    f" | RMSE:        {test_metrics['rmse']:>22.6f} |\n"
    f" | R2:          {test_metrics['r2']:>22.6f} |\n"
    f" | SNR:         {test_metrics['snr']:>19.4f} dB |\n"
    f" | PSNR:        {test_metrics['psnr']:>19.4f} dB |\n"
    f" | Phase Loss:  {test_metrics['phase_loss_deg']:>19.4f} deg |\n"
    f" | Infer Time:  {test_metrics['inference_ms']:>17.4f} ms  |\n"
    f" | P-Value:     {test_metrics['p_value']:>19.6e} |\n"
    f" | Cohens d:    {test_metrics['cohens_d']:>22.5f} |\n"
    f" | ECE:         {test_metrics['ece']:>22.5f} |\n"
    f" +=====================================+"
)
ax11.text(0.01, 0.5, summary_text, transform=ax11.transAxes, fontsize=8.0,
          verticalalignment='center', fontfamily='monospace',
          bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# 12. SNR & PSNR comparison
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
    'Quantum Inspired Neural Network (QNN_Basic) - HMC Architecture on EEGMAT\n'
    f'(Adam | ReduceLROnPlateau | HuberLoss | No BatchNorm | No GradClip)',
    fontsize=13, fontweight='bold', y=1.01
)
plt.tight_layout()
out_dir = "/home/miglab/Desktop/eegmat"
plt.savefig(os.path.join(out_dir, 'qnn_basic_hmcarch_eegmat_results.png'),
            dpi=300, bbox_inches='tight')
print(f" Visualization saved to 'qnn_basic_hmcarch_eegmat_results.png'")

# ============================================================================
# SAVE MODEL
# ============================================================================
print(f"\n{'='*80}")
print(f"SAVING MODEL")
print(f"{'='*80}")

torch.save(model.state_dict(),
           os.path.join(out_dir, 'qnn_basic_hmcarch_eegmat_best.pth'))
torch.save(scaler_X, os.path.join(out_dir, 'scaler_X_basic_hmcarch_eegmat.pth'))
torch.save(scaler_y, os.path.join(out_dir, 'scaler_y_basic_hmcarch_eegmat.pth'))

print(f"\n Model saved: qnn_basic_hmcarch_eegmat_best.pth")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print(f"\n{'='*80}")
print(f"QNN_BASIC [HMC ARCH] TRAINING SUMMARY [EEGMAT]")
print(f"{'='*80}")
print(f"\n Model: QNN_Basic ({INPUT_DIM}->256->1) — HMC architecture on EEGMAT")
print(f"\n Model Info:")
print(f"   Trainable Parameters  : {num_params:,}")
print(f"   Training Time         : {train_time:.2f} seconds")
print(f"\n Validation Performance:")
print(f"   R2 Score              : {val_metrics['r2']:.6f}")
print(f"   MAE                   : {val_metrics['mae']:.6f} uV")
print(f"   RMSE                  : {val_metrics['rmse']:.6f} uV")
print(f"   SNR                   : {val_metrics['snr']:.4f} dB")
print(f"   PSNR                  : {val_metrics['psnr']:.4f} dB")
print(f"   Phase Loss            : {val_metrics['phase_loss_deg']:.4f} deg")
print(f"   Inference Time        : {val_metrics['inference_ms']:.4f} ms")
print(f"   P-Value               : {val_metrics['p_value']:.6e}")
print(f"   Cohens d              : {val_metrics['cohens_d']:.5f}")
print(f"   ECE (Normalized)      : {val_metrics['ece']:.5f}")
print(f"\n Test Performance:")
print(f"   R2 Score              : {test_metrics['r2']:.6f}")
print(f"   MAE                   : {test_metrics['mae']:.6f} uV")
print(f"   RMSE                  : {test_metrics['rmse']:.6f} uV")
print(f"   SNR                   : {test_metrics['snr']:.4f} dB")
print(f"   PSNR                  : {test_metrics['psnr']:.4f} dB")
print(f"   Phase Loss            : {test_metrics['phase_loss_deg']:.4f} deg")
print(f"   Inference Time        : {test_metrics['inference_ms']:.4f} ms")
print(f"   P-Value               : {test_metrics['p_value']:.6e}")
print(f"   Cohens d              : {test_metrics['cohens_d']:.5f}")
print(f"   ECE (Normalized)      : {test_metrics['ece']:.5f}")
print(f"\n Key Architecture Differences vs EEGMAT v3:")
print(f"   1. QNN_Basic (no BatchNorm) instead of QNN_Simple (with BatchNorm)")
print(f"   2. HuberLoss instead of combined 0.7*MSE + 0.3*MAE")
print(f"   3. Adam optimizer instead of AdamW")
print(f"   4. ReduceLROnPlateau instead of CosineAnnealingWarmRestarts")
print(f"   5. No gradient clipping")
print(f"   6. 100 epochs / patience=10 instead of 200 / patience=30")
print(f"\n{'='*80}")
print(f"QNN_BASIC [HMC ARCH] TRAINING COMPLETE! [EEGMAT]")
print(f"{'='*80}\n")

# ============================================================================
# FINAL SIGNAL PLOT
# ============================================================================
n_plot    = 500
true_plot = test_metrics['true'][:n_plot]
pred_plot = test_metrics['predictions'][:n_plot]

fig, ax = plt.subplots(figsize=(14, 5))
fig.patch.set_facecolor('#f5f5f5')
ax.set_facecolor('#f5f5f5')
ax.plot(true_plot, label='Actual Signal',          color='black',  linewidth=1.5, linestyle='-')
ax.plot(pred_plot, label='QNN_Basic [HMC] Prediction', color='orange', linewidth=1.5, linestyle='--')
ax.set_title(
    f'QNN_Basic [HMC Arch] on EEGMAT: Actual vs Predicted (First 500 Samples) | '
    f'MAE: {test_metrics["mae"]:.4f} uV | '
    f'Phase Loss: {test_metrics["phase_loss_deg"]:.4f} deg | '
    f'Infer: {test_metrics["inference_ms"]:.2f} ms',
    fontsize=11
)
ax.set_xlabel('Time Samples')
ax.set_ylabel('Amplitude (uV)')
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True, color='white', linewidth=1.0)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'qnn_basic_hmcarch_eegmat_true_vs_pred_500.png'),
            dpi=300, bbox_inches='tight')
plt.show()

print(f"MAE (full test set):        {test_metrics['mae']:.4f} uV")
print(f"Phase Loss (full test set): {test_metrics['phase_loss_deg']:.4f} deg")
print(f"Inference Time (test set):  {test_metrics['inference_ms']:.4f} ms")
print(f"P-Value (full test set):    {test_metrics['p_value']:.6e}")
print(f"Cohens d (full test set):   {test_metrics['cohens_d']:.5f}")
print(f"ECE (full test set):        {test_metrics['ece']:.5f}")