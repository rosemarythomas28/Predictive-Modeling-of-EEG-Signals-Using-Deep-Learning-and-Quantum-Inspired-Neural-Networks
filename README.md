# Predictive Modeling of EEG Signals Using Deep Learning and Quantum-Inspired Neural Networks

## Overview

This repository contains the implementation of PHIN-Net (Phase-Aware Hilbert-Informed Quantum-Inspired Neural Network) for multi-band EEG signal prediction across two publicly available EEG datasets:
- HMC Sleep Staging Dataset
- EEG During Mental Arithmetic Tasks (EEGMAT)

The proposed framework integrates:
- PLV-based channel selection
- Hilbert transform feature encoding
- Quantum-inspired rotation-gate neural layers
- Huber loss based robust training

and compares PHIN-Net against multiple baseline machine learning and deep learning models.

---

# Baseline Models

The following baseline models are evaluated:

- Support Vector Regression (SVR)
- Random Forest (RF)
- LightGBM (LGBM)
- 1D Convolutional Neural Network (CNN)
- Long Short-Term Memory (LSTM)
- Feedforward Attention Network (FAN)

---

# Proposed Model

PHIN-Net introduces:
- Phase-aware Hilbert-space EEG representation
- Quantum-inspired bounded weight parameterization
- PLV-driven channel selection
- Robust EEG prediction under sparse electrode configurations

---

# Datasets

## 1. HMC Sleep Staging Dataset
Source:
https://physionet.org/content/hmc-sleep-staging/

## 2. EEG During Mental Arithmetic Tasks (EEGMAT)
Source:
https://physionet.org/content/eegmat/

Dataset download instructions are provided in:
datasets/README.md

---

# Repository Structure

```text
Predictive-Modeling-of-EEG-Signals-Using-Deep-Learning-and-Quantum-Inspired-Neural-Networks
│
├── code/
│   ├── HMC/
│   │   ├── cnn_1d.py
│   │   ├── fan.py
│   │   ├── lgbm.py
│   │   ├── lstm.py
│   │   ├── phinnet.py
│   │   ├── rf.py
│   │   ├── svr.py
│   │   └── analyze_results.py
│   │
│   └── EEGMAT/
│       ├── Cnn.py
│       ├── fan.py
│       ├── lgbm.py
│       ├── lstm.py
│       ├── phinnet.py
│       ├── rf.py
│       └── svr.py
│
├── results/
│   ├── HMC/
│   │   ├── CNN/
│   │   ├── FAN/
│   │   ├── LSTM/
│   │   ├── LightGBM/
│   │   ├── PHINNET/
│   │   ├── RF/
│   │   └── SVR/
│   │
│   └── EEGMAT/
│       ├── CNN/
│       ├── FAN/
│       ├── LSTM/
│       ├── LightGBM/
│       ├── PHINNET/
│       ├── RF/
│       └── SVR/
│
├── models/
│   ├── HMC/
│   │   ├── CNN models and scalers
│   │   ├── FAN models and scalers
│   │   ├── LSTM models and scalers
│   │   ├── LightGBM models and scalers
│   │   ├── SVR models and scalers
│   │   └── RF scalers
│   │
│   └── EEGMAT/
│       ├── CNN models and scalers
│       ├── FAN models and scalers
│       ├── LSTM models and scalers
│       ├── LightGBM models and scalers
│       ├── PHINNET models and scalers
│       ├── RF models and scalers
│       └── SVR models and scalers
│
├── manuscript/
│   ├── README.md
│   └── overleaf_source/
│       ├── main.tex
│       ├── reference.bib
│       └── figures
│
├── figures/
│   └── Architecture and result figures
│
└── README.md
```

# Results

PHIN-Net demonstrates improved performance across multiple EEG frequency bands compared to existing baseline models.

Key improvements include:
- Improved R² score
- Reduced MAE and RMSE
- Lower phase loss
- Better cross-subject generalization

---

## Requirements

- Python 3.10+
- NumPy
- SciPy
- Scikit-learn
- PyTorch
- TensorFlow/Keras
- MNE
- Matplotlib
- Pandas
- Joblib

# Run

Example:

```bash
python code/HMC/phinnet_hmc.py
```

---

# Author

Rose Mary Thomas

M.Tech Signal Processing and Embedded Systems
