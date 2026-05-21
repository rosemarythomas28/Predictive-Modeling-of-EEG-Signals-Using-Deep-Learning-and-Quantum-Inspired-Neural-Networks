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
code/
    HMC/
    EEGMAT/
    common/

datasets/
figures/
results/
report/
```

---

# Results

PHIN-Net demonstrates improved performance across multiple EEG frequency bands compared to existing baseline models.

Key improvements include:
- Improved R² score
- Reduced MAE and RMSE
- Lower phase loss
- Better cross-subject generalization

---

# Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

# Run

Example:

```bash
python code/HMC/phinnet_hmc.py
```

---

# Author

Rose Mary Thomas

M.Tech Signal Processing and Embedded Systems
