# Datasets Used

This project uses two publicly available EEG datasets from PhysioNet.

---

# 1. HMC Sleep Staging Dataset

Source: PhysioNet

Official Link:
https://physionet.org/content/hmc-sleep-staging/

Description:
- 151 whole-night polysomnography (PSG) recordings
- Sampling frequency: 256 Hz
- EEG derivations:
  - F4/M1
  - C4/M1
  - O2/M1
  - C3/M2
- Used for multi-band EEG channel prediction experiments

Reference:
Alvarez-Estevez D, et al.
"HMC Sleep Staging Database"

---

# 2. EEG During Mental Arithmetic Tasks (EEGMAT)

Source: PhysioNet

Official Link:
https://physionet.org/content/eegmat/

Description:
- 36 subjects
- 23-channel EEG recordings
- Sampling frequency: 500 Hz
- Recorded during mental arithmetic tasks
- Target channel: EEG Cz

Reference:
Zyma I, et al.
"EEG During Mental Arithmetic Tasks Dataset"

---

# Dataset Access Notes

The datasets are not uploaded directly to this repository due to size limitations and PhysioNet distribution policies.

Please download the datasets from the official PhysioNet links above and place them in:

datasets/HMC/
datasets/EEGMAT/
