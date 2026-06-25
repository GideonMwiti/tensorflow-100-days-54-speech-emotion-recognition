# Project 54: Speech Emotion Recognition (MFCC + DNN)

This project classifies **6 speech emotions** (Neutral, Happy, Sad, Angry, Fearful, Disgusted) by extracting **Mel-Frequency Cepstral Coefficients (MFCCs)** from synthetic audio waveforms and training a **Deep Neural Network (DNN)** with Batch Normalisation and Dropout in TensorFlow 2.

---

## Conceptual Overview

### 1. Mel-Frequency Cepstral Coefficients (MFCCs)
MFCCs are the dominant feature representation in speech and audio processing. They model the **short-term power spectrum of sound** on the Mel scale, which approximates the human auditory system's non-linear frequency sensitivity.

**MFCC Extraction Pipeline:**

```
Raw Audio → Pre-emphasis → Framing (25ms/10ms) → Hamming Window
         → FFT → Power Spectrum → Mel Filterbank (40 filters)
         → Log Compression → DCT → 40 MFCC Coefficients / frame
         → Mean + Std across frames → 80-dim feature vector
```

The **Mel scale** maps linear frequency $f$ (Hz) to perceptual scale:
$$m = 2595 \cdot \log_{10}\left(1 + \frac{f}{700}\right)$$

### 2. Synthetic Emotion Audio Profiles
Each emotion class has distinct acoustic fingerprints (900 samples total, 150 per class):

| Emotion | Fund. Freq | Amplitude | Modulation | Acoustic Character |
|---------|-----------|-----------|------------|--------------------|
| Neutral | 200 Hz | 0.30 | None | Flat, stable energy |
| Happy | 260 Hz | 0.60 | Upward pitch glide | Bright, energetic |
| Sad | 140 Hz | 0.20 | Slow downward drift | Quiet, drawn out |
| Angry | 220 Hz | 0.80 | 8 Hz amplitude mod | Loud, harsh harmonics |
| Fearful | 230 Hz | 0.25 | 6 Hz tremolo | Shaky, breathy |
| Disgusted | 160 Hz | 0.35 | Irregular energy drops | Irregular, low energy |

### 3. DNN Architecture

| Layer | Details |
|-------|---------|
| `Input` | Shape `(80,)` — 40 MFCC means + 40 MFCC standard deviations |
| `Dense(256, relu)` | First hidden layer |
| `BatchNormalization` | Stabilize feature scales between layers |
| `Dropout(0.35)` | Regularization |
| `Dense(128, relu)` | Second hidden layer |
| `BatchNormalization` | |
| `Dropout(0.30)` | |
| `Dense(64, relu)` | Third hidden layer |
| `Dropout(0.20)` | |
| `Dense(6, softmax)` | 6-class emotion output |

### 4. Evaluation
- **Accuracy** — overall and per-class
- **Confusion Matrix** — reveals which emotion pairs are most confused
- **Per-class F1 Score** — harmonic mean of precision and recall per emotion

---

## File Structure

- **[main.py](main.py)**: Full pipeline — audio synthesis, MFCC extraction, DNN training, evaluation, and 4-panel dashboard.
- **[README.md](README.md)**: This conceptual guide.
- **[.gitignore](.gitignore)**: Excludes Python cache and IDE files.

---

## How to Run

```powershell
pip install tensorflow matplotlib numpy scipy
python main.py
```

---

## Results

Upon execution, the script trains the DNN and outputs the following 4-panel dashboard:

![Speech Emotion Recognition Results](emotion_recognition_results.png)
