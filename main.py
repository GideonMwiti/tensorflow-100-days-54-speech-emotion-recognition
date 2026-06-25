import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Input, Model
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

def main():
    print("====================================================")
    print("Project 54: Speech Emotion Recognition (MFCC + DNN)")
    print("Goal: Classify 6 emotions from synthetic speech MFCCs")
    print("====================================================\n")

    np.random.seed(42)
    tf.random.set_seed(42)

    # ------------------------------------------------------------------ #
    # 1. Synthetic Audio Generation
    # ------------------------------------------------------------------ #
    SR          = 22050   # sample rate (Hz)
    DURATION    = 1.5     # seconds per sample
    N_SAMPLES_PER_CLASS = 150
    N_SAMPLES   = int(SR * DURATION)

    EMOTIONS = ['Neutral', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgusted']

    # Emotion acoustic profiles: (fund_freq, amplitude, modulation_type, noise_level)
    profiles = {
        'Neutral':   dict(freq=200, amp=0.30, mod='none',     noise=0.02),
        'Happy':     dict(freq=260, amp=0.60, mod='glide_up', noise=0.02),
        'Sad':       dict(freq=140, amp=0.20, mod='glide_dn', noise=0.02),
        'Angry':     dict(freq=220, amp=0.80, mod='am_8hz',   noise=0.06),
        'Fearful':   dict(freq=230, amp=0.25, mod='tremolo',  noise=0.05),
        'Disgusted': dict(freq=160, amp=0.35, mod='irregular',noise=0.03),
    }

    def synthesise_sample(emotion, sr=SR, n=N_SAMPLES):
        p = profiles[emotion]
        t = np.linspace(0, DURATION, n, endpoint=False)

        # Fundamental frequency (possibly time-varying)
        freq = p['freq']
        if p['mod'] == 'glide_up':
            freq_t = np.linspace(freq, freq * 1.20, n)
        elif p['mod'] == 'glide_dn':
            freq_t = np.linspace(freq, freq * 0.85, n)
        else:
            freq_t = np.full(n, freq, dtype=np.float64)

        phase = np.cumsum(2 * np.pi * freq_t / sr)
        signal = p['amp'] * np.sin(phase)

        # Add harmonics for richness
        signal += (p['amp'] * 0.5) * np.sin(2 * phase)
        signal += (p['amp'] * 0.25) * np.sin(3 * phase)

        # Apply modulation
        if p['mod'] == 'am_8hz':
            am = 0.5 * (1 + np.sin(2 * np.pi * 8 * t))
            signal *= am
        elif p['mod'] == 'tremolo':
            tremolo = 0.5 * (1 + np.sin(2 * np.pi * 6 * t))
            signal *= tremolo
        elif p['mod'] == 'irregular':
            # Random energy drops mimicking disgust
            drops = np.random.choice([0.0, 1.0], size=n, p=[0.15, 0.85])
            signal *= drops

        # Add noise and normalise
        signal += np.random.normal(0, p['noise'], n)
        peak = np.max(np.abs(signal))
        if peak > 0:
            signal /= peak
        return signal.astype(np.float32)

    print("Generating synthetic audio samples...")
    audio_signals = []
    labels        = []
    for emotion in EMOTIONS:
        for _ in range(N_SAMPLES_PER_CLASS):
            sig = synthesise_sample(emotion)
            # Add per-sample variation in amplitude
            sig *= np.random.uniform(0.7, 1.0)
            audio_signals.append(sig)
            labels.append(emotion)

    audio_signals = np.array(audio_signals, dtype=np.float32)
    print(f"  Generated {len(audio_signals)} samples, shape: {audio_signals.shape}")
    print(f"  Classes: {EMOTIONS}\n")

    # ------------------------------------------------------------------ #
    # 2. From-Scratch MFCC Extraction (scipy only)
    # ------------------------------------------------------------------ #
    N_MFCC    = 40
    N_FILTERS = 40
    FRAME_LEN = int(0.025 * SR)   # 25 ms
    HOP_LEN   = int(0.010 * SR)   # 10 ms
    N_FFT     = 512
    PRE_EMPH  = 0.97

    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def mel_filterbank(n_filters, n_fft, sr):
        low_mel  = hz_to_mel(0)
        high_mel = hz_to_mel(sr / 2)
        mel_pts  = np.linspace(low_mel, high_mel, n_filters + 2)
        hz_pts   = mel_to_hz(mel_pts)
        bin_pts  = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

        fbank = np.zeros((n_filters, n_fft // 2 + 1))
        for m in range(1, n_filters + 1):
            lo, cen, hi = bin_pts[m-1], bin_pts[m], bin_pts[m+1]
            for k in range(lo, cen):
                if cen - lo > 0:
                    fbank[m-1, k] = (k - lo) / (cen - lo)
            for k in range(cen, hi):
                if hi - cen > 0:
                    fbank[m-1, k] = (hi - k) / (hi - cen)
        return fbank

    FILTERBANK = mel_filterbank(N_FILTERS, N_FFT, SR)
    HAMMING    = np.hamming(FRAME_LEN)

    # DCT-II with orthogonal normalization (numpy-only, replaces scipy.fftpack.dct)
    def dct2_ortho(x):
        """DCT-II with ortho normalization. x shape: (n_frames, N_FILTERS)."""
        N   = x.shape[1]
        k   = np.arange(N, dtype=np.float64)
        n   = np.arange(N, dtype=np.float64)
        cos = np.cos(np.pi * k[:, None] * (2 * n[None, :] + 1) / (2 * N))  # (N, N)
        out = np.dot(x, cos.T)       # (n_frames, N)
        # Orthogonal normalization
        out[:, 0] *= np.sqrt(1.0 / (4 * N))
        out[:, 1:] *= np.sqrt(1.0 / (2 * N))
        return out

    def extract_mfcc(signal, n_mfcc=N_MFCC):
        # Pre-emphasis (replaces scipy.signal.lfilter)
        emphasized = np.concatenate([[signal[0]], signal[1:] - PRE_EMPH * signal[:-1]])

        # Framing
        n_frames = 1 + (len(emphasized) - FRAME_LEN) // HOP_LEN
        frames   = np.stack([
            emphasized[i * HOP_LEN : i * HOP_LEN + FRAME_LEN] * HAMMING
            for i in range(n_frames)
        ])  # (n_frames, FRAME_LEN)

        # Power spectrum
        mag_spec = np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2

        # Mel filterbank + log
        mel_spec = np.dot(mag_spec, FILTERBANK.T)
        mel_spec = np.where(mel_spec == 0, 1e-10, mel_spec)
        log_mel  = np.log(mel_spec)

        # DCT to get MFCCs
        mfccs = dct2_ortho(log_mel)[:, :n_mfcc]

        # Aggregate: mean + std across frames
        return np.concatenate([mfccs.mean(axis=0), mfccs.std(axis=0)])

    print("Extracting MFCC features (40 coeffs x mean+std = 80 dims)...")
    features = np.array([extract_mfcc(sig) for sig in audio_signals], dtype=np.float32)
    print(f"  Feature matrix: {features.shape}\n")

    # ------------------------------------------------------------------ #
    # 3. Encode Labels and Split (pure numpy)
    # ------------------------------------------------------------------ #
    # Label encoding
    label_to_idx = {name: i for i, name in enumerate(EMOTIONS)}
    y = np.array([label_to_idx[l] for l in labels], dtype=np.int32)

    # Stratified shuffle split — numpy only
    def stratified_split(X, y, test_ratio, seed=42):
        rng = np.random.RandomState(seed)
        classes = np.unique(y)
        train_idx, test_idx = [], []
        for c in classes:
            idx = np.where(y == c)[0]
            idx = rng.permutation(idx)
            n_test = max(1, int(len(idx) * test_ratio))
            test_idx.extend(idx[:n_test].tolist())
            train_idx.extend(idx[n_test:].tolist())
        return (X[train_idx], X[test_idx],
                y[train_idx], y[test_idx])

    X_tv, X_test, y_tv, y_test = stratified_split(features, y, test_ratio=0.20, seed=42)
    X_train, X_val, y_train, y_val = stratified_split(X_tv, y_tv, test_ratio=0.15, seed=7)

    print(f"Data splits:")
    print(f"  Train: {X_train.shape[0]} samples")
    print(f"  Val:   {X_val.shape[0]} samples")
    print(f"  Test:  {X_test.shape[0]} samples\n")

    # Feature standardization
    feat_mean = X_train.mean(axis=0)
    feat_std  = X_train.std(axis=0)
    feat_std  = np.where(feat_std == 0, 1.0, feat_std)

    X_train = (X_train - feat_mean) / feat_std
    X_val   = (X_val   - feat_mean) / feat_std
    X_test  = (X_test  - feat_mean) / feat_std

    # ------------------------------------------------------------------ #
    # 4. Build DNN
    # ------------------------------------------------------------------ #
    inp = Input(shape=(features.shape[1],), name='mfcc_input')
    x   = layers.Dense(256, activation='relu', name='dense_1')(inp)
    x   = layers.BatchNormalization(name='bn_1')(x)
    x   = layers.Dropout(0.35, name='drop_1')(x)
    x   = layers.Dense(128, activation='relu', name='dense_2')(x)
    x   = layers.BatchNormalization(name='bn_2')(x)
    x   = layers.Dropout(0.30, name='drop_2')(x)
    x   = layers.Dense(64,  activation='relu', name='dense_3')(x)
    x   = layers.Dropout(0.20, name='drop_3')(x)
    out = layers.Dense(len(EMOTIONS), activation='softmax', name='output')(x)

    model = Model(inp, out, name='Emotion_DNN')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # ------------------------------------------------------------------ #
    # 5. Training
    # ------------------------------------------------------------------ #
    EPOCHS     = 60
    BATCH_SIZE = 32

    print(f"\nTraining DNN (epochs={EPOCHS}, batch={BATCH_SIZE})...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        shuffle=True,
        verbose=1
    )

    # ------------------------------------------------------------------ #
    # 6. Evaluation
    # ------------------------------------------------------------------ #
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    # Confusion matrix (numpy)
    n_cls = len(EMOTIONS)
    cm = np.zeros((n_cls, n_cls), dtype=np.int32)
    for t, p in zip(y_test, y_pred):
        cm[t, p] += 1

    # Per-class F1 score (numpy)
    f1 = np.zeros(n_cls)
    for c in range(n_cls):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1[c] = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    labels_ordered = np.array(EMOTIONS)

    print(f"\nTest Accuracy: {test_acc*100:.2f}%")
    print(f"Per-class F1 scores:")
    for emo, score in zip(labels_ordered, f1):
        print(f"  {emo:<12}: {score:.3f}")
    print()

    # ------------------------------------------------------------------ #
    # 7. 4-Panel Dashboard
    # ------------------------------------------------------------------ #
    print("Generating 4-panel emotion recognition dashboard...")

    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)

    emo_colors = ['#3498db', '#2ecc71', '#9b59b6', '#e74c3c', '#e67e22', '#1abc9c']

    # ── Panel 1: Accuracy Curves ────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(history.history['accuracy'],     label='Train Accuracy', color='#e74c3c', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy',   color='#3498db', linewidth=2)
    ax1.axhline(test_acc, color='#2ecc71', linestyle=':', linewidth=1.5,
                label=f'Test Acc: {test_acc*100:.1f}%')
    ax1.set_title("Training & Validation Accuracy", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(fontsize=9)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, linestyle='--', alpha=0.35)

    # ── Panel 2: Loss Curves ────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(history.history['loss'],     label='Train Loss', color='#e74c3c', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Val Loss',   color='#3498db', linewidth=2)
    ax2.set_title("Training & Validation Loss", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Sparse Categorical Crossentropy")
    ax2.legend(fontsize=9)
    ax2.grid(True, linestyle='--', alpha=0.35)

    # ── Panel 3: Confusion Matrix ───────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    im = ax3.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(labels_ordered))
    ax3.set_xticks(tick_marks)
    ax3.set_yticks(tick_marks)
    ax3.set_xticklabels(labels_ordered, rotation=35, ha='right', fontsize=9)
    ax3.set_yticklabels(labels_ordered, fontsize=9)
    ax3.set_title("Confusion Matrix (Test Set)", fontsize=11, fontweight='bold')
    ax3.set_ylabel("True Label")
    ax3.set_xlabel("Predicted Label")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax3.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=10,
                     color='white' if cm[i, j] > thresh else 'black')

    # ── Panel 4: Per-class F1 Score ─────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    bars = ax4.bar(labels_ordered, f1, color=emo_colors, edgecolor='white', linewidth=1.2)
    ax4.set_title("Per-class F1 Score", fontsize=11, fontweight='bold')
    ax4.set_ylabel("F1 Score")
    ax4.set_ylim(0, 1.15)
    ax4.set_xticklabels(labels_ordered, rotation=20, ha='right', fontsize=9)
    ax4.axhline(np.mean(f1), color='#e74c3c', linestyle='--', linewidth=1.5,
                label=f'Mean F1: {np.mean(f1):.3f}')
    ax4.legend(fontsize=9)
    ax4.grid(axis='y', linestyle='--', alpha=0.35)
    for bar, val in zip(bars, f1):
        ax4.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.02,
                 f'{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    fig.suptitle("Project 54: Speech Emotion Recognition (MFCC + DNN)\n"
                 f"Test Accuracy: {test_acc*100:.1f}% | Mean F1: {np.mean(f1):.3f}",
                 fontsize=13, fontweight='bold')

    output_filename = "emotion_recognition_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()

    print(f"Success! Dashboard saved as '{output_filename}'.")
    print("====================================================")


if __name__ == "__main__":
    main()
