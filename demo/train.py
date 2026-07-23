"""
Train a GradientBoostingClassifier on the synthetic labeled dataset.

Uses a SESSION-WISE split (not a random row split): held-out sessions are
entirely unseen during training. Random row splitting would leak — windows
from the same session are correlated (same underlying noise draw, same
drift), so a random split lets the model partly memorize session-specific
quirks instead of the state-dependent spectral pattern we actually care
about.

Run: python train.py
Outputs: model.joblib, confusion_matrix.png, prints precision/recall.

ALL DATA IS SYNTHETIC. Metrics below reflect separability of the
illustrative synthetic spectral profiles in synth_data.py, not real-world
classifier performance on human EEG.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import joblib

from synth_data import generate_dataset, STATES
from preprocessing import preprocess
from features import extract_feature_vector

N_SESSIONS = 6
WINDOWS_PER_STATE = 240
TEST_SESSIONS = {N_SESSIONS - 2, N_SESSIONS - 1}  # last two sessions held out


def build_features(X_windows, session_id):
    feats, kept_y_idx, kept_sessions = [], [], []
    for i, window in enumerate(X_windows):
        cleaned, bad = preprocess(window)
        if bad:
            continue  # bad-window rejection: skip artifact-dominated windows
        feats.append(extract_feature_vector(cleaned))
        kept_y_idx.append(i)
        kept_sessions.append(session_id[i])
    return np.array(feats), kept_y_idx, kept_sessions


def main():
    print("Generating synthetic labeled dataset (SIMULATED DATA)...")
    X_windows, y, session_id = generate_dataset(
        n_windows_per_state=WINDOWS_PER_STATE, n_sessions=N_SESSIONS
    )

    X_feat, kept_idx, kept_sessions = build_features(X_windows, session_id)
    y_kept = np.array([y[i] for i in kept_idx])
    kept_sessions = np.array(kept_sessions)

    n_rejected = len(X_windows) - len(kept_idx)
    print(f"Extracted features for {len(kept_idx)} windows ({n_rejected} rejected as bad).")

    train_mask = ~np.isin(kept_sessions, list(TEST_SESSIONS))
    test_mask = ~train_mask

    X_train, y_train = X_feat[train_mask], y_kept[train_mask]
    X_test, y_test = X_feat[test_mask], y_kept[test_mask]
    print(f"Train: {len(X_train)} windows (sessions {sorted(set(kept_sessions[train_mask]))})")
    print(f"Test:  {len(X_test)} windows (sessions {sorted(set(kept_sessions[test_mask]))}, held out)")

    clf = GradientBoostingClassifier(random_state=0)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("\n=== Classification report (held-out sessions, SIMULATED DATA) ===")
    print(classification_report(y_test, y_pred, labels=STATES))

    cm = confusion_matrix(y_test, y_pred, labels=STATES)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=STATES)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix — SIMULATED DATA ONLY")
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=150)
    print("Saved confusion_matrix.png")

    joblib.dump(clf, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
