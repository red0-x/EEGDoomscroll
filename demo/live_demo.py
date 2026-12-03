"""
Live demo: updates ~every 2s, shows raw vs cleaned EEG, band-power bars,
before/after FFT spectrum, and the current predicted state.

Drives a synthetic "ground truth" state that changes every ~15-25s so the
predicted label visibly moves on screen. A SIMULATED DATA watermark stays
on screen at all times.

Run: python live_demo.py   (train.py must have been run first to produce model.joblib)

THIS IS A DEMONSTRATION ON SIMULATED DATA. No real EEG hardware or human
brain data is used anywhere in this script.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import joblib
from pathlib import Path

from synth_data import generate_window, STATES
from features import window_to_features, band_powers, band_power_spectrum, BANDS
from eeg_source import SAMPLING_RATE, CHANNEL_NAMES

WINDOW_SECONDS = 2.0
STATE_SWITCH_MIN_S = 15
STATE_SWITCH_MAX_S = 25
UPDATE_INTERVAL_MS = 2000
MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")


class LiveDemoState:
    def __init__(self, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        self.clf = joblib.load(MODEL_PATH)
        self.true_state = "rest"
        self.ticks_until_switch = self._new_switch_delay()
        self.tick = 0

    def _new_switch_delay(self):
        seconds = self.rng.uniform(STATE_SWITCH_MIN_S, STATE_SWITCH_MAX_S)
        return int(seconds * 1000 / UPDATE_INTERVAL_MS)

    def step(self):
        self.tick += 1
        self.ticks_until_switch -= 1
        if self.ticks_until_switch <= 0:
            self.true_state = self.rng.choice([s for s in STATES if s != self.true_state])
            self.ticks_until_switch = self._new_switch_delay()

        raw = generate_window(self.true_state, self.rng, n_seconds=WINDOW_SECONDS)
        feat, cleaned = window_to_features(raw)
        if feat is None:
            # Same rejection rule as training: never classify an artifact window.
            return raw, cleaned, self.true_state, None, None, True
        proba = self.clf.predict_proba(feat.reshape(1, -1))[0]
        pred = self.clf.classes_[int(np.argmax(proba))]
        return raw, cleaned, self.true_state, pred, proba, False


def main():
    state = LiveDemoState()
    fs = SAMPLING_RATE
    n_samples = int(WINDOW_SECONDS * fs)
    t_axis = np.arange(n_samples) / fs

    fig = plt.figure(figsize=(13, 8))
    fig.suptitle("EEG Doomscroll Detector — LIVE DEMO", fontsize=14, fontweight="bold")

    ax_raw = fig.add_subplot(2, 2, 1)
    ax_bands = fig.add_subplot(2, 2, 2)
    ax_fft = fig.add_subplot(2, 2, 3)
    ax_label = fig.add_subplot(2, 2, 4)
    ax_label.axis("off")

    # watermark, always visible
    fig.text(0.5, 0.02, "SIMULATED DATA — NOT REAL EEG / NOT REAL RESULTS",
              ha="center", va="bottom", fontsize=11, color="red", fontweight="bold", alpha=0.85)

    label_text = ax_label.text(0.5, 0.62, "", ha="center", va="center", fontsize=36,
                                fontweight="bold", transform=ax_label.transAxes)
    truth_text = ax_label.text(0.5, 0.40, "", ha="center", va="center", fontsize=16,
                               transform=ax_label.transAxes)
    conf_text = ax_label.text(0.5, 0.16, "", ha="center", va="center", fontsize=12,
                              family="monospace", transform=ax_label.transAxes)

    def update(_frame):
        raw, cleaned, true_state, pred, proba, bad = state.step()

        # --- raw vs cleaned trace (first channel, Fp1, for readability) ---
        ax_raw.clear()
        ax_raw.plot(t_axis, raw[0], color="lightgray", label="raw (Fp1)", linewidth=1)
        ax_raw.plot(t_axis, cleaned[0], color="black", label="cleaned (Fp1)", linewidth=1)
        ax_raw.set_title("Raw vs Cleaned EEG" + ("  [window flagged: high amplitude]" if bad else ""))
        ax_raw.set_xlabel("time (s)")
        ax_raw.set_ylabel("amplitude (a.u.)")
        ax_raw.legend(loc="upper right", fontsize=8)

        # --- band power bars ---
        ax_bands.clear()
        powers = band_powers(cleaned, fs=fs)
        band_names = list(BANDS.keys())
        means = [powers[b].mean() for b in band_names]
        ax_bands.bar(band_names, means, color=["#8172B2", "#C44E52", "#4C72B0", "#55A868"])
        ax_bands.set_title("Band Power (mean across channels)")
        ax_bands.set_ylabel("power (a.u.)")

        # --- before/after FFT spectrum ---
        ax_fft.clear()
        freqs_raw, power_raw = band_power_spectrum(raw, fs=fs)
        freqs_clean, power_clean = band_power_spectrum(cleaned, fs=fs)
        mask = freqs_raw <= 60
        ax_fft.plot(freqs_raw[mask], power_raw[:, mask].mean(axis=0), color="lightgray", label="before")
        ax_fft.plot(freqs_clean[mask], power_clean[:, mask].mean(axis=0), color="black", label="after")
        ax_fft.set_title("FFT Spectrum (Hann-windowed, before/after cleaning)")
        ax_fft.set_xlabel("frequency (Hz)")
        ax_fft.set_ylabel("power (a.u.)")
        ax_fft.legend(loc="upper right", fontsize=8)

        # --- predicted state vs ground truth ---
        if pred is None:
            label_text.set_text("ARTIFACT\n(no prediction)")
            label_text.set_color("gray")
            label_text.set_fontsize(24)
            truth_text.set_text(f"true: {true_state}")
            conf_text.set_text("")
        else:
            match = pred == true_state
            label_text.set_text(pred.upper())
            label_text.set_fontsize(36)
            label_text.set_color("#2e7d32" if match else "#c62828")
            truth_text.set_text(f"true: {true_state}  [{'MATCH' if match else 'MISS'}]")
            truth_text.set_color("#2e7d32" if match else "#c62828")
            conf_text.set_text("\n".join(
                f"{cls:<10} {p * 100:5.1f}%" for cls, p in zip(state.clf.classes_, proba)
            ))

        fig.canvas.draw_idle()
        return []

    ani = animation.FuncAnimation(fig, update, interval=UPDATE_INTERVAL_MS, cache_frame_data=False)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.show()


if __name__ == "__main__":
    main()
