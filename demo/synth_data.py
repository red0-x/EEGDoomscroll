"""
Labeled synthetic EEG generator: rest / reading / scroll / doomscroll.

ALL SIGNAL PROPERTIES BELOW ARE ILLUSTRATIVE ASSUMPTIONS, not measured
results. They are chosen to be directionally consistent with the published
literature so a classifier has something real to separate, but they are
NOT derived from any EEG recording of doomscrolling behavior (none has
been collected yet — see project README).

Assumptions (mark these as illustrative when narrating):
  - REST:       high posterior (Pz, parietal midline) alpha (8-12 Hz), low
                frontal theta. Classic eyes-relaxed/idle alpha rhythm.
  - READING:    moderate alpha + frequent ocular/scanning artifacts
                (saccades) layered on frontal channels, since reading
                involves rhythmic controlled eye movement.
  - SCROLL:     intermediate profile between reading and doomscroll —
                partial posterior alpha suppression, mild frontal theta,
                representing engaged-but-not-compulsive scanning.
  - DOOMSCROLL: elevated frontal theta (4-8 Hz, associated with sustained
                cognitive/emotional engagement and reduced top-down
                control) + suppressed posterior alpha (attention pulled
                outward, less idle/relaxed cortex).

Posterior is the single parietal-midline site Pz (grant montage has no
occipital electrodes). Blink artifacts are injected strongest on the
dedicated EOG channel plus the frontal EEG channels; jaw-clench artifacts
are broadband EMG (temporal/frontal heavy) — so preprocessing's EOG
regression and amplitude rejection have real work to do.
"""
from __future__ import annotations

import numpy as np

from eeg_source import N_CHANNELS, SAMPLING_RATE, CHANNEL_NAMES

STATES = ["rest", "reading", "scroll", "doomscroll"]

# channel index helpers (order defined in eeg_source.CHANNEL_NAMES)
_IDX = {name: i for i, name in enumerate(CHANNEL_NAMES)}
FRONTAL = [_IDX["Fp1"], _IDX["Fp2"], _IDX["F3"], _IDX["F4"], _IDX["F7"], _IDX["F8"]]
POSTERIOR = [_IDX["Pz"]]
EOG = _IDX["EOG"]


def _band_signal(t, freq_lo, freq_hi, amp, rng, n_channels, channels=None):
    """Sum of a few sinusoids within [freq_lo, freq_hi] on selected channels."""
    sig = np.zeros((n_channels, len(t)))
    target = channels if channels is not None else range(n_channels)
    for ch in target:
        for _ in range(3):
            f = rng.uniform(freq_lo, freq_hi)
            phase = rng.uniform(0, 2 * np.pi)
            sig[ch] += amp * rng.uniform(0.6, 1.0) * np.sin(2 * np.pi * f * t + phase) #main signal generation 
    return sig


def _add_blink(window, t, rng):
    """Large slow deflection (~0.3-0.5s), eyes-blink-like.

    Strongest on the dedicated EOG channel (that's what it's there for),
    with volume-conducted spread onto the frontal EEG channels.
    """
    onset = rng.uniform(0, t[-1] - 0.4)
    width = rng.uniform(0.15, 0.3)
    envelope = np.exp(-0.5 * ((t - onset) / width) ** 2)
    amp = rng.uniform(40, 70)
    for ch in FRONTAL:
        window[ch] += amp * envelope
    window[EOG] += amp * rng.uniform(1.3, 1.7) * envelope  # EOG picks up the blink hardest


def _add_jaw_clench(window, t, rng, n_channels):
    """Broadband high-frequency EMG burst, frontal/temporal heavy."""
    onset = rng.uniform(0, max(t[-1] - 0.3, 0.05))
    width = rng.uniform(0.1, 0.25)
    envelope = np.exp(-0.5 * ((t - onset) / width) ** 2)
    burst = rng.normal(0, 1, size=(n_channels, len(t))) * envelope
    amp = rng.uniform(30, 60)
    window += amp * burst * 0.5  # dampen on non-frontal via broadcast below
    for ch in FRONTAL:
        window[ch] += amp * envelope * rng.normal(0, 1, size=len(t)) * 0.5


def _session_params(rng: np.random.Generator):
    """Per-session nuisance parameters.

    Real recording sessions differ in electrode impedance, amplifier gain, slow
    drift and blink rate. Drawing those per session is what makes a session-wise
    split a genuine test of generalization rather than an i.i.d. row split.
    """
    return {
        "noise_scale": rng.uniform(0.8, 1.2),
        "gain": rng.uniform(0.9, 1.1, size=N_CHANNELS),
        "offset": rng.uniform(-2.0, 2.0, size=N_CHANNELS),
        "drift": rng.uniform(-1.5, 1.5, size=N_CHANNELS),
        "blink_rate": rng.uniform(0.7, 1.3),
    }


def generate_window(state: str, rng: np.random.Generator, n_seconds: float = 2.0, session=None):
    """Generate one labeled (n_channels, n_samples) synthetic EEG window.

    session, when given, is a dict from _session_params(); it scales the noise
    floor, adds per-channel gain/offset/drift, and scales blink probability.
    Leave it None for a plain single-session window.
    """
    if state not in STATES:
        raise ValueError(f"unknown state {state!r}")

    noise_scale = 1.0 if session is None else session["noise_scale"]
    blink_rate = 1.0 if session is None else session["blink_rate"]

    n_samples = int(n_seconds * SAMPLING_RATE)
    t = np.arange(n_samples) / SAMPLING_RATE

    window = rng.normal(0, 4 * noise_scale, size=(N_CHANNELS, n_samples))  # noise floor

    if state == "rest":
        window += _band_signal(t, 8, 12, amp=18, rng=rng, n_channels=N_CHANNELS, channels=POSTERIOR)
        window += _band_signal(t, 4, 8, amp=3, rng=rng, n_channels=N_CHANNELS, channels=FRONTAL)

    elif state == "reading":
        window += _band_signal(t, 8, 12, amp=10, rng=rng, n_channels=N_CHANNELS, channels=POSTERIOR)
        window += _band_signal(t, 4, 8, amp=5, rng=rng, n_channels=N_CHANNELS, channels=FRONTAL)
        for _ in range(rng.integers(1, 3)):  # frequent saccade-like blips
            _add_blink(window, t, rng)

    elif state == "scroll":
        window += _band_signal(t, 8, 12, amp=6, rng=rng, n_channels=N_CHANNELS, channels=POSTERIOR)
        window += _band_signal(t, 4, 8, amp=8, rng=rng, n_channels=N_CHANNELS, channels=FRONTAL)
        if rng.random() < 0.4 * blink_rate:
            _add_blink(window, t, rng)

    elif state == "doomscroll":
        window += _band_signal(t, 8, 12, amp=2, rng=rng, n_channels=N_CHANNELS, channels=POSTERIOR)  # suppressed alpha
        window += _band_signal(t, 4, 8, amp=14, rng=rng, n_channels=N_CHANNELS, channels=FRONTAL)  # elevated theta
        if rng.random() < 0.2 * blink_rate:
            _add_blink(window, t, rng)

    # occasional jaw clench artifact, any state
    if rng.random() < 0.15:
        _add_jaw_clench(window, t, rng, N_CHANNELS)

    # persistent 60 Hz line noise + 1/f drift, for preprocessing to remove
    window += 3 * np.sin(2 * np.pi * 60 * t)[None, :]
    window += rng.normal(0, 1, size=(N_CHANNELS, 1)) * np.linspace(1, -1, n_samples)[None, :] * 5

    if session is not None:
        window = window * session["gain"][:, None]
        window += session["offset"][:, None]
        window += session["drift"][:, None] * np.linspace(0, 1, n_samples)[None, :]

    return window


def generate_session(state_sequence, rng: np.random.Generator, n_seconds: float = 2.0):
    """Generate a labeled session: list of (window, label) for a sequence of states."""
    return [(generate_window(s, rng, n_seconds), s) for s in state_sequence]


def generate_dataset(n_windows_per_state: int = 150, n_sessions: int = 4, seed: int = 42):
    """Build a session-labeled dataset for train/test splitting without leakage.

    Returns X: list of (n_channels, n_samples) windows, y: list of state labels,
    session_id: list of ints (which recording session each window came from).

    Each session gets its own spawned seed and its own nuisance parameters
    (noise scale, per-channel gain/offset/drift, blink rate), so sessions are
    not statistically identical and session-wise splitting tests generalization.
    """
    X, y, session_id = [], [], []
    per_session = n_windows_per_state // n_sessions or 1

    # Spawn one independent stream per session, so adding sessions does not
    # reshuffle the windows of earlier sessions.
    session_seeds = np.random.SeedSequence(seed).spawn(n_sessions)

    for sess, session_seed in enumerate(session_seeds):
        session_rng = np.random.default_rng(session_seed)
        session = _session_params(session_rng)
        for state in STATES:
            for _ in range(per_session):
                X.append(generate_window(state, session_rng, session=session))
                y.append(state)
                session_id.append(sess)

    return X, y, session_id
