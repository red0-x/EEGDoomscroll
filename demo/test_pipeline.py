"""Sanity tests. Run: pytest test_pipeline.py -q"""
import numpy as np

from synth_data import generate_window, STATES
from preprocessing import preprocess, notch, bandpass
from features import extract_feature_vector, band_powers
from eeg_source import N_CHANNELS, SAMPLING_RATE, EEG_CHANNEL_NAMES


def test_generate_window_shape():
    rng = np.random.default_rng(0)
    for state in STATES:
        w = generate_window(state, rng)
        assert w.shape == (N_CHANNELS, int(2.0 * SAMPLING_RATE))
        assert np.isfinite(w).all()


def test_preprocess_attenuates_60hz_line_noise():
    # End-to-end check. The 1-45 Hz bandpass already does most of the attenuation
    # here; test_notch_attenuates_60hz_not_10hz covers the notch stage on its own.
    rng = np.random.default_rng(1)
    raw = generate_window("rest", rng)
    cleaned, _ = preprocess(raw)

    freqs = np.fft.rfftfreq(raw.shape[1], d=1 / SAMPLING_RATE)
    idx_60 = np.argmin(np.abs(freqs - 60))

    raw_power = np.abs(np.fft.rfft(raw, axis=-1))[:, idx_60].mean()
    clean_power = np.abs(np.fft.rfft(cleaned, axis=-1))[:, idx_60].mean()
    assert clean_power < raw_power * 0.5


def test_notch_attenuates_60hz_not_10hz():
    rng = np.random.default_rng(4)
    n_samples = 2 * SAMPLING_RATE
    t = np.arange(n_samples) / SAMPLING_RATE
    raw = (np.sin(2 * np.pi * 60 * t) + np.sin(2 * np.pi * 10 * t))[None, :]
    raw = raw + rng.normal(0, 0.1, size=raw.shape)  # broadband noise
    filtered = notch(raw)

    freqs = np.fft.rfftfreq(n_samples, d=1 / SAMPLING_RATE)

    def amp_at(x, f):
        return np.abs(np.fft.rfft(x, axis=-1))[0, np.argmin(np.abs(freqs - f))]

    # Strong attenuation at 60 Hz (filtfilt edge transients leak a little energy
    # back into the bin), and essentially none at 10 Hz.
    assert amp_at(filtered, 60) < 0.1 * amp_at(raw, 60)
    assert amp_at(filtered, 10) > 0.95 * amp_at(raw, 10)


def test_rest_has_more_posterior_alpha_than_doomscroll():
    rng = np.random.default_rng(2)
    # band_powers() indexes over EEG channels only (EOG dropped), so index via
    # EEG_CHANNEL_NAMES. Pz is the montage's only posterior site.
    posterior = [EEG_CHANNEL_NAMES.index("Pz")]

    rest_alpha, doom_alpha = [], []
    for _ in range(20):
        rest_w, _ = preprocess(generate_window("rest", rng))
        doom_w, _ = preprocess(generate_window("doomscroll", rng))
        rest_alpha.append(band_powers(rest_w)["alpha"][posterior].mean())
        doom_alpha.append(band_powers(doom_w)["alpha"][posterior].mean())

    assert np.mean(rest_alpha) > np.mean(doom_alpha)


def test_feature_vector_length_matches_bands_and_channels():
    rng = np.random.default_rng(3)
    w = generate_window("scroll", rng)
    cleaned, _ = preprocess(w)
    feat = extract_feature_vector(cleaned)
    # 4 bands * n_EEG_channels + 1 (frontal alpha asymmetry); EOG is excluded
    assert feat.shape == (4 * len(EEG_CHANNEL_NAMES) + 1,)


def test_bad_window_ignores_eog_amplitude():
    from eeg_source import CHANNEL_NAMES
    from preprocessing import is_bad_window, EOG_IDX

    rng = np.random.default_rng(5)
    w = rng.normal(0, 2, size=(len(CHANNEL_NAMES), 2 * SAMPLING_RATE))
    w[EOG_IDX, 100] = 500.0
    assert not is_bad_window(w)  # EOG alone does not reject a window
    w[0, 100] = 500.0
    assert is_bad_window(w)  # an EEG channel still does
    assert is_bad_window(w, eeg_only=False)


def test_numpy_source_returns_a_contiguous_stream():
    from eeg_source import EEGSource

    class ZeroNoise:
        @staticmethod
        def normal(_mean, _std, size):
            return np.zeros(size)

    stream = EEGSource(use_brainflow=False, seed=0)
    stream.rng = ZeroNoise()  # isolate the phase-continuous alpha term
    w1 = stream.get_window(2.0)
    w2 = stream.get_window(2.0)
    t = np.arange(4 * SAMPLING_RATE) / SAMPLING_RATE
    expected_alpha = 10 * np.sin(2 * np.pi * 10 * t)[None, :]
    assert np.allclose(np.hstack([w1, w2]), expected_alpha)

    # The returned window is the tail of the rolling buffer.
    assert np.allclose(w2, stream._buffer[:, -w2.shape[1]:])

    # A window longer than the default 10 s buffer must still work.
    long_window = stream.get_window(12.0)
    assert long_window.shape == (N_CHANNELS, 12 * SAMPLING_RATE)


def test_brainflow_init_failure_falls_back_to_numpy(monkeypatch):
    import eeg_source

    class FailingBoard:
        def __init__(self, *_args):
            pass

        def prepare_session(self):
            raise RuntimeError("no board present")

        def stop_stream(self):
            raise AssertionError("must not stop a stream that never started")

        def release_session(self):
            raise AssertionError("must not release a session that never started")

    monkeypatch.setattr(eeg_source, "_HAS_BRAINFLOW", True)
    monkeypatch.setattr(eeg_source, "BoardShim", lambda *_a: FailingBoard(), raising=False)
    monkeypatch.setattr(eeg_source, "BrainFlowInputParams", lambda: object(), raising=False)
    monkeypatch.setattr(
        eeg_source, "BoardIds", type("B", (), {"SYNTHETIC_BOARD": 0}), raising=False
    )

    src = eeg_source.EEGSource(use_brainflow=True, seed=0)
    assert src._backend == "numpy"
    assert src.get_window(1.0).shape == (N_CHANNELS, SAMPLING_RATE)
    src.close()


def test_generate_dataset_has_per_session_nuisance_and_is_deterministic():
    from synth_data import generate_dataset

    X, y, sess = generate_dataset(n_windows_per_state=80, n_sessions=4, seed=42)
    X2, _, _ = generate_dataset(n_windows_per_state=80, n_sessions=4, seed=42)
    assert all(np.array_equal(a, b) for a, b in zip(X, X2))

    means = [
        float(np.mean(np.stack([X[i] for i in range(len(X)) if sess[i] == k])))
        for k in range(4)
    ]
    assert len(set(round(m, 6) for m in means)) == 4  # sessions are not identical
