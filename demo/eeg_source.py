"""
Live EEG source abstraction.

EEGSource hides where samples come from behind one method: get_window().
Today it's backed by BrainFlow's SYNTHETIC_BOARD (or a NumPy fallback if
BrainFlow isn't installed). To use a real OpenBCI Cyton later, swap the
board_id below for BoardIds.CYTON_BOARD and pass the serial port — nothing
else in this codebase (preprocessing, features, classifier, live_demo)
needs to change.

ALL DATA FROM THIS FILE IS SIMULATED. No real EEG hardware is used.
"""
from __future__ import annotations

import time
import logging
import numpy as np

log = logging.getLogger(__name__)

try:
    from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
    _HAS_BRAINFLOW = True
except ImportError:
    _HAS_BRAINFLOW = False

N_CHANNELS = 8
SAMPLING_RATE = 250  # Hz
# Cyton montage (grant Part 1): 7 EEG sites over frontal + parietal midline,
# plus one dedicated EOG channel near the eyelids for blink-artifact regression.
# Ref at earlobes (A1/A2), ground at Fpz. EOG is the LAST channel so EEG
# channel indices (incl. F3=2, F4=3) are identical in full- and EEG-only views.
CHANNEL_NAMES = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Pz", "EOG"]
EOG_CHANNEL = "EOG"
EEG_CHANNEL_NAMES = [c for c in CHANNEL_NAMES if c != EOG_CHANNEL]


class EEGSource:
    """Streaming source of multi-channel EEG, windowed on demand.

    get_window(n_seconds) always returns the most recent n_seconds of
    data as a (N_CHANNELS, n_seconds * SAMPLING_RATE) array.
    """

    def __init__(self, use_brainflow: bool = True, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.board = None
        self._session_prepared = False
        self._stream_started = False
        self._backend = "numpy"

        if use_brainflow and _HAS_BRAINFLOW:
            try:
                params = BrainFlowInputParams()
                self.board_id = BoardIds.SYNTHETIC_BOARD
                self.board = BoardShim(self.board_id, params)
                self.board.prepare_session()
                self._session_prepared = True
                self.board.start_stream()
                self._stream_started = True
                self.eeg_channels = BoardShim.get_eeg_channels(self.board_id)[:N_CHANNELS]
                self._backend = "brainflow"
            except Exception as exc:  # installed but unusable is the common case
                log.warning("BrainFlow unavailable (%s); falling back to NumPy", exc)
                self._teardown_brainflow()

        if self._backend == "numpy":
            self._init_numpy_fallback()

    def _init_numpy_fallback(self):
        self.board = None
        # Rolling buffer for the numpy fallback. It starts empty and grows
        # to hold at least 10 s (or the largest requested window).
        self._buffer = np.zeros((N_CHANNELS, 0))
        self._buffer_capacity = SAMPLING_RATE * 10
        self._n_generated = 0

    def get_window(self, n_seconds: float = 2.0) -> np.ndarray:
        """Return the latest window as (N_CHANNELS, n_seconds*SAMPLING_RATE)."""
        n_samples = int(n_seconds * SAMPLING_RATE)

        if self._backend == "brainflow":
            data = self.board.get_current_board_data(n_samples)
            window = data[self.eeg_channels, :]
            if window.shape[1] < n_samples:
                pad = np.zeros((N_CHANNELS, n_samples - window.shape[1]))
                window = np.hstack([pad, window])
            return window

        # NumPy fallback: append one contiguous block to the rolling buffer and
        # return its tail, so consecutive calls share sample history instead of
        # fabricating unrelated noise every time. Noise is white by design; the
        # alpha sinusoid stays phase-continuous via _n_generated.
        start = self._n_generated
        t = (start + np.arange(n_samples)) / SAMPLING_RATE
        self._n_generated += n_samples
        block = self.rng.normal(0, 5, size=(N_CHANNELS, n_samples))
        block += 10 * np.sin(2 * np.pi * 10 * t)[None, :]  # baseline alpha hum

        if n_samples > self._buffer_capacity:
            self._buffer_capacity = n_samples
        self._buffer = np.hstack([self._buffer, block])
        self._buffer = self._buffer[:, -self._buffer_capacity:]
        return self._buffer[:, -n_samples:]

    def _teardown_brainflow(self):
        """Release only the BrainFlow pieces that actually started."""
        if self.board is None:
            return
        if self._stream_started:
            try:
                self.board.stop_stream()
            except Exception:
                pass
            self._stream_started = False
        if self._session_prepared:
            try:
                self.board.release_session()
            except Exception:
                pass
            self._session_prepared = False

    def close(self):
        if self._backend == "brainflow":
            self._teardown_brainflow()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
