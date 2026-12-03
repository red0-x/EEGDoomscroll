# EEGDoomscroll: simulated-data demo

One slice of a five-month plan to detect doomscrolling in real time from
EEG, and tell it apart from reading, active viewing, and rest.

**Everything here runs on simulated EEG, not real recordings.** I don't
have the Cyton headset or the Android app built yet, so there's no real
brain data in this repo. That's the whole point of this slice: prove the
pipeline before the hardware shows up. README, notebook, live demo window,
all of it says "simulated" somewhere on screen.

## What's here

| File | Purpose |
|---|---|
| `eeg_source.py` | `EEGSource` — 8ch/250Hz streaming source, BrainFlow synthetic board or NumPy fallback |
| `synth_data.py` | Labeled generator for rest / reading / scroll / doomscroll, with blink/jaw artifacts |
| `preprocessing.py` | Detrend, 1-45Hz bandpass, 60Hz notch, bad-window rejection, optional EOG regression |
| `features.py` | Hann-windowed FFT band power (delta/theta/alpha/beta) + frontal alpha asymmetry |
| `train.py` | Trains a `GradientBoostingClassifier`, session-wise split, saves confusion matrix PNG |
| `live_demo.py` | Live 2s-updating window: raw/cleaned trace, band power, FFT, predicted state label |
| `walkthrough.ipynb` | Narrated end-to-end walkthrough of all the above, with an optional real-EEG (MNE) sanity cell |
| `test_pipeline.py` | A few sanity tests (`pytest test_pipeline.py -q`) |

## 30-second: how to run and how to record

```bash
cd demo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py        # trains model, saves model.joblib + confusion_matrix.png
python live_demo.py    # opens the live window — start screen recording, then run this

python -m ipykernel install --user --name eegdoomscroll-demo --display-name "EEGDoomscroll demo"
jupyter lab            # then pick the "EEGDoomscroll demo" kernel for walkthrough.ipynb
```

Notebook needs its own kernel registered against this venv — that's what the
`ipykernel install` line above does. Skip it and Jupyter falls back to
whatever kernel it finds (often none), which is why you'd see "requires the
ipykernel package" errors.

`live_demo.py` opens a matplotlib window that updates every ~2s, switches
its underlying "true" state every 15-25s, and always shows a red
**SIMULATED DATA** watermark. Let it run for a minute or two while you
talk over it — that's the Loom centerpiece. `Ctrl+C` or close the window
to stop.

The two files `train.py` writes (`model.joblib`, `confusion_matrix.png`) are
build artifacts, not source. They are generated beside `train.py` and ignored
by git; rerun `python train.py` to recreate them. `live_demo.py` loads the
model from its own directory, so it does not matter where you launch it from.

BrainFlow is optional (`pip install brainflow`) — without it,
`eeg_source.py` falls back to a plain NumPy signal generator automatically.
If BrainFlow is installed but its board cannot start (no Cyton attached, or
the device is busy), `EEGSource` logs the reason and uses the same NumPy
fallback instead of raising.

## How to swap in a real OpenBCI Cyton later

`EEGSource` in `eeg_source.py` is the only file that knows where samples
come from. To go from simulated to real hardware, install `brainflow`,
change `BoardIds.SYNTHETIC_BOARD` to `BoardIds.CYTON_BOARD` in
`EEGSource.__init__`, and pass the Cyton's serial port via
`BrainFlowInputParams().serial_port`. Nothing in `preprocessing.py`,
`features.py`, `train.py`, or `live_demo.py` needs to change — they all
consume whatever `EEGSource.get_window()` returns.

## Non-goals

No real-hardware code beyond the synthetic-board switch. No Android app,
no real phone/interaction data. No claims of real classification
performance anywhere — the metrics in `train.py`/the notebook describe
how separable the *illustrative synthetic* spectral profiles are, not
real-world accuracy on human EEG.
