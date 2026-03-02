# SIGNALS Audio Processor - AI Agent Instructions

## Project Overview
A Python/Tkinter GUI for loading, processing, and analyzing WAV/MP3/MP4 audio files. The core workflow is: **Load Audio → Select Signal → Process/Analyze → Play Results**.

## Architecture

### Main Class: `AudioProcessorGUI`
Single monolithic class managing all GUI and audio logic. State includes:
- `self.signals`: List of tuples `(Fs, y)` where Fs is sample rate and y is normalized float32 waveform
- `self.file_paths`: Parallel list of file paths for display
- `self.detected_sounds[idx]`: Dict storing NMF-decomposed components (key=file index, value=list of dicts with 'label', 'frequency', 'signal')
- Playback state: `self.play_stream`, `self.play_pos`, `self.is_paused`, `self.play_data`

### Key Data Flow
1. **Audio Loading** (`load_audio`): WAV uses `scipy.io.wavfile`, MP3/MP4 use `pydub.AudioSegment`, normalize to [-1, 1]
2. **Sound Detection** (`detect_sounds`): STFT → NMF decomposition (sklearn) → reconstruct components via inverse-STFT → store in `detected_sounds[idx]`
3. **Playback**: `start_playback` uses `sounddevice.OutputStream` with callback that reads from `play_data` in chunks, respects pause state via spacebar

## Critical Patterns & Conventions

### Normalization
All waveforms normalized to [-1, 1] range by dividing by max absolute value (prevents distortion, required for playback).

### Sample Rate Handling
Sample rate `Fs` stored with signal as tuple `(Fs, y)`. Always extract as `Fs, y = self.signals[idx]` — order matters.

### Playback Callback Pattern
`sounddevice.OutputStream` callback must:
1. Check `if self.play_data is None: raise sd.CallbackStop()`
2. Extract chunk from `self.play_data[self.play_pos:self.play_pos+frames]`
3. Pad if final chunk (fill remainder with zeros, then raise `CallbackStop()`)
4. Update `self.play_pos` after writing

### Stub Methods
Incomplete functions exist: `add_noise()`, `play_noisy()`, `play_noise()`, `filter_signal()`, `play_filtered()`, `play_mix()` — implementations follow the playback pattern.

## Dependencies & Externals
- **FFmpeg**: Required for MP3/MP4 support (checked at runtime via exception handling)
- **scikit-learn**: Used only in `detect_sounds()` for NMF; wrapped in try/except
- **sounddevice**: Real-time audio I/O; callbacks must be non-blocking
- **matplotlib**: Embedded in Tk via `matplotlib.use("TkAgg")` before import (critical order)

## Testing & Debugging
- Run: `python signals.py` (no CLI args)
- Last exit code 1 suggests unhandled exception or import failure
- Check: matplotlib backend set before `import matplotlib.pyplot`
- Debug playback: sounddevice errors print to console via callback `print(status)`

## UI Convention
- Buttons trigger methods directly (no event loop external to Tkinter)
- Warnings/errors use `messagebox.showwarning()` or `messagebox.showerror()`
- Listbox index (`idx`) used throughout to reference signals — **never mix with sound indices**

## Common Pitfalls
1. **Forgetting to normalize audio** → playback clips/distorts
2. **STFT/iSTFT frame mismatch** → `xrec` length != `y` length → use `xrec[:len(y)]`
3. **Callback blocking** → GUI freezes; use non-blocking operations only
4. **Phase loss in NMF** → multiply magnitude by `np.exp(1j * np.angle(Zxx))` to preserve original phase
5. **Spacebar binding** → `master.bind("<space>", ...)` must bind to root window, not widgets
