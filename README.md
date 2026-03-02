# Signals GUI

Simple Python/Tkinter application for loading, playing and processing WAV audio files.

## Features

* Load one or more audio files (`.wav`, `.mp3`, `.mp4`, `.m4a`) from disk (upload your own audio).
  - MP4 support requires [FFmpeg](https://ffmpeg.org/) installed and on your PATH.
* Each file appears as `Audio 1`, `Audio 2`, etc. in the list box.
* Play original signal, add adjustable noise, play the noisy version or just the noise.
* Apply a low‑pass Butterworth filter with adjustable cutoff and listen to the filtered output.
* Plot the time‑domain waveform of the selected signal.
* "Play Mix" will sum all loaded originals and play the mixture (useful for hearing all noises together).
* Remove a file from the list to "eliminate" that sound; the mix will then drop it.

## Usage

1. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```

2. Run the GUI:
   ```bash
   python signals.py
   ```

* Use the "Load Audio" button to choose audio files. After they appear in the list you
   can select one and use the various controls.  When playback begins you can press the
   **spacebar** to pause/resume and regain access to other buttons.

> The program only uses Python and does not modify any other project files.  
> The original MATLAB-style processing is now wrapped in a user interface.