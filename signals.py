import os
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from scipy import signal
import sounddevice as sd
from scipy.io import wavfile
import tkinter as tk
from tkinter import filedialog, messagebox
from pydub import AudioSegment


class AudioProcessorGUI:
    def __init__(self, master):
        self.master = master
        master.title("Audio Signal Processor")

        self.file_paths = []
        self.signals = []
        self.detected_sounds = {}
        self.selected_sound_idx = None

        self.listbox = tk.Listbox(master)
        self.listbox.pack(fill=tk.BOTH, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        # playback state for pause/resume
        self.play_stream = None
        self.play_pos = 0
        self.is_paused = False
        self.play_data = None
        # bind spacebar to toggle pause
        master.bind("<space>", self.toggle_pause)

        ctrl = tk.Frame(master)
        ctrl.pack(fill=tk.X)

        tk.Button(ctrl, text="Load Audio", command=self.load_audio).pack(side=tk.LEFT)
        tk.Button(ctrl, text="Detect Sounds", command=self.detect_sounds).pack(side=tk.LEFT)
        tk.Button(ctrl, text="Play Original", command=self.play_original).pack(side=tk.LEFT)
        tk.Button(ctrl, text="Audio Without Noise", command=self.play_audio_without_noise).pack(side=tk.LEFT)
        tk.Button(ctrl, text="Play Detected", command=self.play_detected_sound).pack(side=tk.LEFT)

    # ================= AUDIO LOADING =================
    def load_audio(self):
        paths = filedialog.askopenfilenames(
            title="Select audio files",
            filetypes=[
                ("Audio files", "*.wav *.mp3 *.mp4 *.MP4 *.m4a *.M4A"),
                ("All files", "*.*"),
            ],
        )

        for p in paths:
            try:
                if p.lower().endswith(".wav"):
                    Fs, y = wavfile.read(p)
                    y = y.astype(np.float32)
                else:
                    audio = AudioSegment.from_file(p)
                    Fs = audio.frame_rate
                    y = np.array(audio.get_array_of_samples(), dtype=np.float32)

                    if audio.channels == 2:
                        y = y.reshape((-1, 2)).mean(axis=1)

            except Exception as e:
                messagebox.showerror("Error", f"Failed to load {p}\n{e}")
                continue

            if np.max(np.abs(y)) > 0:
                y = y / np.max(np.abs(y))

            self.file_paths.append(p)
            self.signals.append((Fs, y))

            self.listbox.insert(tk.END, os.path.basename(p))

    # ================= HELPERS =================
    def get_selected_index(self):
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showwarning("Warning", "No file selected")
            return None
        return sel[0]

    def on_select(self, event):
        pass

    # ================= AUDIO PLAYBACK =================
    def play_original(self):
        """Play the original audio file."""
        self.stop_playback()
        idx = self.get_selected_index()
        if idx is None:
            return
        Fs, y = self.signals[idx]
        self.start_playback(y, Fs)

    def play_audio_without_noise(self):
        """Play audio with noise reduction using spectral subtraction.
        Independent of NMF detection - uses a separate noise reduction algorithm.
        """
        self.stop_playback()
        idx = self.get_selected_index()
        if idx is None:
            return
        
        Fs, y = self.signals[idx]
        
        # Apply spectral subtraction noise reduction
        cleaned = self.reduce_noise_spectral(y, Fs)
        
        messagebox.showinfo("Playing", "Playing audio with noise reduction\nPress SPACEBAR to pause")
        self.start_playback(cleaned, Fs)
    
    def reduce_noise_spectral(self, y, Fs, noise_duration=1.5):
        """Reduce noise using balanced spectral subtraction with gating and post-processing."""
        nperseg = 2048
        hop_length = nperseg // 4
        
        # Compute STFT
        f, t, Zxx = signal.stft(y, fs=Fs, nperseg=nperseg, noverlap=nperseg-hop_length)
        
        # Estimate noise from first portion
        noise_frames = int(noise_duration * Fs / hop_length)
        noise_frames = min(noise_frames, max(2, Zxx.shape[1] // 3))
        
        # Average magnitude spectrum of noise
        noise_spectrum = np.mean(np.abs(Zxx[:, :noise_frames]), axis=1, keepdims=True)
        
        # Spectral subtraction with balanced parameters
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        # Slightly stronger subtraction factor to remove more noise
        alpha = 4.0
        cleaned_magnitude = magnitude - alpha * noise_spectrum
        cleaned_magnitude = np.maximum(cleaned_magnitude, 0.04 * magnitude)
        
        # Apply slightly stronger spectral gating
        noise_threshold = np.mean(noise_spectrum) * 2.5
        gate = magnitude > noise_threshold
        cleaned_magnitude = cleaned_magnitude * gate
        
        # Lighter median filtering for smoothing
        cleaned_magnitude = signal.medfilt(cleaned_magnitude, kernel_size=(3, 1))
        
        # Reconstruct with original phase for first pass
        Zxx_cleaned = cleaned_magnitude * np.exp(1j * phase)
        
        # Inverse STFT (first pass)
        _, cleaned = signal.istft(Zxx_cleaned, fs=Fs, nperseg=nperseg, noverlap=nperseg-hop_length)
        
        # Match original length
        cleaned = cleaned[:len(y)]
        
        # Second light spectral subtraction pass on cleaned signal
        try:
            f2, t2, Zxx2 = signal.stft(cleaned, fs=Fs, nperseg=nperseg, noverlap=nperseg-hop_length)
            mag2 = np.abs(Zxx2)
            phase2 = np.angle(Zxx2)
            alpha2 = 1.5
            cleaned_mag2 = mag2 - alpha2 * noise_spectrum
            cleaned_mag2 = np.maximum(cleaned_mag2, 0.1 * mag2)
            Zxx2_cleaned = cleaned_mag2 * np.exp(1j * phase2)
            _, cleaned2 = signal.istft(Zxx2_cleaned, fs=Fs, nperseg=nperseg, noverlap=nperseg-hop_length)
            cleaned = cleaned2[:len(y)]
        except Exception:
            pass
        
        # Apply gentle high-pass filter to remove only very low-frequency rumble
        try:
            sos = signal.butter(4, 50, btype='high', fs=Fs, output='sos')
            cleaned = signal.sosfilt(sos, cleaned)
        except Exception:
            pass
        
        # Normalize
        if np.max(np.abs(cleaned)) > 0:
            cleaned = cleaned / np.max(np.abs(cleaned))
        
        return cleaned
    
    
    def apply_wiener_filter(self, y, Fs):
        """Apply Wiener filtering for additional noise reduction."""
        # Estimate noise power from signal
        frame_len = 2048
        hop = frame_len // 4
        frames = np.array([y[i:i+frame_len] for i in range(0, len(y)-frame_len, hop)])
        
        # Estimate noise from quietest frames
        frame_power = np.mean(frames**2, axis=1)
        noise_power = np.min(frame_power) * 0.8
        
        # Apply Wiener filtering
        fft_frames = np.fft.rfft(frames, axis=1)
        power_spectrum = np.abs(fft_frames)**2
        
        # Wiener gain
        wiener_gain = np.maximum(power_spectrum - noise_power, 0) / np.maximum(power_spectrum, 1e-10)
        fft_frames_filtered = fft_frames * wiener_gain
        
        # Reconstruct
        filtered_frames = np.fft.irfft(fft_frames_filtered, axis=1)[:, :frame_len]
        
        # Overlap-add
        from scipy.signal import windows
        filtered = np.zeros(len(y))
        window = windows.hann(frame_len)
        for i, frame in enumerate(filtered_frames):
            start = i * hop
            end = start + frame_len
            if end <= len(y):
                filtered[start:end] += frame * window
        
        return filtered

    def detect_sounds_silently(self, idx):
        """Run sound detection without showing the selection window."""
        Fs, y = self.signals[idx]
        nperseg = 2048
        try:
            f, tt, Zxx = signal.stft(y, fs=Fs, nperseg=nperseg)
        except Exception as e:
            return
        
        V = np.abs(Zxx)
        n_components = min(6, max(2, V.shape[1] // 50))
        
        try:
            from sklearn.decomposition import NMF
        except Exception:
            return
        
        model = NMF(n_components=n_components, init='nndsvda', max_iter=500)
        try:
            W = model.fit_transform(V)
            H = model.components_
        except Exception:
            return
        
        detected = []
        for k in range(W.shape[1]):
            Vk = np.outer(W[:, k], H[k, :])
            Zk = Vk * np.exp(1j * np.angle(Zxx))
            try:
                _, xrec = signal.istft(Zk, fs=Fs, nperseg=nperseg)
            except Exception:
                continue
            xrec = xrec[: len(y)]
            
            denom = (np.sum(W[:, k]) + 1e-9)
            centroid = float(np.sum(W[:, k] * f) / denom)
            label = f"Component {k+1}: {centroid:.1f} Hz"
            detected.append({'frequency': centroid, 'signal': xrec, 'label': label})
        
        if detected:
            self.detected_sounds[idx] = detected

    def stop_playback(self):
        if self.play_stream is not None:
            try:
                self.play_stream.stop()
                self.play_stream.close()
            except Exception:
                pass
        self.play_stream = None
        self.play_idx = None
        self.play_pos = 0
        self.play_data = None
        self.is_paused = False

    def start_playback(self, y, Fs):
        """Begin streaming the provided waveform array `y` at sample rate `Fs`."""
        self.stop_playback()
        self.play_data = y
        self.play_pos = 0
        self.is_paused = False

        def callback(outdata, frames, time, status):
            if status:
                print(status)
            if self.play_data is None:
                raise sd.CallbackStop()
            start = self.play_pos
            end = start + frames
            data = self.play_data[start:end]
            if data.ndim == 1:
                data = data.reshape(-1, 1)
            if len(data) < frames:
                outdata[:len(data)] = data
                outdata[len(data):] = 0
                raise sd.CallbackStop()
            else:
                outdata[:] = data
            self.play_pos = end

        channels = 1 if y.ndim == 1 else y.shape[1]
        self.play_stream = sd.OutputStream(samplerate=Fs,
                                           channels=channels,
                                           callback=callback)
        self.play_stream.start()

    def toggle_pause(self, event=None):
        if self.play_stream is None:
            return
        if self.is_paused:
            try:
                self.play_stream.start()
            except Exception:
                pass
            self.is_paused = False
        else:
            try:
                self.play_stream.stop()
            except Exception:
                pass
            self.is_paused = True

    def create_pass_version(self, idx=None):
        """Make a duplicate of the selected signal."""
        if idx is None:
            idx = self.get_selected_index()
        if idx is None:
            return
        Fs, y = self.signals[idx]
        ycopy = y.copy()
        self.signals.append((Fs, ycopy))
        self.file_paths.append(self.file_paths[idx])
        base = os.path.basename(self.file_paths[idx])
        self.listbox.insert(tk.END, base + " (pass)")

    def add_noise(self):
        pass

    def play_noisy(self):
        pass

    def play_noise(self):
        pass

    def filter_signal(self):
        pass

    def play_filtered(self):
        pass

    def play_mix(self):
        pass

    def remove_selected(self):
        idx = self.get_selected_index()
        if idx is None:
            return
        del self.file_paths[idx]
        del self.signals[idx]
        if idx in self.detected_sounds:
            del self.detected_sounds[idx]
        self.listbox.delete(idx)

    # ================= SOUND DETECTION =================
    def detect_sounds(self):
        """Detect distinct sound components using STFT + NMF and reconstruct them.

        This produces multiple separated time-domain components which are stored
        in `self.detected_sounds[idx]` as a list of dicts with keys `label`,
        `frequency` (centroid) and `signal` (waveform).
        """
        idx = self.get_selected_index()
        if idx is None:
            return
        Fs, y = self.signals[idx]

        # compute STFT
        nperseg = 2048
        try:
            f, tt, Zxx = signal.stft(y, fs=Fs, nperseg=nperseg)
        except Exception as e:
            messagebox.showerror("Error", f"STFT failed: {e}")
            return

        V = np.abs(Zxx)

        # number of components to try (small number by default)
        n_components = min(6, max(2, V.shape[1] // 50))

        try:
            from sklearn.decomposition import NMF
        except Exception as e:
            messagebox.showerror("Error", f"scikit-learn required for sound separation: {e}")
            return

        # NMF expects non-negative matrix (freq x time)
        model = NMF(n_components=n_components, init='nndsvda', max_iter=500)
        try:
            W = model.fit_transform(V)
            H = model.components_
        except Exception as e:
            messagebox.showerror("Error", f"NMF failed: {e}")
            return

        detected = []
        for k in range(W.shape[1]):
            Vk = np.outer(W[:, k], H[k, :])
            # reapply original phase
            Zk = Vk * np.exp(1j * np.angle(Zxx))
            try:
                _, xrec = signal.istft(Zk, fs=Fs, nperseg=nperseg)
            except Exception:
                # if istft fails, skip component
                continue
            xrec = xrec[: len(y)]

            # frequency centroid for labeling
            denom = (np.sum(W[:, k]) + 1e-9)
            centroid = float(np.sum(W[:, k] * f) / denom)
            label = f"Component {k+1}: {centroid:.1f} Hz"
            detected.append({'frequency': centroid, 'signal': xrec, 'label': label})

        if not detected:
            messagebox.showinfo("Detect Sounds", "No components detected")
            return

        self.detected_sounds[idx] = detected

        # Show selection window to play components
        self.show_sound_selection_window(idx, detected, f"Detected {len(detected)} components")

    def show_sound_selection_window(self, idx, detected, result_text):
        """Show a window to select which detected sound(s) to isolate and play.
        Supports multiple selection via Ctrl+Click or Cmd+Click.
        """
        sel_window = tk.Toplevel(self.master)
        sel_window.title("Select Sound(s) to Play")
        sel_window.geometry("400x300")
        
        label = tk.Label(sel_window, text="Select one or more sounds (Ctrl/Cmd+Click for multiple):\n")
        label.pack()
        
        listbox = tk.Listbox(sel_window, height=10, selectmode=tk.MULTIPLE)
        listbox.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        for i, sound in enumerate(detected):
            listbox.insert(tk.END, sound['label'])
        
        def play_selected():
            sel = listbox.curselection()
            if not sel:
                messagebox.showwarning("Warning", "No sound(s) selected")
                return
            if len(sel) == 1:
                self.selected_sound_idx = sel[0]
                self.play_isolated_sound(idx, sel[0])
            else:
                self.play_multiple_sounds(idx, list(sel), detected)
            sel_window.destroy()
        
        btn = tk.Button(sel_window, text="Play Selected Sound(s)", command=play_selected)
        btn.pack(pady=5)

    def play_multiple_sounds(self, file_idx, sound_indices, detected):
        """Mix and play multiple detected sound components together."""
        Fs, _ = self.signals[file_idx]
        
        # Start with the first sound
        mixed = detected[sound_indices[0]]['signal'].copy()
        
        # Add remaining sounds
        for sound_idx in sound_indices[1:]:
            mixed = mixed + detected[sound_idx]['signal']
        
        # Normalize the mix
        if np.max(np.abs(mixed)) > 0:
            mixed = mixed / np.max(np.abs(mixed))
        
        sound_labels = ", ".join([detected[i]['label'] for i in sound_indices])
        messagebox.showinfo("Playing Sounds", f"Playing {len(sound_indices)} sounds mixed:\n{sound_labels}\nPress SPACEBAR to pause")
        self.start_playback(mixed, Fs)

    def play_isolated_sound(self, file_idx, sound_idx):
        """Play a detected component. If the component was reconstructed by
        NMF it will be available as `sound_info['signal']` and played directly.
        Otherwise fall back to a band-pass extraction as before."""
        if file_idx not in self.detected_sounds or sound_idx >= len(self.detected_sounds[file_idx]):
            messagebox.showwarning("Warning", "Invalid sound selection")
            return

        sound_info = self.detected_sounds[file_idx][sound_idx]

        # If we have a reconstructed time-domain signal, play it directly
        if 'signal' in sound_info and sound_info['signal'] is not None:
            isolated = sound_info['signal']
            Fs, _ = self.signals[file_idx]
            if np.max(np.abs(isolated)) > 0:
                isolated = isolated / np.max(np.abs(isolated))
            messagebox.showinfo("Playing Sound", f"Playing {sound_info.get('label','component')}\nPress SPACEBAR to pause")
            self.start_playback(isolated, Fs)
            return

        # Fallback: attempt band-pass around reported centroid
        Fs, y = self.signals[file_idx]
        center_freq = sound_info.get('frequency', None)
        if center_freq is None:
            messagebox.showwarning("Warning", "No frequency info available for selected sound")
            return

        bandwidth = max(10, center_freq * 0.2)
        low_freq = max(1, float(center_freq - bandwidth))
        high_freq = min(float(Fs/2 - 1), float(center_freq + bandwidth))

        try:
            wd = [low_freq / (Fs/2), high_freq / (Fs/2)]
            wd = [max(0.001, min(0.999, w)) for w in wd]
            sos = signal.butter(4, wd, btype='band', output='sos')
            isolated = signal.sosfilt(sos, y)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to filter: {e}")
            return

        if np.max(np.abs(isolated)) > 0:
            isolated = isolated / np.max(np.abs(isolated))

        messagebox.showinfo("Playing Sound", f"Playing approx. {center_freq:.1f} Hz\nPress SPACEBAR to pause")
        self.start_playback(isolated, Fs)

    def play_detected_sound(self):
        """Let user choose which detected sound to play."""
        idx = self.get_selected_index()
        if idx is None:
            return
        
        if idx not in self.detected_sounds or not self.detected_sounds[idx]:
            messagebox.showwarning("Warning", "No sounds detected yet. Click 'Detect Sounds' first.")
            return
        
        detected = self.detected_sounds[idx]
        self.show_sound_selection_window(idx, detected, "")


def main():
    root = tk.Tk()
    AudioProcessorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()