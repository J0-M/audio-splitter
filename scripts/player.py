"""Player baseado em libVLC com janela Tkinter."""
import os
import tempfile

import soundfile as sf
import tkinter as tk
from tkinter import ttk
import vlc
import numpy as np


class AudioPlayer:

    def __init__(self, y: np.ndarray, sr: int, title: str = "Player"):
        self._tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = self._tmp.name

        data = y if y.ndim == 1 else y.T
        sf.write(tmp_path, data, sr)

        self._instance = vlc.Instance("--no-video", "--quiet")
        self._player = self._instance.media_player_new()
        self._player.set_media(self._instance.media_new(tmp_path))

        self.duration_ms = self._player.get_length() or 0
        if self.duration_ms <= 0:
            n_samples = y.shape[-1] if y.ndim > 1 else y.shape[0]
            self.duration_ms = int((n_samples / sr) * 1000)

        self._ignore_slider = False
        self._timer_id = None
        self._is_playing = False

        self._build_ui(title)

    def _build_ui(self, title: str) -> None:
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry("420x150")
        self.root.resizable(False, False)

        self.time_label = tk.Label(
            self.root, text="0:00 / " + self._format_time(self.duration_ms / 1000),
            font=("Arial", 13),
        )
        self.time_label.pack(pady=(18, 6))

        self.slider = ttk.Scale(
            self.root, from_=0.0, to=self.duration_ms / 1000.0,
            value=0.0, orient="horizontal",
        )
        self.slider.pack(fill="x", padx=20, pady=5)
        self.slider.bind("<ButtonRelease-1>", self._on_slider_release)

        self.btn = tk.Button(
            self.root, text="▶  Play", width=10, font=("Arial", 11),
            command=self._on_toggle,
        )
        self.btn.pack(pady=10)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._schedule_tick()

    @staticmethod
    def _format_time(seconds: float) -> str:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m}:{s:02d}"

    def _on_toggle(self) -> None:
        if self._player.is_playing():
            self._player.pause()
            self._is_playing = False
            self.btn.config(text="Play")
        else:
            self._player.play()
            self._is_playing = True
            self.btn.config(text="Pause")

    def _on_slider_release(self, _event) -> None:
        if self._ignore_slider:
            return
        target_ms = int(float(self.slider.get()) * 1000)
        self._player.set_time(target_ms)

    def _schedule_tick(self) -> None:
        self._tick()
        self._timer_id = self.root.after(200, self._schedule_tick)

    def _tick(self) -> None:
        if not self._player.is_playing():
            return

        cur_ms = self._player.get_time()
        if cur_ms < 0:
            return

        cur_time = cur_ms / 1000.0
        self._ignore_slider = True
        self.slider.set(cur_time)
        self._ignore_slider = False

        self.time_label.config(
            text=f"{self._format_time(cur_time)} / {self._format_time(self.duration_ms / 1000)}"
        )

    def _on_close(self) -> None:
        self._player.stop()
        self._player.release()
        self._instance.release()
        if self._timer_id is not None:
            self.root.after_cancel(self._timer_id)
        try:
            os.unlink(self._tmp.name)
        except OSError:
            pass
        self.root.destroy()

    def show(self) -> None:
        self.root.mainloop()


def ask_to_play(y: np.ndarray, sr: int, title: str = "Player") -> None:
    resp = input("\nDeseja reproduzir o áudio? (s/N): ").strip().lower()
    if resp in ("s", "sim", "y", "yes"):
        AudioPlayer(y, sr, title=title).show()