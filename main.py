from pathlib import Path
import tkinter as tk
from tkinter import ttk
import vlc

import librosa
import soundfile as sf
import numpy as np

MUSIC_FOLD = Path("musics")
SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}

def list_musics(fold: Path = MUSIC_FOLD) -> list[Path]: # retorna uma lista com as musicas disponiveis dentro da pasta
    if not fold.exists():
        fold.mkdir(parents=True, exist_ok=True) # cria pasta caso nao exista
        print(f"Pasta {fold} criada!")
        
        return []
    
    files = sorted(
        f for f in fold.iterdir() # itera sobre a pasta
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS # checa se é um arquivo das extensões suportadas
    )
    
    return files
    
def choose_music(files: list[Path]) -> Path|None: # mostra menu de musicas disponiveis
    if not files:
        print(f"Nenhum arquivo válido encontrado em {MUSIC_FOLD}. Faça Upload dos Arquivos Novamente!")
        print(f"Extensões aceitas: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        return None
    
    print("\nMúsicas Disponíveis:\n")
    
    for i, arq in enumerate(files, start=1): # printa o nome dos arquivos
        print(f"  [{i}] {arq.name}")
    print("  [0] Sair")
    
    while True:
        number = input("\nEscolha o número da música: ").strip()

        if number == "0":
            print("Saindo...")
            return None

        if number.isdigit():
            idx = int(number)
            if 1 <= idx <= len(files):
                return files[idx - 1]

        print(f"Opção inválida. Digite um número entre 0 e {len(files)}.")

def load_audio(path: Path) -> tuple[np.ndarray, int] | tuple[None, None]: # carrega audio na memoria com librosa e retorna y (audio), sr (sampleRating)
    print(f"Carregando {path.name}")
    
    try:
        y, sr = librosa.load(path, sr=None, mono=False) # sr=None preserva sr original do audio, mono=False preserva os canais
    except Exception as e:
        print(f"Erro ao carrgar o audio: {e}")
        return None, None

    print("Áudio Carregado com sucesso!")
    return y, sr

def show_audio_info(y: np.ndarray, sr: int, path: Path) -> None:
    try:
        info = sf.info(str(path))
        format = f"{info.format} ({info.subtype})"
        bit_depth = info.subtype
    except Exception:
        format = path.suffix.upper().lstrip(".") # m4a e similares não são suportados pelo libsndfile
        bit_depth = "desconhecido"
        
    if y.ndim == 1:
        n_channels, n_samples = 1, y.shape[0]
    else:
        n_channels, n_samples = y.shape[0], y.shape[1] #normaliza shapes
        
    duracao = n_samples / sr
    minutos, segundos = int(duracao // 60), duracao % 60
    canais_desc = {1: "mono", 2: "estéreo"}.get(n_channels, f"{n_channels} canais")

    print(" INFORMAÇÕES DO ÁUDIO")
    print("=" * 50)
    print(f"Arquivo: {path.name}")
    print(f"Formato: {format}")
    print(f"Sample rate: {sr} Hz")
    print(f"Canais: {n_channels} ({canais_desc})")
    print(f"Amostras: {n_samples:,}")
    print(f"Duração: {duracao:.2f}s ({minutos}m {segundos:.0f}s)")
    print(f"Bit depth: {bit_depth}")
    print("=" * 50)
    
class AudioPlayer:
    """
    Player baseado em libVLC.
    - Play/Pause nativos
    - Seek preciso via player.set_time(ms)
    - Fechar a janela encerra o áudio imediatamente
    """

    def __init__(self, y: np.ndarray, sr: int, title: str = "Player"):
        import tempfile, soundfile as sf
        self._tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = self._tmp.name

        data = y if y.ndim == 1 else y.T
        sf.write(tmp_path, data, sr)

        self._instance = vlc.Instance("--no-video", "--quiet")
        self._player = self._instance.media_player_new()
        self._player.set_media(self._instance.media_new(tmp_path))

        self.duration_ms = self._player.get_length() or 0
        if self.duration_ms <= 0:
            # Fallback: calcula a partir do áudio em memória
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
            self.btn.config(text="▶  Play")
        else:
            self._player.play()
            self._is_playing = True
            self.btn.config(text="❚❚  Pause")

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
        import os
        try:
            os.unlink(self._tmp.name)
        except OSError:
            pass
        self.root.destroy()

    def show(self) -> None:
        self.root.mainloop()

def ask_to_play(y: np.ndarray, sr: int, title: str = "Player") -> None:
    resp = input("\nDeseja reproduzir o áudio? [s/N]: ").strip().lower()
    
    if resp in ("s", "sim", "y", "yes"):
        AudioPlayer(y, sr, title=title).show()

def main() -> None:
    files = list_musics()
    musicChoose = choose_music(files)
    
    if musicChoose is None:
        return

    tamanho_mb = musicChoose.stat().st_size / (1024 * 1024)
    print("\nMúsica selecionada com sucesso!")
    print(f"Nome: {musicChoose.name}")
    print(f"Tamanho: {tamanho_mb:.2f} MB")
    
    y, sr = load_audio(musicChoose)
    if y is None:
        return

    show_audio_info(y, sr, musicChoose)
    ask_to_play(y, sr, title=musicChoose.name)
    
if __name__ == "__main__":
    main()
    
