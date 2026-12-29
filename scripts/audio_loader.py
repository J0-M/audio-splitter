from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_audio(path: Path) -> tuple[np.ndarray, int] | tuple[None, None]:
    print(f"Carregando {path.name}")
    try:
        y, sr = librosa.load(path, sr=None, mono=False)
    except Exception as e:
        print(f"Erro ao carregar o áudio: {e}")
        return None, None
    print("Áudio carregado com sucesso!")
    return y, sr


def show_audio_info(y: np.ndarray, sr: int, path: Path) -> None:
    try:
        info = sf.info(str(path))
        fmt = f"{info.format} ({info.subtype})"
        bit_depth = info.subtype
    except Exception:
        fmt = path.suffix.upper().lstrip(".")
        bit_depth = "desconhecido"

    if y.ndim == 1:
        n_channels, n_samples = 1, y.shape[0]
    else:
        n_channels, n_samples = y.shape[0], y.shape[1]

    duration = n_samples / sr
    minutes, seconds = int(duration // 60), duration % 60
    channels_desc = {1: "mono", 2: "estéreo"}.get(n_channels, f"{n_channels} canais")

    print(" INFORMAÇÕES DO ÁUDIO")
    print("=" * 50)
    print(f"Arquivo: {path.name}")
    print(f"Formato: {fmt}")
    print(f"Sample rate: {sr} Hz")
    print(f"Canais: {n_channels} ({channels_desc})")
    print(f"Amostras: {n_samples:,}")
    print(f"Duração: {duration:.2f}s ({minutes}m {seconds:.0f}s)")
    print(f"Bit depth: {bit_depth}")
    print("=" * 50)