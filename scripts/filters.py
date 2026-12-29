from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt


def apply_filters(output_path: Path) -> None:
    filtros = {
        "other.wav":  ("highpass", 100, 12),
        "bass.wav":   ("lowpass",  280, 12),
        "vocals.wav": ("highpass",  90, 12),
    }

    print("\nAplicando filtros...")
    for filename, (tipo, cutoff, order) in filtros.items():
        fpath = output_path / filename
        if not fpath.exists():
            continue

        data, sr = sf.read(fpath, always_2d=True)
        nyq = 0.5 * sr
        btype = "highpass" if tipo == "highpass" else "lowpass"
        sos = butter(order, cutoff / nyq, btype=btype, output="sos")

        filtered = np.zeros_like(data)
        for ch in range(data.shape[1]):
            filtered[:, ch] = sosfilt(sos, data[:, ch])

        sf.write(fpath, filtered, sr)
        print(f"  -> '{filename}': {tipo} @ {cutoff} Hz ({order} dB/oct)")

    print("Filtros aplicados..")