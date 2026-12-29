from pathlib import Path

import numpy as np
import soundfile as sf


def safe_unlink(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"Erro: não foi possível remover '{path}': {e}")


def sum_audio_files(base_file: Path, add_file: Path, output_file: Path, sr: int) -> bool: # soma WAVs com mesmo número de amostras, evitando clipping
    try:
        base, _ = sf.read(base_file, always_2d=True)
        add, _ = sf.read(add_file, always_2d=True)
    except Exception as e:
        print(f"Erro ao ler arquivos para soma: {e}")
        return False

    if base.shape[0] != add.shape[0]:
        print(f"  -> Tamanhos diferentes ({add.shape[0]} vs {base.shape[0]}).")
        return False

    combined = base + add
    peak = float(np.max(np.abs(combined)))
    if peak > 1.0:
        combined = combined / peak * 0.99

    sf.write(output_file, combined, sr)
    return True