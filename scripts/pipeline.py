from pathlib import Path

from scripts.config import (
    VOCAL_INSTRUMENTAL_MODEL,
    BASS_SPECIALIST_MODEL,
    DEMUCS_MODEL,
    DEMUCS_PARAMS_QUALITY,
    DEMUCS_SR,
)
from scripts.separation import run_separator_on_file, find_output_by_keyword
from scripts.utils import safe_unlink, sum_audio_files


def isolate_vocals(audio_path: Path, output_path: Path) -> tuple[Path | None, Path | None]:
    print("Etapa 1 - Isolando vocais com MDX-Net")
    outputs = run_separator_on_file(audio_path, output_path, VOCAL_INSTRUMENTAL_MODEL)
    vocals = find_output_by_keyword(outputs, "vocal")
    instrumental = find_output_by_keyword(outputs, "instrumental")
    return vocals, instrumental


def split_instrumental(instrumental_path: Path, output_path: Path) -> list[Path]:
    print("Etapa 2 - Separando instrumentos com Demucs")
    return run_separator_on_file(
        instrumental_path, output_path, DEMUCS_MODEL, DEMUCS_PARAMS_QUALITY
    )


def stage_recover_bass_from_other(output_path: Path) -> bool:
    other_file = output_path / "other.wav"
    bass_file = output_path / "bass.wav"

    if not other_file.exists() or not bass_file.exists():
        print("'other.wav' ou 'bass.wav' ausentes. Pulando.")
        return False

    print("\nRecuperando baixo residual do 'other'...")
    try:
        outputs = run_separator_on_file(other_file, output_path, BASS_SPECIALIST_MODEL)
    except Exception as e:
        print(f"Falha: {e}. Mantendo stems originais.")
        return False

    residual = find_output_by_keyword(outputs, "bass")
    cleaned = (
        find_output_by_keyword(outputs, "other")
        or find_output_by_keyword(outputs, "instrumental")
    )

    if not residual or not residual.exists():
        print("  -> Nenhum baixo residual gerado.")
        return False

    if not sum_audio_files(bass_file, residual, bass_file, DEMUCS_SR):
        return False
    print("  -> Baixo residual somado ao 'bass.wav'.")

    if cleaned and cleaned.exists():
        safe_unlink(other_file)
        cleaned.replace(other_file)
        print("  -> 'other.wav' limpo.")

    safe_unlink(residual)
    return True


def pipeline_exec(path: Path, output_path: Path) -> bool:
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        vocals, instrumental = isolate_vocals(path, output_path)
    except Exception as e:
        print(f"Falha na Etapa 1: {e}")
        return False

    if not vocals or not vocals.exists():
        print("Vocal da Etapa 1 não encontrado. Abortando.")
        return False

    if not instrumental or not instrumental.exists():
        print("Instrumental da Etapa 1 não encontrado. Abortando.")
        return False

    vocal_backup = output_path / "_vocals_stage1.wav"
    vocals.replace(vocal_backup)

    try:
        split_instrumental(instrumental, output_path)
    except Exception as e:
        print(f"Falha na Etapa 2: {e}")
        if vocal_backup.exists():
            vocal_backup.replace(output_path / "vocals.wav")
        return False

    safe_unlink(output_path / "vocals.wav")
    vocal_backup.replace(output_path / "vocals.wav")

    safe_unlink(instrumental)

    print("\nProcessamento concluído.")
    return True