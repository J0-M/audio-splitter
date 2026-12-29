import static_ffmpeg
static_ffmpeg.add_paths()

from datetime import datetime

import soundfile as sf

from scripts.audio_loader import load_audio, show_audio_info
from scripts.cli import list_musics, choose_music, list_stems, choose_stem, stems_exist
from scripts.config import STEMS_FOLD
from scripts.filters import apply_filters
from scripts.pipeline import pipeline_exec, stage_recover_bass_from_other
from scripts.player import AudioPlayer


def main() -> None:
    files = list_musics()
    music_choosen = choose_music(files)

    if music_choosen is None:
        return

    size_mb = music_choosen.stat().st_size / (1024 * 1024)
    print("\nMúsica selecionada com sucesso!")
    print(f"Nome: {music_choosen.name}")
    print(f"Tamanho: {size_mb:.2f} MB")

    y, sr = load_audio(music_choosen)
    if y is None:
        return

    show_audio_info(y, sr, music_choosen)

    resp = input("\nDeseja separar os stems desta música? [s/N]: ").strip().lower()

    if resp in ("s", "sim", "y"):
        output_path = STEMS_FOLD / music_choosen.stem

        if stems_exist(output_path):
            print(f"\nStems já existem em '{output_path}'.")
            resp_reproc = input("Reprocessar (sobrescreve os arquivos)? [s/N]: ").strip().lower()
            reprocess = resp_reproc in ("s", "sim", "y")
        else:
            reprocess = True

        if reprocess:
            success = pipeline_exec(music_choosen, output_path)
            if not success:
                print("Falha na separação")
                return

            # Pós-processamentos só na primeira vez (são destrutivos em disco)
            stage_recover_bass_from_other(output_path)
            apply_filters(output_path)
        else:
            print("Usando stems existentes.")

        available_stems = list_stems(output_path)
        stem_choosen = choose_stem(available_stems)

        if stem_choosen is not None:
            print(f"\nCarregando stem '{stem_choosen.stem}'...")
            audio_stem, sr_stem = sf.read(stem_choosen, always_2d=True)
            AudioPlayer(audio_stem.T, sr_stem, title=stem_choosen.stem).show()
        else:
            print("Nenhum stem selecionado.")
    else:
        print("")


if __name__ == "__main__":
    startTime = datetime.now()
    main()
    endTime = datetime.now()

    print("Tempo de execução = ", endTime - startTime)