from pathlib import Path
import tkinter as tk
from tkinter import ttk
import vlc
import gc

import static_ffmpeg
static_ffmpeg.add_paths()

from audio_separator.separator import Separator
from demucs_onnx import separate, separate_stem # separate() separa tudo em um unico processo, separe_stem() processa acada stem separadamente, mitigando picos de RAM

from scipy.signal import butter, sosfilt

import librosa
import soundfile as sf
import numpy as np

from datetime import datetime

DEMUCS_SR = 44100 # demucs refatora o sr para 44.1 KHz durante o processamento. para evitar bugs com o sr original das musicas, melhor manter fixo

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}

MUSIC_FOLD = Path("musics")
MUSIC_FOLD.mkdir(parents=True, exist_ok=True)

STEMS_FOLD = Path("stems")
STEMS_FOLD.mkdir(exist_ok=True)

MODEL_CACHE_DIR = Path(".model_cache")
MODEL_CACHE_DIR.mkdir(exist_ok=True)

VOCAL_INSTRUMENTAL_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"
BASS_SPECIALIST_MODEL = "kuielab_a_bass.onnx"
DEMUCS_MODEL = "htdemucs.yaml"
DEMUCS_PARAMS_QUALITY = {"shifts": 2, "overlap": 0.5}

def list_musics() -> list[Path]: # retorna uma lista com as musicas disponiveis dentro da pasta
    
    files = sorted(
        f for f in MUSIC_FOLD.iterdir() # itera sobre a pasta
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
        
    duration = n_samples / sr
    minutes, seconds = int(duration // 60), duration % 60
    channels_desc = {1: "mono", 2: "estéreo"}.get(n_channels, f"{n_channels} canais")

    print(" INFORMAÇÕES DO ÁUDIO")
    print("=" * 50)
    print(f"Arquivo: {path.name}")
    print(f"Formato: {format}")
    print(f"Sample rate: {sr} Hz")
    print(f"Canais: {n_channels} ({channels_desc})")
    print(f"Amostras: {n_samples:,}")
    print(f"Duração: {duration:.2f}s ({minutes}m {seconds:.0f}s)")
    print(f"Bit depth: {bit_depth}")
    print("=" * 50)

class AudioPlayer:
    #Player baseado em libVLC.
    #- Play/Pause nativos
    #- Seek preciso via player.set_time(ms)
    #- Fechar a janela encerra o áudio imediatamente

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

"""def separate_stems_onnx(path: Path, output_path: Path) -> dict[str, np.ndarray] | None: # separa o audio em 4 faixas
    print(f"\nSeparando stems de {path.name}") # Na primeira execução, os modelos serão baixados automaticamente (~1.26GB)
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        stems = separate(
            input=str(path),
            model="htdemucs", # htdemucs_ft é o padrão
            providers="auto", # seleciona melhor opção (CPU, CUDA, outros...) automaticamente
            cache_dir=str(MODEL_CACHE_DIR),
            verbose=True,
        )
    except Exception as e:
        print(f"Erro na separação: {e}")
        return None
    
    if not stems:
        print("Nenhum stem foi gerado.")
        return False

    for name, audio in stems.items():
        stem_path = output_path / f"{name}.wav"
        sf.write(stem_path, audio.T, DEMUCS_SR)
        print(f"  - Stem '{name}' salvo em: {stem_path}")

    print("Separação concluída!")
    return True"""

def _run_separator_on_file(input_path: Path, output_path: Path, model_filename: str, demucs_params: dict | None = None,) -> list[Path]: # evoca separador sobre um arquivo
    sep_kwargs = {
        "output_dir": str(output_path),
        "output_format": "WAV",
        "model_file_dir": str(MODEL_CACHE_DIR),
    }
    
    if demucs_params:
        sep_kwargs["demucs_params"] = demucs_params

    separator = Separator(**sep_kwargs)
    
    try:
        separator.load_model(model_filename=model_filename)
        raw_outputs = separator.separate(str(input_path))
        
        resolved: list[Path] = []
        
        for f in raw_outputs:
            p = Path(f)
            if not p.exists() and not p.is_absolute():
                candidate = output_path / p.name
                if candidate.exists():
                    p = candidate
            resolved.append(p)
            
        return resolved

    finally:
        del separator
        gc.collect()

def _find_output_by_keyword(outputs: list[Path], keyword: str) -> Path | None: # acha arquivo pelo nome
    kw = keyword.lower()
    for f in outputs:
        if kw in f.stem.lower():
            return f
    return None

def _safe_unlink(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"Erro: não foi possível remover '{path}': {e}")

def _sum_audio_files(base_file: Path, add_file: Path, output_file: Path, sr: int) -> bool: # soma dois WAVs com mesmo número de amostras, evitando clipping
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

def stems_exist(pasta: Path) -> bool: #Verifica se todos os 4 stems esperados já estao salvos em disco
    if not pasta.exists():
        return False
    
    expected = ["drums", "bass", "other", "vocals"]
    
    return all(
        (pasta / f"{s}.wav").exists() and (pasta / f"{s}.wav").stat().st_size > 0
        for s in expected
    )

def list_stems(fold: Path) -> list[Path]:
    if not fold.exists():
        print(f"Pasta de stems '{fold}' não encontrada.")
        return []
    
    return sorted(fold.glob("*.wav"))

def choose_stem(stems: list[Path]) -> Path | None:
    if not stems:
        print("Nenhum stem disponível.")
        return None

    print("\nStems disponíveis:\n")
    for i, arq in enumerate(stems, start=1):
        print(f"  [{i}] {arq.stem}") 
    print("  [0] Voltar")

    while True:
        number = input("\nEscolha o número do stem: ").strip()
        if number == "0":
            return None
        
        if number.isdigit():
            idx = int(number)
            if 1 <= idx <= len(stems):
                return stems[idx - 1]
            
        print(f"Opção inválida. Digite entre 0 e {len(stems)}.")
    
def apply_filters(output_path: Path) -> None:
    filtros = {
        "other.wav": ("highpass", 100, 12),
        "bass.wav": ("lowpass", 280, 12),   # ajuste conforme o timbre do baixo
        "vocals.wav": ("highpass", 90, 12),
    }
    
    for filename, (tipo, cutoff, order) in filtros.items():
        fpath = output_path / filename
        if not fpath.exists():
            continue

        data, sr = sf.read(fpath, always_2d=True)
        nyq = 0.5 * sr
        normalized_cutoff = cutoff / nyq

        if tipo == "highpass":
            sos = butter(order, normalized_cutoff, btype="highpass", output="sos")
        else:
            sos = butter(order, normalized_cutoff, btype="lowpass", output="sos")

        filtered = np.zeros_like(data)
        for ch in range(data.shape[1]):
            filtered[:, ch] = sosfilt(sos, data[:, ch])

        sf.write(fpath, filtered, sr)
        print(f"  -> '{filename}': {tipo} @ {cutoff} Hz ({order} dB/oct)")

    print("[Filtros] Concluído.")

def isolate_vocals(audio_path: Path, output_path: Path) -> tuple[Path | None, Path | None]: #etapa 1: isola vocais
    print("Etapa 1 - Isolando vocais com MDX-Net")
    
    outputs = _run_separator_on_file(audio_path, output_path, VOCAL_INSTRUMENTAL_MODEL)
    vocals = _find_output_by_keyword(outputs, "vocal")
    instrumental = _find_output_by_keyword(outputs, "instrumental")
    
    return vocals, instrumental

def split_instrumental(instrumental_path: Path, output_path: Path) -> list[Path]: # etapa 2: Demucs separa o instrumental em drums/bass/other
    print("Etapa 2 - Separando instrumentos com Demucs")
    
    return _run_separator_on_file(instrumental_path, output_path, DEMUCS_MODEL, DEMUCS_PARAMS_QUALITY)

def stage_recover_bass_from_other(output_path: Path) -> bool: # recupera baixo residual de 'other' e soma ao 'bass'
    other_file = output_path / "other.wav"
    bass_file  = output_path / "bass.wav"

    if not other_file.exists() or not bass_file.exists():
        print("'other.wav' ou 'bass.wav' ausentes. Pulando.")
        return False

    print("\nRecuperando baixo residual do 'other'...")
    try:
        outputs = _run_separator_on_file(other_file, output_path, BASS_SPECIALIST_MODEL)
    except Exception as e:
        print(f"Falha: {e}. Mantendo stems originais.")
        return False

    residual = _find_output_by_keyword(outputs, "bass")
    cleaned  = (
        _find_output_by_keyword(outputs, "other")
        or _find_output_by_keyword(outputs, "instrumental")
    )

    if not residual or not residual.exists():
        print("  -> Nenhum baixo residual gerado.")
        return False

    if not _sum_audio_files(bass_file, residual, bass_file, DEMUCS_SR):
        return False
    print("  -> Baixo residual somado ao 'bass.wav'.")

    if cleaned and cleaned.exists():
        _safe_unlink(other_file)
        cleaned.replace(other_file)
        print("  -> 'other.wav' limpo.")

    _safe_unlink(residual)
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
    
    _safe_unlink(output_path / "vocals.wav")
    vocal_backup.replace(output_path / "vocals.wav")

    _safe_unlink(instrumental)

    print("\nProcessamento concluído.")
    return True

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
        #ask_to_play(y, sr, title=music_choosen.name)
        print("")
    
if __name__ == "__main__":
    startTime = datetime.now()
    main()
    endTime = datetime.now()
    
    print("Tempo de execução = ", endTime - startTime)
    