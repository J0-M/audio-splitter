from pathlib import Path

DEMUCS_SR = 44100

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