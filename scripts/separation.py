import gc
from pathlib import Path

from audio_separator.separator import Separator

from scripts.config import MODEL_CACHE_DIR

def run_separator_on_file(
    input_path: Path,
    output_path: Path,
    model_filename: str,
    demucs_params: dict | None = None,
) -> list[Path]:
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


def find_output_by_keyword(outputs: list[Path], keyword: str) -> Path | None:
    kw = keyword.lower()
    for f in outputs:
        if kw in f.stem.lower():
            return f
    return None