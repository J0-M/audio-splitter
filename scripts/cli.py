from pathlib import Path

from scripts.config import MUSIC_FOLD, SUPPORTED_EXTENSIONS

def list_musics() -> list[Path]:
    return sorted(
        f for f in MUSIC_FOLD.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

def choose_music(files: list[Path]) -> Path | None:
    if not files:
        print(f"Nenhum arquivo válido encontrado em {MUSIC_FOLD}. Faça upload novamente!")
        print(f"Extensões aceitas: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        return None

    print("\nMúsicas disponíveis:\n")
    for i, arq in enumerate(files, start=1):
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


def stems_exist(pasta: Path) -> bool:
    if not pasta.exists():
        return False
    expected = ["drums", "bass", "other", "vocals"]
    return all(
        (pasta / f"{s}.wav").exists() and (pasta / f"{s}.wav").stat().st_size > 0
        for s in expected
    )