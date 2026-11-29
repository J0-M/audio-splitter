from pathlib import Path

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
    
def main() -> None:
    files = list_musics()
    musicChoose = choose_music(files)
    
    if musicChoose is None:
        return

    tamanho_mb = musicChoose.stat().st_size / (1024 * 1024)
    print("\nMúsica selecionada com sucesso!")
    print(f"Nome: {musicChoose.name}")
    print(f"Tamanho: {tamanho_mb:.2f} MB")
    
if __name__ == "__main__":
    main()