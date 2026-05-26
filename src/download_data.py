from pathlib import Path

import requests

from config import DATASET_URL, RAW_CSV_PATH


def download_dataset(
    url: str = DATASET_URL,
    output_path: Path = RAW_CSV_PATH,
    overwrite: bool = False,
) -> Path:
    """
    Descarrega el dataset des de Zenodo i retorna la ruta local del fitxer.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not overwrite:
        print(f"[download] El fitxer ja existeix: {output_path}")
        return output_path

    print("[download] Descarregant dataset...")
    print(f"[download] URL: {url}")

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    with open(output_path, "wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file.write(chunk)

    print(f"[download] Dataset desat a: {output_path}")

    return output_path