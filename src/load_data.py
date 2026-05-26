from pathlib import Path

import pandas as pd


def load_csv(path: Path) -> pd.DataFrame:
    """
    Carrega un fitxer CSV provant diversos separadors i encodings.

    Això fa que el codi sigui més robust si el CSV ve separat per comes,
    punt i coma, tabuladors, etc.
    """

    if not path.exists():
        raise FileNotFoundError(f"No s'ha trobat el fitxer: {path}")

    encodings = ["utf-8-sig", "utf-8", "latin1"]
    separators = [",", ";", "\t", "|"]

    last_error = None

    for encoding in encodings:
        for separator in separators:
            try:
                df = pd.read_csv(path, encoding=encoding, sep=separator)

                # Si només detecta una columna, probablement el separador no és correcte
                if df.shape[1] > 1:
                    print(f"[load] CSV carregat amb encoding='{encoding}' i sep='{separator}'")
                    return df

            except Exception as error:
                last_error = error

    raise RuntimeError(
        f"No s'ha pogut carregar el CSV correctament. Últim error: {last_error}"
    )


def inspect_dataframe(df: pd.DataFrame) -> None:
    """
    Mostra informació bàsica del dataset.
    """

    print("\n[inspect] Dimensions del dataset:")
    print(f"Files: {df.shape[0]}")
    print(f"Columnes: {df.shape[1]}")

    print("\n[inspect] Columnes:")
    for column in df.columns:
        print(f"- {column}")

    print("\n[inspect] Primeres 5 files:")
    print(df.head())

    print("\n[inspect] Tipus de dades:")
    print(df.dtypes)

    print("\n[inspect] Valors nuls per columna:")
    print(df.isnull().sum())