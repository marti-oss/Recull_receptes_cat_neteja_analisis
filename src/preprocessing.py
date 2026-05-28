import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OrdinalEncoder


TARGET_COLUMN = "dificultat"
KNN_NEIGHBORS = 5

TEXT_COLUMNS = [
    "categoria",
    "recepta",
    "dificultat",
    "estacio",
    "tipus_plat",
    "ingredients",
    "utensilis",
    "elaboracio",
    "url",
]

NUMERIC_COLUMNS = ["id", "temps_preparacio", "racions"]
TEXT_IMPUTATION_EXCLUDE_COLUMNS = [TARGET_COLUMN, "url"]
NO_INFORMAT_VALUE = "no_informat"
TEXT_NO_INFORMAT_COLUMNS = ["tipus_plat", "ingredients", "utensilis"]
TEXT_NO_INFORMAT_VALUES = {
    "tipus_plat": NO_INFORMAT_VALUE,
    "ingredients": NO_INFORMAT_VALUE,
    "utensilis": NO_INFORMAT_VALUE,
}
NUMERIC_IMPUTATION_EXCLUDE_COLUMNS = ["id"]


def clean_text(value) -> str:
    if pd.isna(value):
        return ""

    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    return text


def normalize_text_for_model(value) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-zà-ÿ0-9\s]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_target(value) -> str:
    text = clean_text(value).lower()

    replacements = {
        "facil": "fàcil",
        "fácil": "fàcil",
        "mitja": "mitjana",
        "mitjà": "mitjana",
        "normal": "mitjana",
        "dificil": "difícil",
        "difícil": "difícil",
    }

    return replacements.get(text, text)


def normalize_missing_values(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()

    for column in columns:
        if column in df.columns:
            empty_mask = df[column].astype("string").str.match(r"^\s*$", na=False)
            df.loc[empty_mask, column] = np.nan

    return df


def fill_no_informat_text_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()

    for column in columns:
        if column in df.columns:
            fill_value = TEXT_NO_INFORMAT_VALUES.get(column, NO_INFORMAT_VALUE)
            df[column] = df[column].fillna(fill_value)

    return df


def impute_numeric_with_knn(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    available_columns = [column for column in columns if column in df.columns]
    imputation_columns = [
        column
        for column in available_columns
        if column not in NUMERIC_IMPUTATION_EXCLUDE_COLUMNS
        and df[column].isna().any()
        and df[column].notna().any()
    ]

    if not imputation_columns:
        return df

    n_neighbors = min(KNN_NEIGHBORS, len(df))
    imputer = KNNImputer(n_neighbors=n_neighbors)
    df[imputation_columns] = imputer.fit_transform(df[imputation_columns])

    return df


def impute_text_with_knn(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    available_columns = [
        column
        for column in columns
        if column in df.columns and column not in TEXT_IMPUTATION_EXCLUDE_COLUMNS
        and column not in TEXT_NO_INFORMAT_COLUMNS
    ]

    if not available_columns:
        return df

    df = normalize_missing_values(df, available_columns)
    missing_mask = df[available_columns].isna()
    imputation_columns = [
        column
        for column in available_columns
        if missing_mask[column].any() and df[column].notna().any()
    ]

    if not imputation_columns:
        return df

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=np.nan,
    )
    encoded_values = encoder.fit_transform(df[imputation_columns])

    n_neighbors = min(KNN_NEIGHBORS, len(df))
    imputer = KNNImputer(n_neighbors=n_neighbors)
    imputed_values = imputer.fit_transform(encoded_values)

    for column_index, column in enumerate(imputation_columns):
        categories_count = len(encoder.categories_[column_index])
        imputed_values[:, column_index] = np.clip(
            np.rint(imputed_values[:, column_index]),
            0,
            categories_count - 1,
        )

    decoded_values = encoder.inverse_transform(imputed_values)
    decoded_df = pd.DataFrame(
        decoded_values,
        columns=imputation_columns,
        index=df.index,
    )

    for column in imputation_columns:
        df.loc[missing_mask[column], column] = decoded_df.loc[missing_mask[column], column]

    return df


def map_binary_difficulty(value: str) -> str:
    """
    Agrupa la dificultat en dues classes:

    baixa:
        - inexperts
        - fàcil

    no_baixa:
        - mitjana
        - alta
        - expert
    """

    value = normalize_target(value)

    if value in ["inexperts", "fàcil"]:
        return "baixa"

    if value in ["mitjana", "alta", "expert"]:
        return "no_baixa"

    return ""


def count_words(value) -> int:
    text = clean_text(value)
    if not text:
        return 0

    return len(text.split())


def estimate_ingredients_count(value) -> int:
    """
    Estimació simple del nombre d'ingredients.

    Moltes receptes separen ingredients amb comes, salts de línia,
    punts i coma o guions.
    """

    text = clean_text(value)

    if not text:
        return 0

    parts = re.split(r"[,;\n\r•\-]+", text)
    parts = [part.strip() for part in parts if len(part.strip()) > 1]

    if len(parts) <= 1:
        return max(1, len(text.split()) // 4)

    return len(parts)


def estimate_steps_count(value) -> int:
    """
    Estimació simple del nombre de passos de l'elaboració.
    """

    text = clean_text(value)

    if not text:
        return 0

    parts = re.split(r"[.!?]+|\n|\r", text)
    parts = [part.strip() for part in parts if len(part.strip()) > 10]

    return max(1, len(parts))


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Afegeix variables derivades que poden ajudar a predir la dificultat.
    """

    df = df.copy()

    df["num_paraules_recepta"] = df["recepta"].apply(count_words)
    df["num_paraules_ingredients"] = df["ingredients"].apply(count_words)
    df["num_paraules_elaboracio"] = df["elaboracio"].apply(count_words)

    df["num_caracters_elaboracio"] = df["elaboracio"].apply(lambda x: len(clean_text(x)))

    df["num_ingredients_estimats"] = df["ingredients"].apply(estimate_ingredients_count)
    df["num_passos_estimats"] = df["elaboracio"].apply(estimate_steps_count)

    return df


def preprocess_data(
    df: pd.DataFrame,
    min_target_count: int = 10,
) -> pd.DataFrame:
    print("[preprocessing] Iniciant neteja de dades...")

    df = df.copy()

    rows_before = len(df)
    df = df.dropna(how="all")
    print(f"[preprocessing] Files buides eliminades: {rows_before - len(df)}")

    rows_before = len(df)
    df = df.drop_duplicates()
    print(f"[preprocessing] Duplicats exactes eliminats: {rows_before - len(df)}")

    df = normalize_missing_values(df, TEXT_COLUMNS)
    df = fill_no_informat_text_columns(df, TEXT_NO_INFORMAT_COLUMNS)

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = impute_text_with_knn(df, TEXT_COLUMNS)
    df = impute_numeric_with_knn(df, NUMERIC_COLUMNS)

    for column in TEXT_COLUMNS:
        if column in df.columns:
            df[column] = df[column].apply(clean_text)

    rows_before = len(df)
    df = df[
        (df["recepta"].str.len() > 0)
        & (df["elaboracio"].str.len() > 0)
        & (df["ingredients"].str.len() > 0)
    ]
    print(
        "[preprocessing] Files sense recepta, ingredients o elaboració eliminades: "
        f"{rows_before - len(df)}"
    )

    rows_before = len(df)
    df = df[df[TARGET_COLUMN].str.len() > 0]
    print(
        "[preprocessing] Files sense dificultat eliminades: "
        f"{rows_before - len(df)}"
    )

    df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(normalize_target)

    print("\n[preprocessing] Distribució inicial de la variable objectiu 5 classes:")
    print(df[TARGET_COLUMN].value_counts())

    target_counts = df[TARGET_COLUMN].value_counts()
    valid_classes = target_counts[target_counts >= min_target_count].index

    rows_before = len(df)
    df = df[df[TARGET_COLUMN].isin(valid_classes)]
    print(
        f"\n[preprocessing] Files eliminades per classes amb menys de "
        f"{min_target_count} mostres: {rows_before - len(df)}"
    )

    print("\n[preprocessing] Distribució final de la variable objectiu 5 classes:")
    print(df[TARGET_COLUMN].value_counts())

    df["dificultat_binaria"] = df[TARGET_COLUMN].apply(map_binary_difficulty)

    rows_before = len(df)
    df = df[df["dificultat_binaria"].str.len() > 0]
    print(
        "\n[preprocessing] Files eliminades sense dificultat binària vàlida: "
        f"{rows_before - len(df)}"
    )

    print("\n[preprocessing] Distribució de la variable objectiu 2 classes:")
    print(df["dificultat_binaria"].value_counts())

    for column in ["categoria", "estacio", "tipus_plat"]:
        if column in df.columns:
            df[column] = df[column].replace("", "desconegut")

    text_model_columns = [
        "categoria",
        "estacio",
        "tipus_plat",
        "ingredients",
        "utensilis",
        "elaboracio",
    ]
    available_text_model_columns = [
        column for column in text_model_columns if column in df.columns
    ]

    df["text_recepta"] = (
        df[available_text_model_columns]
        .fillna("")
        .agg(" ".join, axis=1)
    )

    df["text_recepta"] = df["text_recepta"].apply(normalize_text_for_model)

    rows_before = len(df)
    df = df[df["text_recepta"].str.len() > 30]
    print(
        "[preprocessing] Files amb text_recepta massa curt eliminades: "
        f"{rows_before - len(df)}"
    )

    df = add_engineered_features(df)

    if "id" in df.columns:
        df = df.sort_values("id").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    print("\n[preprocessing] Neteja finalitzada.")
    print(
        f"[preprocessing] Dimensions finals: "
        f"{df.shape[0]} files x {df.shape[1]} columnes"
    )

    return df


def save_processed_data(df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"[preprocessing] Dataset processat desat a: {output_path}")

    return output_path
