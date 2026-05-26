from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import FIGURES_DIR


def plot_target_distribution(df: pd.DataFrame, target_column: str = "dificultat") -> Path:
    """
    Crea un gràfic de barres amb la distribució de la variable objectiu.
    """

    counts = df[target_column].value_counts()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = FIGURES_DIR / "distribucio_dificultat.png"

    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar")
    plt.title("Distribució de la dificultat de les receptes")
    plt.xlabel("Dificultat")
    plt.ylabel("Nombre de receptes")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"[eda] Gràfic desat a: {output_path}")

    return output_path


def plot_category_distribution(df: pd.DataFrame, top_n: int = 15) -> Path:
    """
    Crea un gràfic amb les categories més freqüents.
    """

    counts = df["categoria"].value_counts().head(top_n)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = FIGURES_DIR / "top_categories.png"

    plt.figure(figsize=(10, 6))
    counts.plot(kind="bar")
    plt.title(f"Top {top_n} categories de receptes")
    plt.xlabel("Categoria")
    plt.ylabel("Nombre de receptes")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"[eda] Gràfic desat a: {output_path}")

    return output_path


def plot_preparation_time_by_difficulty(df: pd.DataFrame) -> Path:
    """
    Crea un boxplot del temps de preparació segons la dificultat.
    """

    data = df[["dificultat", "temps_preparacio"]].dropna()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = FIGURES_DIR / "temps_per_dificultat.png"

    plt.figure(figsize=(9, 5))
    data.boxplot(column="temps_preparacio", by="dificultat")
    plt.title("Temps de preparació segons dificultat")
    plt.suptitle("")
    plt.xlabel("Dificultat")
    plt.ylabel("Temps de preparació")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"[eda] Gràfic desat a: {output_path}")

    return output_path


def run_eda(df: pd.DataFrame) -> None:
    """
    Executa l'anàlisi exploratòria principal.
    """

    print("\n========== EDA ==========")

    print("\n[eda] Distribució de la variable objectiu:")
    print(df["dificultat"].value_counts())

    print("\n[eda] Percentatge de cada classe:")
    print((df["dificultat"].value_counts(normalize=True) * 100).round(2))

    print("\n[eda] Categories principals:")
    print(df["categoria"].value_counts().head(10))

    print("\n[eda] Temps de preparació:")
    print(df["temps_preparacio"].describe())

    plot_target_distribution(df)
    plot_category_distribution(df)
    plot_preparation_time_by_difficulty(df)

    print("\n[eda] EDA finalitzada.")