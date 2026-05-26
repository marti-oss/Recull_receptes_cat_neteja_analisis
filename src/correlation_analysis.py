from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2_contingency

from config import (
    CATEGORICAL_FEATURES,
    FIGURES_DIR,
    METRICS_DIR,
    NUMERIC_FEATURES,
    TARGET_COLUMN_2,
    TARGET_COLUMN_5,
)


def eta_squared(df: pd.DataFrame, numeric_column: str, target_column: str) -> float:
    """
    Mesura l'associació entre una variable numèrica i una variable categòrica.

    Valors propers a 0 indiquen poca associació.
    Valors més alts indiquen més dependència.
    """

    data = df[[numeric_column, target_column]].dropna().copy()
    data[numeric_column] = pd.to_numeric(data[numeric_column], errors="coerce")
    data = data.dropna()

    if data.empty:
        return 0.0

    overall_mean = data[numeric_column].mean()

    ss_between = 0.0
    for _, group in data.groupby(target_column):
        ss_between += len(group) * (group[numeric_column].mean() - overall_mean) ** 2

    ss_total = ((data[numeric_column] - overall_mean) ** 2).sum()

    if ss_total == 0:
        return 0.0

    return float(ss_between / ss_total)


def cramers_v(df: pd.DataFrame, categorical_column: str, target_column: str) -> float:
    """
    Mesura l'associació entre dues variables categòriques.
    """

    data = df[[categorical_column, target_column]].copy()
    data[categorical_column] = data[categorical_column].fillna("desconegut").astype(str)
    data[target_column] = data[target_column].fillna("desconegut").astype(str)

    contingency_table = pd.crosstab(data[categorical_column], data[target_column])

    if contingency_table.empty:
        return 0.0

    chi2 = chi2_contingency(contingency_table)[0]
    n = contingency_table.to_numpy().sum()

    if n == 0:
        return 0.0

    rows, cols = contingency_table.shape

    denominator = n * (min(rows - 1, cols - 1))

    if denominator == 0:
        return 0.0

    return float((chi2 / denominator) ** 0.5)


def dependency_level(score: float) -> str:
    if score >= 0.50:
        return "alta"
    if score >= 0.20:
        return "mitjana"
    if score >= 0.10:
        return "baixa"
    return "molt baixa"


def analyze_dependencies(
    df: pd.DataFrame,
    target_column: str,
    output_name: str,
) -> pd.DataFrame:
    """
    Calcula associacions entre atributs i variable objectiu.
    """

    rows = []

    for column in NUMERIC_FEATURES:
        if column in df.columns:
            score = eta_squared(df, column, target_column)
            rows.append(
                {
                    "feature": column,
                    "type": "numeric",
                    "method": "eta_squared",
                    "score": score,
                    "dependency_level": dependency_level(score),
                }
            )

    for column in CATEGORICAL_FEATURES:
        if column in df.columns:
            score = cramers_v(df, column, target_column)
            rows.append(
                {
                    "feature": column,
                    "type": "categorical",
                    "method": "cramers_v",
                    "score": score,
                    "dependency_level": dependency_level(score),
                }
            )

    results = pd.DataFrame(rows)
    results = results.sort_values("score", ascending=False)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = METRICS_DIR / f"dependencies_{output_name}.csv"
    results.to_csv(output_path, index=False, encoding="utf-8")

    print(f"[correlation] Resultats desats a: {output_path}")

    return results


def plot_dependencies(results: pd.DataFrame, output_name: str) -> Path:
    """
    Desa un gràfic amb les variables més associades amb la variable objectiu.
    """

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = FIGURES_DIR / f"dependencies_{output_name}.png"

    top = results.head(15).sort_values("score", ascending=True)

    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"], top["score"])
    plt.title(f"Associació amb la variable objectiu - {output_name}")
    plt.xlabel("Score d'associació")
    plt.ylabel("Variable")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"[correlation] Gràfic desat a: {output_path}")

    return output_path


def run_dependency_analysis(df: pd.DataFrame) -> None:
    """
    Executa l'estudi d'associacions per als dos problemes:
    - 5 classes
    - 2 classes
    """

    print("\n========== ESTUDI D'ASSOCIACIONS ==========")

    print("\n[correlation] Variable objectiu: dificultat, 5 classes")
    results_5 = analyze_dependencies(
        df=df,
        target_column=TARGET_COLUMN_5,
        output_name="5_classes",
    )
    print(results_5.head(15))
    plot_dependencies(results_5, "5_classes")

    print("\n[correlation] Variable objectiu: dificultat_binaria, 2 classes")
    results_2 = analyze_dependencies(
        df=df,
        target_column=TARGET_COLUMN_2,
        output_name="2_classes",
    )
    print(results_2.head(15))
    plot_dependencies(results_2, "2_classes")

    print("\n[correlation] Estudi d'associacions finalitzat.")