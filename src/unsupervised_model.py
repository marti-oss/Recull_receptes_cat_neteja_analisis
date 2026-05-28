from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from config import (
    FIGURES_DIR,
    KMEANS_N_CLUSTERS,
    METRICS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN_2,
    TARGET_COLUMN_5,
    TEXT_COLUMN,
    UNSUPERVISED_SVD_COMPONENTS,
)


DIFFICULTY_ORDER = ["inexperts", "fàcil", "mitjana", "alta", "expert"]


def prepare_unsupervised_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepara les dades per als models no supervisats.

    Important:
    - No fem servir la variable objectiu per entrenar.
    - Només necessitem text_recepta per construir representacions textuals.
    """

    data = df.copy()

    data[TEXT_COLUMN] = data[TEXT_COLUMN].fillna("").astype(str)
    data = data[data[TEXT_COLUMN].str.len() > 0].reset_index(drop=True)

    return data


def build_tfidf_matrix(
    texts: pd.Series,
    max_features: int = 20000,
):
    """
    Converteix el text en una matriu TF-IDF.

    TF-IDF transforma cada recepta en un vector numèric segons la importància
    de les paraules i parelles de paraules.
    """

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )

    matrix = vectorizer.fit_transform(texts)

    return vectorizer, matrix


def reduce_dimensions_with_svd(tfidf_matrix, n_components: int):
    """
    Redueix la dimensionalitat de TF-IDF per fer clustering amb KMeans.

    TruncatedSVD és adequat per dades textuals disperses.
    """

    max_components = min(n_components, tfidf_matrix.shape[1] - 1)

    svd = TruncatedSVD(
        n_components=max_components,
        random_state=RANDOM_STATE,
    )

    reduced_matrix = svd.fit_transform(tfidf_matrix)

    explained_variance = svd.explained_variance_ratio_.sum()

    print(
        f"[unsupervised] SVD: {max_components} components, "
        f"variància explicada acumulada={explained_variance:.4f}"
    )

    return svd, reduced_matrix


def run_kmeans(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Executa KMeans sobre les receptes.

    Pipeline:
    text_recepta -> TF-IDF -> TruncatedSVD -> KMeans

    KMeans no utilitza `dificultat` per entrenar.
    """

    print("\n[unsupervised] Entrenant KMeans...")

    vectorizer, tfidf_matrix = build_tfidf_matrix(df[TEXT_COLUMN])

    svd, reduced_matrix = reduce_dimensions_with_svd(
        tfidf_matrix=tfidf_matrix,
        n_components=UNSUPERVISED_SVD_COMPONENTS,
    )

    kmeans = KMeans(
        n_clusters=KMEANS_N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init="auto",
    )

    clusters = kmeans.fit_predict(reduced_matrix)

    df_result = df.copy()
    df_result["cluster_kmeans"] = clusters

    sample_size = min(3000, len(df_result))

    silhouette = silhouette_score(
        reduced_matrix,
        clusters,
        sample_size=sample_size,
        random_state=RANDOM_STATE,
    )

    metrics = {
        "model": "KMeans",
        "n_clusters": KMEANS_N_CLUSTERS,
        "silhouette_score": silhouette,
    }

    if TARGET_COLUMN_5 in df_result.columns:
        metrics["ari_5_classes"] = adjusted_rand_score(
            df_result[TARGET_COLUMN_5],
            df_result["cluster_kmeans"],
        )
        metrics["nmi_5_classes"] = normalized_mutual_info_score(
            df_result[TARGET_COLUMN_5],
            df_result["cluster_kmeans"],
        )

    if TARGET_COLUMN_2 in df_result.columns:
        metrics["ari_2_classes"] = adjusted_rand_score(
            df_result[TARGET_COLUMN_2],
            df_result["cluster_kmeans"],
        )
        metrics["nmi_2_classes"] = normalized_mutual_info_score(
            df_result[TARGET_COLUMN_2],
            df_result["cluster_kmeans"],
        )

    print("[unsupervised] KMeans finalitzat.")
    print(f"[unsupervised] Silhouette score: {silhouette:.4f}")

    return df_result, metrics


def get_top_terms_per_cluster(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    cluster_column: str,
    top_n: int,
) -> pd.DataFrame:
    """
    Extreu les paraules més representatives de cada clúster.

    Es calcula la mitjana TF-IDF de les receptes de cada clúster.
    """

    feature_names = np.array(vectorizer.get_feature_names_out())
    rows = []

    for cluster_id in sorted(df[cluster_column].unique()):
        cluster_indices = df.index[df[cluster_column] == cluster_id].to_numpy()

        if len(cluster_indices) == 0:
            continue

        cluster_matrix = tfidf_matrix[cluster_indices]
        mean_tfidf = np.asarray(cluster_matrix.mean(axis=0)).ravel()

        top_indices = mean_tfidf.argsort()[::-1][:top_n]

        for rank, term_index in enumerate(top_indices, start=1):
            rows.append(
                {
                    "cluster": cluster_id,
                    "rank": rank,
                    "term": feature_names[term_index],
                    "mean_tfidf": mean_tfidf[term_index],
                }
            )

    return pd.DataFrame(rows)


def save_cluster_outputs(df_kmeans: pd.DataFrame, metrics: dict) -> None:
    """
    Desa resultats de KMeans:
    - mètriques
    - assignació de clústers
    - taules creuades amb dificultat
    - gràfics
    """

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = METRICS_DIR / "kmeans_metrics.csv"
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8")
    print("\n[unsupervised] Mètriques KMeans:")
    print(metrics_df)
    print(f"[unsupervised] Mètriques KMeans desades a: {metrics_path}")

    output_columns = [
        col
        for col in [
            "categoria",
            TARGET_COLUMN_5,
            TARGET_COLUMN_2,
            "cluster_kmeans",
        ]
        if col in df_kmeans.columns
    ]

    assignments_path = METRICS_DIR / "kmeans_assignments.csv"
    df_kmeans[output_columns].to_csv(assignments_path, index=False, encoding="utf-8")
    print("\n[unsupervised] Mostra assignacions KMeans:")
    print(df_kmeans[output_columns].head(10))
    print(f"[unsupervised] Assignacions KMeans desades a: {assignments_path}")

    cluster_sizes = df_kmeans["cluster_kmeans"].value_counts().sort_index()
    print("\n[unsupervised] Mida dels clústers KMeans:")
    print(cluster_sizes)

    plt.figure(figsize=(8, 5))
    cluster_sizes.plot(kind="bar")
    plt.title("Mida dels clústers - KMeans")
    plt.xlabel("Clúster")
    plt.ylabel("Nombre de receptes")
    plt.tight_layout()
    output_path = FIGURES_DIR / "kmeans_cluster_sizes.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[unsupervised] Gràfic desat a: {output_path}")

    if TARGET_COLUMN_5 in df_kmeans.columns:
        crosstab_5 = pd.crosstab(
            df_kmeans["cluster_kmeans"],
            df_kmeans[TARGET_COLUMN_5],
        ).reindex(columns=DIFFICULTY_ORDER, fill_value=0)

        crosstab_5_path = METRICS_DIR / "kmeans_crosstab_5_classes.csv"
        crosstab_5.to_csv(crosstab_5_path, encoding="utf-8")
        print("\n[unsupervised] Crosstab KMeans - dificultat 5 classes:")
        print(crosstab_5)
        print(f"[unsupervised] Crosstab 5 classes desada a: {crosstab_5_path}")

    if TARGET_COLUMN_2 in df_kmeans.columns:
        crosstab_2 = pd.crosstab(
            df_kmeans["cluster_kmeans"],
            df_kmeans[TARGET_COLUMN_2],
        )

        crosstab_2_path = METRICS_DIR / "kmeans_crosstab_2_classes.csv"
        crosstab_2.to_csv(crosstab_2_path, encoding="utf-8")
        print("\n[unsupervised] Crosstab KMeans - dificultat binària:")
        print(crosstab_2)
        print(f"[unsupervised] Crosstab 2 classes desada a: {crosstab_2_path}")

    save_kmeans_correlation_matrix(df_kmeans)


def save_kmeans_correlation_matrix(df_kmeans: pd.DataFrame) -> None:
    numeric_columns = [
        column
        for column in df_kmeans.select_dtypes(include="number").columns
        if column != "id"
    ]

    if "cluster_kmeans" not in numeric_columns or len(numeric_columns) < 2:
        print("[unsupervised] No hi ha prou variables numèriques per fer la correlació.")
        return

    correlation_matrix = df_kmeans[numeric_columns].corr()

    correlation_path = METRICS_DIR / "kmeans_correlation_matrix.csv"
    correlation_matrix.to_csv(correlation_path, encoding="utf-8")

    print("\n[unsupervised] Matriu de correlació KMeans:")
    print(correlation_matrix)
    print(f"[unsupervised] Matriu de correlació desada a: {correlation_path}")

    figure_size = max(8, min(14, len(correlation_matrix.columns) * 0.8))
    fig, ax = plt.subplots(figsize=(figure_size, figure_size))
    image = ax.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(correlation_matrix.columns)))
    ax.set_yticks(range(len(correlation_matrix.index)))
    ax.set_xticklabels(correlation_matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(correlation_matrix.index)
    ax.set_title("Matriu de correlació - KMeans")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    output_path = FIGURES_DIR / "kmeans_correlation_matrix.png"
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"[unsupervised] Gràfic de correlació desat a: {output_path}")


def run_unsupervised_analysis(df: pd.DataFrame) -> None:
    """
    Executa l'anàlisi no supervisada completa.

    Model:
    1. KMeans per clustering de receptes.

    El model no utilitza la variable objectiu per entrenar.
    """

    print("\n========== MODELS NO SUPERVISATS ==========")

    data = prepare_unsupervised_data(df)

    print(f"[unsupervised] Mostres utilitzades: {len(data)}")

    df_kmeans, kmeans_metrics = run_kmeans(data)
    save_cluster_outputs(
        df_kmeans=df_kmeans,
        metrics=kmeans_metrics,
    )

    print("\n[unsupervised] Anàlisi no supervisada finalitzada.")
