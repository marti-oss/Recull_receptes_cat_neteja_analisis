from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, TruncatedSVD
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
    N_TOP_WORDS,
    NMF_N_TOPICS,
    RANDOM_STATE,
    TARGET_COLUMN_2,
    TARGET_COLUMN_5,
    TEXT_COLUMN,
    UNSUPERVISED_SVD_COMPONENTS,
)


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
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False, encoding="utf-8")
    print(f"[unsupervised] Mètriques KMeans desades a: {metrics_path}")

    output_columns = [
        col
        for col in [
            "id",
            "recepta",
            "categoria",
            TARGET_COLUMN_5,
            TARGET_COLUMN_2,
            "cluster_kmeans",
        ]
        if col in df_kmeans.columns
    ]

    assignments_path = METRICS_DIR / "kmeans_assignments.csv"
    df_kmeans[output_columns].to_csv(assignments_path, index=False, encoding="utf-8")
    print(f"[unsupervised] Assignacions KMeans desades a: {assignments_path}")

    cluster_sizes = df_kmeans["cluster_kmeans"].value_counts().sort_index()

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
        )

        crosstab_5_path = METRICS_DIR / "kmeans_crosstab_5_classes.csv"
        crosstab_5.to_csv(crosstab_5_path, encoding="utf-8")
        print(f"[unsupervised] Crosstab 5 classes desada a: {crosstab_5_path}")

        normalized_5 = pd.crosstab(
            df_kmeans["cluster_kmeans"],
            df_kmeans[TARGET_COLUMN_5],
            normalize="index",
        )

        plt.figure(figsize=(9, 5))
        normalized_5.plot(kind="bar", stacked=True)
        plt.title("Distribució de dificultat per clúster - KMeans")
        plt.xlabel("Clúster")
        plt.ylabel("Proporció")
        plt.tight_layout()
        output_path = FIGURES_DIR / "kmeans_difficulty_distribution_5_classes.png"
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"[unsupervised] Gràfic desat a: {output_path}")

    if TARGET_COLUMN_2 in df_kmeans.columns:
        crosstab_2 = pd.crosstab(
            df_kmeans["cluster_kmeans"],
            df_kmeans[TARGET_COLUMN_2],
        )

        crosstab_2_path = METRICS_DIR / "kmeans_crosstab_2_classes.csv"
        crosstab_2.to_csv(crosstab_2_path, encoding="utf-8")
        print(f"[unsupervised] Crosstab 2 classes desada a: {crosstab_2_path}")

        normalized_2 = pd.crosstab(
            df_kmeans["cluster_kmeans"],
            df_kmeans[TARGET_COLUMN_2],
            normalize="index",
        )

        plt.figure(figsize=(8, 5))
        normalized_2.plot(kind="bar", stacked=True)
        plt.title("Distribució binària de dificultat per clúster - KMeans")
        plt.xlabel("Clúster")
        plt.ylabel("Proporció")
        plt.tight_layout()
        output_path = FIGURES_DIR / "kmeans_difficulty_distribution_2_classes.png"
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"[unsupervised] Gràfic desat a: {output_path}")


def run_nmf(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Executa NMF per descobrir temes latents en les receptes.

    Pipeline:
    text_recepta -> TF-IDF -> NMF -> topic dominant

    NMF no utilitza `dificultat` per entrenar.
    """

    print("\n[unsupervised] Entrenant NMF...")

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )

    tfidf_matrix = vectorizer.fit_transform(df[TEXT_COLUMN])

    nmf = NMF(
        n_components=NMF_N_TOPICS,
        init="nndsvda",
        random_state=RANDOM_STATE,
        max_iter=500,
    )

    topic_matrix = nmf.fit_transform(tfidf_matrix)
    dominant_topics = topic_matrix.argmax(axis=1)

    df_result = df.copy()
    df_result["topic_nmf"] = dominant_topics

    feature_names = np.array(vectorizer.get_feature_names_out())

    topic_rows = []

    for topic_id, topic_weights in enumerate(nmf.components_):
        top_indices = topic_weights.argsort()[::-1][:N_TOP_WORDS]

        for rank, term_index in enumerate(top_indices, start=1):
            topic_rows.append(
                {
                    "topic": topic_id,
                    "rank": rank,
                    "term": feature_names[term_index],
                    "weight": topic_weights[term_index],
                }
            )

    topics_df = pd.DataFrame(topic_rows)

    metrics = {
        "model": "NMF",
        "n_topics": NMF_N_TOPICS,
        "reconstruction_error": nmf.reconstruction_err_,
    }

    if TARGET_COLUMN_5 in df_result.columns:
        metrics["ari_5_classes"] = adjusted_rand_score(
            df_result[TARGET_COLUMN_5],
            df_result["topic_nmf"],
        )
        metrics["nmi_5_classes"] = normalized_mutual_info_score(
            df_result[TARGET_COLUMN_5],
            df_result["topic_nmf"],
        )

    if TARGET_COLUMN_2 in df_result.columns:
        metrics["ari_2_classes"] = adjusted_rand_score(
            df_result[TARGET_COLUMN_2],
            df_result["topic_nmf"],
        )
        metrics["nmi_2_classes"] = normalized_mutual_info_score(
            df_result[TARGET_COLUMN_2],
            df_result["topic_nmf"],
        )

    print("[unsupervised] NMF finalitzat.")
    print(f"[unsupervised] Reconstruction error: {nmf.reconstruction_err_:.4f}")

    return df_result, topics_df, metrics


def save_nmf_outputs(
    df_nmf: pd.DataFrame,
    topics_df: pd.DataFrame,
    metrics: dict,
) -> None:
    """
    Desa resultats de NMF:
    - mètriques
    - assignació de tema dominant
    - termes principals de cada tema
    - taules creuades amb dificultat i categoria
    - gràfics
    """

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = METRICS_DIR / "nmf_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False, encoding="utf-8")
    print(f"[unsupervised] Mètriques NMF desades a: {metrics_path}")

    topics_path = METRICS_DIR / "nmf_topics_terms.csv"
    topics_df.to_csv(topics_path, index=False, encoding="utf-8")
    print(f"[unsupervised] Termes NMF desats a: {topics_path}")

    output_columns = [
        col
        for col in [
            "id",
            "recepta",
            "categoria",
            TARGET_COLUMN_5,
            TARGET_COLUMN_2,
            "topic_nmf",
        ]
        if col in df_nmf.columns
    ]

    assignments_path = METRICS_DIR / "nmf_assignments.csv"
    df_nmf[output_columns].to_csv(assignments_path, index=False, encoding="utf-8")
    print(f"[unsupervised] Assignacions NMF desades a: {assignments_path}")

    topic_sizes = df_nmf["topic_nmf"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    topic_sizes.plot(kind="bar")
    plt.title("Mida dels temes - NMF")
    plt.xlabel("Tema")
    plt.ylabel("Nombre de receptes")
    plt.tight_layout()
    output_path = FIGURES_DIR / "nmf_topic_sizes.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[unsupervised] Gràfic desat a: {output_path}")

    if TARGET_COLUMN_5 in df_nmf.columns:
        crosstab_5 = pd.crosstab(
            df_nmf["topic_nmf"],
            df_nmf[TARGET_COLUMN_5],
        )

        crosstab_5_path = METRICS_DIR / "nmf_crosstab_5_classes.csv"
        crosstab_5.to_csv(crosstab_5_path, encoding="utf-8")
        print(f"[unsupervised] Crosstab NMF 5 classes desada a: {crosstab_5_path}")

        normalized_5 = pd.crosstab(
            df_nmf["topic_nmf"],
            df_nmf[TARGET_COLUMN_5],
            normalize="index",
        )

        plt.figure(figsize=(9, 5))
        normalized_5.plot(kind="bar", stacked=True)
        plt.title("Distribució de dificultat per tema - NMF")
        plt.xlabel("Tema")
        plt.ylabel("Proporció")
        plt.tight_layout()
        output_path = FIGURES_DIR / "nmf_difficulty_distribution_5_classes.png"
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"[unsupervised] Gràfic desat a: {output_path}")

    if TARGET_COLUMN_2 in df_nmf.columns:
        crosstab_2 = pd.crosstab(
            df_nmf["topic_nmf"],
            df_nmf[TARGET_COLUMN_2],
        )

        crosstab_2_path = METRICS_DIR / "nmf_crosstab_2_classes.csv"
        crosstab_2.to_csv(crosstab_2_path, encoding="utf-8")
        print(f"[unsupervised] Crosstab NMF 2 classes desada a: {crosstab_2_path}")

        normalized_2 = pd.crosstab(
            df_nmf["topic_nmf"],
            df_nmf[TARGET_COLUMN_2],
            normalize="index",
        )

        plt.figure(figsize=(8, 5))
        normalized_2.plot(kind="bar", stacked=True)
        plt.title("Distribució binària de dificultat per tema - NMF")
        plt.xlabel("Tema")
        plt.ylabel("Proporció")
        plt.tight_layout()
        output_path = FIGURES_DIR / "nmf_difficulty_distribution_2_classes.png"
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"[unsupervised] Gràfic desat a: {output_path}")

    if "categoria" in df_nmf.columns:
        crosstab_category = pd.crosstab(
            df_nmf["topic_nmf"],
            df_nmf["categoria"],
        )

        crosstab_category_path = METRICS_DIR / "nmf_crosstab_categoria.csv"
        crosstab_category.to_csv(crosstab_category_path, encoding="utf-8")
        print(f"[unsupervised] Crosstab NMF categoria desada a: {crosstab_category_path}")


def save_unsupervised_summary(
    kmeans_metrics: dict,
    nmf_metrics: dict,
) -> None:
    """
    Desa un resum comparatiu dels models no supervisats.
    """

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame([kmeans_metrics, nmf_metrics])
    output_path = METRICS_DIR / "unsupervised_summary.csv"

    summary.to_csv(output_path, index=False, encoding="utf-8")

    print(f"[unsupervised] Resum no supervisat desat a: {output_path}")


def run_unsupervised_analysis(df: pd.DataFrame) -> None:
    """
    Executa l'anàlisi no supervisada completa.

    Models:
    1. KMeans per clustering de receptes.
    2. NMF per extracció de temes latents.

    Cap dels dos models utilitza la variable objectiu per entrenar.
    """

    print("\n========== MODELS NO SUPERVISATS ==========")

    data = prepare_unsupervised_data(df)

    print(f"[unsupervised] Mostres utilitzades: {len(data)}")

    df_kmeans, kmeans_metrics = run_kmeans(data)
    save_cluster_outputs(
        df_kmeans=df_kmeans,
        metrics=kmeans_metrics,
    )

    df_nmf, topics_df, nmf_metrics = run_nmf(data)
    save_nmf_outputs(
        df_nmf=df_nmf,
        topics_df=topics_df,
        metrics=nmf_metrics,
    )

    save_unsupervised_summary(
        kmeans_metrics=kmeans_metrics,
        nmf_metrics=nmf_metrics,
    )

    print("\n[unsupervised] Anàlisi no supervisada finalitzada.")