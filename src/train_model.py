from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from config import (
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN_2,
    TARGET_COLUMN_5,
    TEST_SIZE,
    TEXT_COLUMN,
)


EXCLUDED_FEATURE_COLUMNS = {
    "id",
    "url",
    "recepta",
    "receta",
    "num_paraules_recepta",
    TARGET_COLUMN_5,
    TARGET_COLUMN_2,
}

TEXT_SOURCE_COLUMNS = {
    "categoria",
    "estacio",
    "tipus_plat",
    "ingredients",
    "utensilis",
    "elaboracio",
}


def get_available_features(
    df: pd.DataFrame,
    target_column: str,
) -> tuple[list[str], list[str], list[str]]:
    excluded_columns = EXCLUDED_FEATURE_COLUMNS | {target_column}
    candidate_columns = [
        column
        for column in df.columns
        if column not in excluded_columns
    ]

    numeric_features = [
        column
        for column in candidate_columns
        if column != TEXT_COLUMN and pd.api.types.is_numeric_dtype(df[column])
    ]

    categorical_features = [
        column
        for column in candidate_columns
        if column not in numeric_features
        and column != TEXT_COLUMN
        and column not in TEXT_SOURCE_COLUMNS
    ]

    feature_columns = []

    if TEXT_COLUMN in candidate_columns:
        feature_columns.append(TEXT_COLUMN)

    feature_columns.extend(numeric_features)
    feature_columns.extend(categorical_features)

    return feature_columns, numeric_features, categorical_features


def split_data(df: pd.DataFrame, target_column: str):
    feature_columns, numeric_features, categorical_features = get_available_features(
        df=df,
        target_column=target_column,
    )

    data = df[feature_columns + [target_column]].copy()
    data = data.dropna(subset=[target_column])

    data[TEXT_COLUMN] = data[TEXT_COLUMN].fillna("")
    data = data[data[TEXT_COLUMN].str.len() > 0]
    data = data[data[target_column].astype(str).str.len() > 0]

    X = data[feature_columns]
    y = data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\n[model] Dades separades:")
    print(f"[model] Target: {target_column}")
    print(f"[model] Train: {len(X_train)} mostres ({(1 - TEST_SIZE) * 100:.0f}%)")
    print(f"[model] Test:  {len(X_test)} mostres ({TEST_SIZE * 100:.0f}%)")

    print("\n[model] Distribució y_train:")
    print(y_train.value_counts())

    print("\n[model] Percentatge y_train:")
    print((y_train.value_counts(normalize=True) * 100).round(2))

    print("\n[model] Distribució y_test:")
    print(y_test.value_counts())

    print("\n[model] Percentatge y_test:")
    print((y_test.value_counts(normalize=True) * 100).round(2))

    return X_train, X_test, y_train, y_test, numeric_features, categorical_features


def build_sparse_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    transformers = []

    transformers.append(
        (
            "text",
            TfidfVectorizer(
                max_features=30000,
                ngram_range=(1, 2),
                min_df=2,
            ),
            TEXT_COLUMN,
        )
    )

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", KNNImputer(n_neighbors=5)),
                ("scaler", StandardScaler()),
            ]
        )

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            )
        )

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="desconegut")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=10,
                    ),
                ),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            )
        )

    return ColumnTransformer(transformers=transformers)


def train_linear_svc(X_train, y_train, numeric_features, categorical_features):
    preprocessor = build_sparse_preprocessor(numeric_features, categorical_features)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LinearSVC(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    max_iter=5000,
                ),
            ),
        ]
    )

    print("\n[model] Entrenant LinearSVC amb text + atributs...")
    model.fit(X_train, y_train)
    print("[model] Entrenament finalitzat.")

    return model


def get_ordered_labels(y_test, target_column: str) -> list[str]:
    existing_labels = set(y_test.unique())

    if target_column == TARGET_COLUMN_5:
        desired_order = ["inexperts", "fàcil", "mitjana", "alta", "expert"]
    elif target_column == TARGET_COLUMN_2:
        desired_order = ["baixa", "no_baixa"]
    else:
        desired_order = sorted(existing_labels)

    return [label for label in desired_order if label in existing_labels]


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    print(f"\n========== RESULTATS: {model_name} ==========")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"F1 macro:    {f1_macro:.4f}")
    print(f"F1 weighted: {f1_weighted:.4f}")

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0,
    )

    print("\nClassification report:")
    print(report)

    return {
        "model_name": model_name,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "classification_report": report,
        "y_pred": y_pred,
    }


def save_classification_report(report: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(report)

    print(f"[model] Informe desat a: {output_path}")

    return output_path


def save_confusion_matrix(
    y_test,
    y_pred,
    target_column: str,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = get_ordered_labels(y_test, target_column)

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=labels,
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels,
    )

    display.plot(
        ax=ax,
        values_format="d",
        xticks_rotation=45,
    )

    ax.set_title(f"Matriu de confusió - {target_column}")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"[model] Matriu de confusió desada a: {output_path}")

    return output_path


def save_model(model, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)

    print(f"[model] Model desat a: {output_path}")

    return output_path


def save_model_comparison(results: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for result in results:
        rows.append(
            {
                "model_name": result["model_name"],
                "accuracy": result["accuracy"],
                "f1_macro": result["f1_macro"],
                "f1_weighted": result["f1_weighted"],
            }
        )

    comparison_df = pd.DataFrame(rows)
    comparison_df = comparison_df.sort_values(
        by="f1_macro",
        ascending=False,
    )

    comparison_df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"[model] Comparació de models desada a: {output_path}")

    return output_path


def plot_model_comparison(results: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for result in results:
        rows.append(
            {
                "model_name": result["model_name"],
                "accuracy": result["accuracy"],
                "f1_macro": result["f1_macro"],
                "f1_weighted": result["f1_weighted"],
            }
        )

    comparison_df = pd.DataFrame(rows)
    comparison_df = comparison_df.sort_values(
        by="f1_macro",
        ascending=True,
    )
    plot_df = comparison_df.set_index("model_name")[
        ["accuracy", "f1_macro", "f1_weighted"]
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df.plot(kind="barh", ax=ax)
    ax.set_title("Comparació dels models supervisats")
    ax.set_xlabel("Score")
    ax.set_ylabel("Model")
    ax.set_xlim(0, 1)
    ax.legend(title="Mètrica")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"[model] Gràfic de comparació de models desat a: {output_path}")

    return output_path


def run_training_for_target(
    df: pd.DataFrame,
    target_column: str,
    output_name: str,
) -> None:
    print(f"\n========== TRAINING: {output_name} ==========")

    X_train, X_test, y_train, y_test, numeric_features, categorical_features = split_data(
        df=df,
        target_column=target_column,
    )

    model_name = "LinearSVC text + features"
    model = train_linear_svc(
        X_train,
        y_train,
        numeric_features,
        categorical_features,
    )
    result = evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        model_name=model_name,
    )
    results = [result]

    print("\n========== MODEL SUPERVISAT ==========")
    print(f"[model] Target: {target_column}")
    print(f"[model] Model: {model_name}")
    print(f"[model] Accuracy:    {result['accuracy']:.4f}")
    print(f"[model] F1 macro:    {result['f1_macro']:.4f}")
    print(f"[model] F1 weighted: {result['f1_weighted']:.4f}")

    save_classification_report(
        report=result["classification_report"],
        output_path=METRICS_DIR / f"classification_report_linear_svc_{output_name}.txt",
    )

    save_confusion_matrix(
        y_test=y_test,
        y_pred=result["y_pred"],
        target_column=target_column,
        output_path=FIGURES_DIR / f"confusion_matrix_linear_svc_{output_name}.png",
    )

    save_model(
        model=model,
        output_path=MODELS_DIR / f"linear_svc_difficulty_classifier_{output_name}.joblib",
    )

    save_model_comparison(
        results=results,
        output_path=METRICS_DIR / f"model_comparison_{output_name}.csv",
    )

    plot_model_comparison(
        results=results,
        output_path=FIGURES_DIR / f"model_comparison_{output_name}.png",
    )

    print("\n[model] Comparació resumida:")

    for result in sorted(results, key=lambda item: item["f1_macro"], reverse=True):
        print(
            f"{result['model_name']} -> "
            f"accuracy={result['accuracy']:.4f}, "
            f"f1_macro={result['f1_macro']:.4f}, "
            f"f1_weighted={result['f1_weighted']:.4f}"
        )

    print(f"\n[model] Training finalitzat per {output_name}.")


def run_training(df: pd.DataFrame) -> None:
    print("\n========== TRAINING GLOBAL ==========")

    run_training_for_target(
        df=df,
        target_column=TARGET_COLUMN_5,
        output_name="5_classes",
    )

    run_training_for_target(
        df=df,
        target_column=TARGET_COLUMN_2,
        output_name="2_classes",
    )

    print("\n[model] Training global finalitzat.")
