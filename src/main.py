from config import PROCESSED_CSV_PATH
from correlation_analysis import run_dependency_analysis
from download_data import download_dataset
from eda import run_eda
from load_data import inspect_dataframe, load_csv
from preprocessing import preprocess_data, save_processed_data
from train_model import run_training
from unsupervised_model import run_unsupervised_analysis


def main() -> None:
    """
    Punt d'entrada principal de la pipeline.

    Pipeline:
    1. Descarregar el dataset si encara no existeix.
    2. Carregar el CSV original.
    3. Inspeccionar l'estructura inicial.
    4. Netejar i transformar les dades.
    5. Crear atributs derivats.
    6. Desar el dataset processat.
    7. Fer EDA.
    8. Fer estudi d'associacions amb la variable objectiu.
    9. Executar models no supervisats:
       - KMeans
       - NMF
    10. Executar models supervisats:
       - Dummy baseline
       - Logistic Regression
       - LinearSVC
       - Decision Tree
       - Gradient Boosting
    """

    print("Iniciant pipeline PAC2...")

    csv_path = download_dataset()

    df_raw = load_csv(csv_path)

    print("\n========== DATASET ORIGINAL ==========")
    inspect_dataframe(df_raw)

    df_processed = preprocess_data(df_raw)

    processed_path = save_processed_data(
        df=df_processed,
        output_path=PROCESSED_CSV_PATH,
    )

    print(f"\nDataset processat disponible a: {processed_path}")

    run_eda(df_processed)

    run_dependency_analysis(df_processed)

    run_unsupervised_analysis(df_processed)

    run_training(df_processed)

    print("\nPipeline finalitzada correctament.")


if __name__ == "__main__":
    main()