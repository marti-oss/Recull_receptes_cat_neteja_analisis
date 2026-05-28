from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
METRICS_DIR = OUTPUTS_DIR / "metrics"

DATASET_URL = "https://zenodo.org/records/19476031/files/recull_receptes_cat.csv?download=1"

RAW_CSV_PATH = RAW_DATA_DIR / "recull_receptes_cat.csv"
PROCESSED_CSV_PATH = PROCESSED_DATA_DIR / "receptes_processed.csv"

TEST_SIZE = 0.30
RANDOM_STATE = 42

TEXT_COLUMN = "text_recepta"

TARGET_COLUMN_5 = "dificultat"
TARGET_COLUMN_2 = "dificultat_binaria"

KMEANS_N_CLUSTERS = 5
UNSUPERVISED_SVD_COMPONENTS = 200
