# PRACT2 - Tipologia i cicle de vida de les dades

## Autors

- Berta Serra Aguilera
- Martí Serra Aguilera

## Descripció

Aquest projecte es realitaza dins el context de la assignatura **Tipologia i cicle de vida de les dades** del [Máster en Ciència de Dades de la Universitat Oberta de Catalunya](https://www.uoc.edu/ca/estudis/masters/master-universitari-data-science).

Aquest projecte implementa una pipeline completa per treballar amb un dataset de [Recull de Receptes Cat](https://zenodo.org/records/19476031). La pipeline descarrega les dades, les carrega, les neteja, crea variables derivades, genera anàlisi exploratòria, aplica un contrast d'hipòtesis i entrena dos models:

- Model no supervisat: `KMeans`
- Model supervisat: `LinearSVC text + features`

L'objectiu principal és analitzar la dificultat de les receptes i estudiar fins a quin punt les variables textuals i numèriques poden ajudar a agrupar o predir aquesta dificultat.

### Hipòtesis del contrast

El contrast d'hipòtesis estudia si el temps de preparació varia segons la dificultat de la recepta.

- **H0**: el temps mitjà de preparació és igual per a tots els nivells de dificultat.
- **H1**: almenys un nivell de dificultat presenta un temps de preparació diferent als altres.

El contrast es fa amb un nivell de confiança del 95% (`alpha = 0.05`).

Procediment:

- Es comprova la normalitat amb Shapiro-Wilk.
- Es comprova la igualtat de variàncies amb Levene.
- Si Levene no es pot calcular, s'aplica Fligner-Killeen.
- Si es compleixen normalitat i igualtat de variàncies, s'aplica ANOVA.
- Si no es compleixen els supòsits, s'aplica Kruskal-Wallis.

## Requisits

Cal tenir instal·lat Python 3.10 o superior.

Dependències principals:

- pandas
- requests
- matplotlib
- scikit-learn
- scipy
- joblib
- Unidecode

Les dependències estan definides a `requirements.txt`.

## Instal·lació i execució

Crear i activar un entorn virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

Instal·lar dependències:

```bash
pip install -r requirements.txt
```

Executar la pipeline completa:

```bash
python src/main.py
```

La pipeline descarrega automàticament el dataset si encara no existeix a `data/raw/`.

## Output

La pipeline mostra resultats per terminal i també desa fitxers a `data/processed/` i `outputs/`.

### Dataset processat

```text
data/processed/receptes_processed.csv
```

Per terminal es mostra:

- Dimensions del dataset després de la neteja.
- Columnes finals.
- Nombre de nuls per columna.
- Total de valors nuls.
- Primeres files del dataset processat.

### Figures

```text
outputs/figures/distribucio_dificultat.png
outputs/figures/distribucio_dificultat_binaria.png
outputs/figures/top_categories.png
outputs/figures/temps_per_dificultat.png
outputs/figures/hypothesis_temps_preparacio_dificultat.png
outputs/figures/kmeans_cluster_sizes.png
outputs/figures/kmeans_correlation_matrix.png
outputs/figures/confusion_matrix_linear_svc_5_classes.png
outputs/figures/confusion_matrix_linear_svc_2_classes.png
outputs/figures/model_comparison_5_classes.png
outputs/figures/model_comparison_2_classes.png
```

### Mètriques i taules

```text
outputs/metrics/hypothesis_assumptions_temps_preparacio_dificultat.csv
outputs/metrics/hypothesis_test_temps_preparacio_dificultat.csv
outputs/metrics/kmeans_metrics.csv
outputs/metrics/kmeans_assignments.csv
outputs/metrics/kmeans_crosstab_5_classes.csv
outputs/metrics/kmeans_crosstab_2_classes.csv
outputs/metrics/kmeans_correlation_matrix.csv
outputs/metrics/classification_report_linear_svc_5_classes.txt
outputs/metrics/classification_report_linear_svc_2_classes.txt
outputs/metrics/model_comparison_5_classes.csv
outputs/metrics/model_comparison_2_classes.csv
```

### Models entrenats

```text
outputs/models/linear_svc_difficulty_classifier_5_classes.joblib
outputs/models/linear_svc_difficulty_classifier_2_classes.joblib
```
