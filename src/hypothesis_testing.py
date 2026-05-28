from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import f_oneway, fligner, kruskal, levene, shapiro

from config import FIGURES_DIR, METRICS_DIR, TARGET_COLUMN_5


ALPHA = 0.05
NUMERIC_COLUMN = "temps_preparacio"
SHAPIRO_MAX_SAMPLE = 5000
DIFFICULTY_ORDER = ["inexperts", "fàcil", "mitjana", "alta", "expert"]


def prepare_hypothesis_data(
    df: pd.DataFrame,
    numeric_column: str,
    target_column: str,
) -> pd.DataFrame:
    data = df[[numeric_column, target_column]].copy()
    data[numeric_column] = pd.to_numeric(data[numeric_column], errors="coerce")
    data[target_column] = data[target_column].astype(str)
    data = data.dropna()
    data = data[data[target_column].str.len() > 0]

    return data


def group_values(
    data: pd.DataFrame,
    numeric_column: str,
    target_column: str,
) -> dict[str, pd.Series]:
    groups = {}

    for group_name in DIFFICULTY_ORDER:
        group_data = data[data[target_column] == group_name]
        values = group_data[numeric_column].dropna()

        if len(values) >= 2:
            groups[group_name] = values

    return groups


def run_shapiro_tests(groups: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []

    for group_name, values in groups.items():
        sample = values

        if len(sample) > SHAPIRO_MAX_SAMPLE:
            sample = sample.sample(SHAPIRO_MAX_SAMPLE, random_state=42)

        if len(sample) < 3:
            statistic = pd.NA
            p_value = pd.NA
            normal = False
        else:
            statistic, p_value = shapiro(sample)
            normal = p_value > ALPHA

        rows.append(
            {
                "variable": NUMERIC_COLUMN,
                "group": group_name,
                "n": len(values),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std(),
                "shapiro_statistic": statistic,
                "shapiro_p_value": p_value,
                "normality_assumed": normal,
            }
        )

    return pd.DataFrame(rows)


def run_variance_test(groups: dict[str, pd.Series]) -> dict:
    values_by_group = list(groups.values())

    try:
        statistic, p_value = levene(*values_by_group, center="mean")
        test_name = "Levene"

        if pd.isna(p_value):
            raise ValueError("Levene no ha retornat un p-valor valid.")

    except ValueError:
        statistic, p_value = fligner(*values_by_group)
        test_name = "Fligner-Killeen"

    return {
        "test": test_name,
        "statistic": statistic,
        "p_value": p_value,
        "equal_variances_assumed": p_value > ALPHA,
    }


def build_assumptions_summary(
    shapiro_results: pd.DataFrame,
    variance_result: dict,
) -> pd.DataFrame:
    rows = []

    for _, row in shapiro_results.iterrows():
        rows.append(
            {
                "assumption": "normalitat",
                "test": "Shapiro-Wilk",
                "scope": row["group"],
                "n": row["n"],
                "mean": row["mean"],
                "median": row["median"],
                "std": row["std"],
                "statistic": row["shapiro_statistic"],
                "p_value": row["shapiro_p_value"],
                "assumption_met": row["normality_assumed"],
            }
        )

    rows.append(
        {
            "assumption": "igualtat_variancies",
            "test": variance_result["test"],
            "scope": "tots_els_grups",
            "n": "",
            "mean": "",
            "median": "",
            "std": "",
            "statistic": variance_result["statistic"],
            "p_value": variance_result["p_value"],
            "assumption_met": variance_result["equal_variances_assumed"],
        }
    )

    return pd.DataFrame(rows)


def run_final_test(
    groups: dict[str, pd.Series],
    normality_ok: bool,
    variance_ok: bool,
) -> dict:
    values_by_group = list(groups.values())

    if normality_ok and variance_ok:
        statistic, p_value = f_oneway(*values_by_group)
        test_name = "ANOVA"
    else:
        statistic, p_value = kruskal(*values_by_group)
        test_name = "Kruskal-Wallis"

    return {
        "test": test_name,
        "statistic": statistic,
        "p_value": p_value,
        "reject_h0": p_value <= ALPHA,
    }


def build_hypothesis_summary(
    shapiro_results: pd.DataFrame,
    variance_result: dict,
    final_result: dict,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "hypothesis": (
                    "El temps de preparacio varia significativament "
                    "segons la dificultat de la recepta"
                ),
                "h0": (
                    "El temps mitja de preparacio es igual per a tots "
                    "els nivells de dificultat"
                ),
                "h1": (
                    "Almenys un nivell de dificultat presenta un temps "
                    "de preparacio diferent als altres"
                ),
                "alpha": ALPHA,
                "confidence_level": 1 - ALPHA,
                "normality_all_groups": bool(
                    shapiro_results["normality_assumed"].all()
                ),
                "variance_test": variance_result["test"],
                "variance_statistic": variance_result["statistic"],
                "variance_p_value": variance_result["p_value"],
                "equal_variances_assumed": variance_result[
                    "equal_variances_assumed"
                ],
                "final_test": final_result["test"],
                "final_statistic": final_result["statistic"],
                "final_p_value": final_result["p_value"],
                "reject_h0": final_result["reject_h0"],
            }
        ]
    )


def save_hypothesis_outputs(
    assumptions: pd.DataFrame,
    summary: pd.DataFrame,
    output_name: str,
) -> tuple[Path, Path]:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    assumptions_path = METRICS_DIR / f"hypothesis_assumptions_{output_name}.csv"
    assumptions.to_csv(assumptions_path, index=False, encoding="utf-8")

    summary_path = METRICS_DIR / f"hypothesis_test_{output_name}.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    return assumptions_path, summary_path


def plot_hypothesis_result(
    data: pd.DataFrame,
    target_column: str,
    numeric_column: str,
    final_result: dict,
) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = FIGURES_DIR / "hypothesis_temps_preparacio_dificultat.png"

    data = data.copy()
    data[target_column] = pd.Categorical(
        data[target_column],
        categories=DIFFICULTY_ORDER,
        ordered=True,
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    data.boxplot(column=numeric_column, by=target_column, ax=ax, grid=False)

    decision = "Rebutja H0" if final_result["reject_h0"] else "No rebutja H0"
    ax.set_title(
        f"{final_result['test']}: p={final_result['p_value']:.3e}, "
        f"alpha={ALPHA:.2f} ({decision})"
    )
    fig.suptitle("Temps de preparacio segons dificultat")
    ax.set_xlabel("Dificultat")
    ax.set_ylabel("Temps de preparacio")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"[hypothesis] Gràfic del contrast desat a: {output_path}")

    return output_path


def run_preparation_time_difficulty_test(df: pd.DataFrame) -> None:
    print("\n========== CONTRAST D'HIPOTESIS ==========")
    print(
        "[hypothesis] H0: el temps mitja de preparacio es igual per a tots "
        "els nivells de dificultat."
    )
    print(
        "[hypothesis] H1: almenys un nivell de dificultat presenta un temps "
        "de preparacio diferent als altres."
    )
    print(
        f"[hypothesis] Nivell de confiança: {(1 - ALPHA) * 100:.0f}% "
        f"(alpha={ALPHA:.2f})."
    )

    data = prepare_hypothesis_data(
        df=df,
        numeric_column=NUMERIC_COLUMN,
        target_column=TARGET_COLUMN_5,
    )
    groups = group_values(
        data=data,
        numeric_column=NUMERIC_COLUMN,
        target_column=TARGET_COLUMN_5,
    )

    if len(groups) < 2:
        print("[hypothesis] No hi ha prou grups per aplicar el contrast.")
        return

    shapiro_results = run_shapiro_tests(groups)
    normality_ok = bool(shapiro_results["normality_assumed"].all())

    variance_result = run_variance_test(groups)
    variance_ok = bool(variance_result["equal_variances_assumed"])
    assumptions = build_assumptions_summary(
        shapiro_results=shapiro_results,
        variance_result=variance_result,
    )

    final_result = run_final_test(
        groups=groups,
        normality_ok=normality_ok,
        variance_ok=variance_ok,
    )
    summary = build_hypothesis_summary(
        shapiro_results=shapiro_results,
        variance_result=variance_result,
        final_result=final_result,
    )

    assumptions_path, summary_path = save_hypothesis_outputs(
        assumptions=assumptions,
        summary=summary,
        output_name="temps_preparacio_dificultat",
    )
    figure_path = plot_hypothesis_result(
        data=data,
        target_column=TARGET_COLUMN_5,
        numeric_column=NUMERIC_COLUMN,
        final_result=final_result,
    )

    print("\n[hypothesis] Normalitat per grup:")
    print(
        shapiro_results[
            ["group", "n", "mean", "median", "shapiro_p_value", "normality_assumed"]
        ]
    )
    print(
        f"\n[hypothesis] Test d'igualtat de variancies: {variance_result['test']} "
        f"(p={variance_result['p_value']:.3e})"
    )
    print(
        f"[hypothesis] Test final aplicat: {final_result['test']} "
        f"(p={final_result['p_value']:.3e})"
    )
    print(
        "[hypothesis] Criteri: ANOVA si normalitat i igualtat de variancies "
        "son acceptades; en cas contrari, Kruskal-Wallis."
    )
    print("\n[hypothesis] Resum dels supòsits:")
    print(assumptions)
    print("\n[hypothesis] Resum del contrast:")
    print(summary)

    if final_result["reject_h0"]:
        print(
            "[hypothesis] Resultat: es rebutja H0. Hi ha evidencia de diferencies "
            "significatives en el temps de preparacio segons la dificultat."
        )
    else:
        print(
            "[hypothesis] Resultat: no es rebutja H0. No hi ha evidencia suficient "
            "de diferencies significatives en el temps de preparacio segons la "
            "dificultat."
        )

    print(f"[hypothesis] Suposits desats a: {assumptions_path}")
    print(f"[hypothesis] Resum del contrast desat a: {summary_path}")
    print(f"[hypothesis] Figura del contrast desada a: {figure_path}")
