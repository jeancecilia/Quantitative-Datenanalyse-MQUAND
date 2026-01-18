"""Comprehensive Alternative B analysis workflow for ZA7685.

Steps implemented:
1. Load the .sav file with labels using pyreadstat.
2. Clean special codes / negatives for the relevant variables.
3. Compute the composite "Verhalten" score (mean of V12A–V12G).
4. Produce descriptive statistics for sample description and key metrics.
5. Run the three required inferential tests (Gender, Kinder, Alter).
6. Inspect reliability, item statistics, and alpha-if-item-deleted for V12 items.

Run this script from the repository root (same folder as the .sav file).
Adjust DATA_PATH if the file is stored elsewhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import pingouin as pg
import pyreadstat
from scipy import stats
import statsmodels.formula.api as smf

DATA_PATH = Path("ZA7685_v1-0-0_2024.sav")
V12_ITEMS = [
    "V12A",
    "V12B",
    "V12C",
    "V12D",
    "V12E",
    "V12F",
    "V12G",
]
GENDER_VAR = "VA"
KIDS_VAR = "VX1"
AGE_VAR = "VB"
MIN_ITEMS_REQUIRED = 4
SPECIAL_MISSING = {
    **{item: [5] for item in V12_ITEMS},
    GENDER_VAR: [5],
    KIDS_VAR: [3],
}


def load_dataset(path: Path) -> tuple[pd.DataFrame, pyreadstat.metadata_container]:
    """Load the GESIS .sav file and return DataFrame plus metadata."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pyreadstat.read_sav(path)


def enforce_numeric(df: pd.DataFrame, columns: Sequence[str]) -> None:
    """Ensure selected columns are numeric to allow arithmetic operations."""
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def clean_special_codes(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Set negative numbers and configured special codes to NaN."""
    for col in columns:
        if col not in df.columns:
            continue
        numeric_mask = pd.api.types.is_numeric_dtype(df[col])
        if numeric_mask:
            df.loc[df[col] < 0, col] = np.nan
        for miss_code in SPECIAL_MISSING.get(col, []):
            df.loc[df[col] == miss_code, col] = np.nan


def compute_behavior(df: pd.DataFrame, min_items: int) -> None:
    """Add Verhalten mean score and number of items used."""
    df["n_items_used"] = df[V12_ITEMS].notna().sum(axis=1)
    df["Verhalten"] = df[V12_ITEMS].mean(axis=1)
    df.loc[df["n_items_used"] < min_items, "Verhalten"] = np.nan


def format_descriptives(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics table for Verhalten and Alter."""
    metrics = {
        "N": [df["Verhalten"].notna().sum(), df[AGE_VAR].notna().sum()],
        "M": [df["Verhalten"].mean(), df[AGE_VAR].mean()],
        "SD": [df["Verhalten"].std(ddof=1), df[AGE_VAR].std(ddof=1)],
        "Min": [df["Verhalten"].min(), df[AGE_VAR].min()],
        "Max": [df["Verhalten"].max(), df[AGE_VAR].max()],
    }
    return pd.DataFrame(metrics, index=["Verhalten", "Alter (VB)"])


def cohens_d(group_a: pd.Series, group_b: pd.Series) -> float:
    """Compute Cohen's d for two independent samples."""
    a, b = group_a.dropna(), group_b.dropna()
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    spooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if spooled == 0:
        return float("nan")
    return (a.mean() - b.mean()) / spooled


def welch_test(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    dropna: bool = True,
) -> tuple[np.ndarray, stats.Ttest_indResult, float]:
    """Run a Welch t-test for the two most frequent valid categories."""
    if dropna:
        df = df[[group_col, value_col]].dropna()
    top_two = df[group_col].value_counts().index[:2]
    if len(top_two) < 2:
        raise ValueError(f"Less than two valid groups found for {group_col}.")
    g1, g2 = top_two[0], top_two[1]
    vals1 = df.loc[df[group_col] == g1, value_col]
    vals2 = df.loc[df[group_col] == g2, value_col]
    test_res = stats.ttest_ind(vals1, vals2, equal_var=False, nan_policy="omit")
    return np.array([g1, g2]), test_res, cohens_d(vals1, vals2)


def run_age_models(df: pd.DataFrame) -> tuple[stats.PearsonRResult, stats.SpearmanrResult, pd.Series]:
    """Return Pearson, Spearman, and OLS summary for Verhalten ~ Alter."""
    sub = df[["Verhalten", AGE_VAR]].dropna()
    pearson = stats.pearsonr(sub[AGE_VAR], sub["Verhalten"])
    spearman = stats.spearmanr(sub[AGE_VAR], sub["Verhalten"])
    model = smf.ols("Verhalten ~ VB", data=sub).fit()
    return pearson, spearman, model.summary2().tables[1][["Coef.", "Std.Err.", "t", "P>|t|"]]


def cronbach_and_items(df: pd.DataFrame) -> tuple[float, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate Cronbach's alpha, item stats, alpha-if-deleted, and delta table."""
    items_df = df[V12_ITEMS].copy()
    items_df = items_df[items_df.notna().sum(axis=1) >= 2]
    alpha = pg.cronbach_alpha(items_df)[0]
    item_stats = []
    for item in V12_ITEMS:
        remaining = items_df.drop(columns=item)
        total_without = remaining.sum(axis=1)
        valid_mask = items_df[item].notna() & total_without.notna()
        corr = (
            stats.pearsonr(items_df.loc[valid_mask, item], total_without.loc[valid_mask])[0]
            if valid_mask.sum() > 2
            else np.nan
        )
        item_stats.append(
            {
                "Item": item,
                "M": items_df[item].mean(),
                "SD": items_df[item].std(ddof=1),
                "Item-Total r (korr.)": corr,
                "N": items_df[item].notna().sum(),
            }
        )
    item_stats_df = pd.DataFrame(item_stats)
    alpha_deleted = []
    for item in V12_ITEMS:
        subset = items_df.drop(columns=item)
        alpha_del = pg.cronbach_alpha(subset)[0] if subset.shape[1] >= 2 else np.nan
        alpha_deleted.append({"Item": item, "Alpha wenn gelöscht": alpha_del})
    alpha_deleted_df = pd.DataFrame(alpha_deleted)
    merged = item_stats_df.merge(alpha_deleted_df, on="Item")
    merged["Delta Alpha"] = merged["Alpha wenn gelöscht"] - alpha
    return alpha, item_stats_df, alpha_deleted_df, merged


def show_value_labels(meta: pyreadstat.metadata_container, variables: Iterable[str]) -> None:
    """Print label dictionaries for selected variables."""
    for var in variables:
        labels = meta.variable_value_labels.get(var)
        print(f"\nValue labels for {var}:")
        print(labels if labels else "Keine Value Labels gefunden.")


def main() -> None:
    df, meta = load_dataset(DATA_PATH)
    print(f"Datensatz geladen: {df.shape[0]} Fälle, {df.shape[1]} Variablen")
    show_value_labels(meta, [GENDER_VAR, KIDS_VAR, AGE_VAR])

    enforce_numeric(df, V12_ITEMS + [GENDER_VAR, KIDS_VAR, AGE_VAR])
    clean_special_codes(df, V12_ITEMS + [GENDER_VAR, KIDS_VAR, AGE_VAR])
    compute_behavior(df, MIN_ITEMS_REQUIRED)

    print("\nVerhalten-Deskriptiv:")
    print(df["Verhalten"].describe())

    print("\nAlter (VB) Deskriptiv:")
    print(df[AGE_VAR].describe())

    print("\nGeschlecht (VA) Häufigkeiten:")
    print(df[GENDER_VAR].value_counts(dropna=False))

    print("\nKinder (VX1) Häufigkeiten:")
    print(df[KIDS_VAR].value_counts(dropna=False))

    desc = format_descriptives(df)
    print("\nDeskriptivtabelle (metrisch):")
    print(desc)

    groups_va, test_va, d_va = welch_test(df, GENDER_VAR, "Verhalten")
    print("\n(a) Verhalten ~ Geschlecht (Welch t-test):")
    print(f"Gruppen: {groups_va[0]} vs {groups_va[1]}")
    print(test_va)
    print(f"Cohen's d: {d_va:.3f}")

    groups_vx, test_vx, d_vx = welch_test(df, KIDS_VAR, "Verhalten")
    print("\n(b) Verhalten ~ Kinder (Welch t-test):")
    print(f"Gruppen: {groups_vx[0]} vs {groups_vx[1]}")
    print(test_vx)
    print(f"Cohen's d: {d_vx:.3f}")

    pearson, spearman, coef_table = run_age_models(df)
    print("\n(c) Verhalten ~ Alter (Korrelationsanalysen):")
    print(f"Pearson r = {pearson.statistic:.3f}, p = {pearson.pvalue:.4f}")
    print(f"Spearman rho = {spearman.statistic:.3f}, p = {spearman.pvalue:.4f}")
    print("\nOLS-Koeffizienten (Verhalten ~ VB):")
    print(coef_table)

    alpha, item_stats_df, alpha_del_df, merged = cronbach_and_items(df)
    print(f"\nCronbach's Alpha (V12A–V12G): {alpha:.3f}")
    print("\nItemkennwerte:")
    print(item_stats_df)
    print("\nAlpha wenn Item gelöscht:")
    print(alpha_del_df)
    print("\nOptimierung (Delta Alpha):")
    print(merged[["Item", "Item-Total r (korr.)", "Alpha wenn gelöscht", "Delta Alpha"]])


if __name__ == "__main__":
    main()
