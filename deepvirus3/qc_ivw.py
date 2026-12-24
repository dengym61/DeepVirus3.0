import numpy as np
import pandas as pd


def apply_qc_and_ivw(
    df: pd.DataFrame,
    seq_col: str = "aa_substitutions",
    score_col: str = "func_score",
    var_col: str = "func_score_var",
    max_func_var: float = 0.20,
    min_n_obs: int = 4,
    eps: float = 1e-4,
):
    """
    Quality metadata filtering and Inverse-Variance Weighting (IVW) aggregation.
    Returns (qc_df, aux_df) where qc_df passes strict QC and aux_df holds remaining
    variants for optional IVW-weighted auxiliary training.
    """
    work = df.copy()
    work[seq_col] = work[seq_col].fillna("").astype(str).str.strip()
    work = work[work[score_col].notna()].copy()

    if var_col not in work.columns:
        work[var_col] = 0.05
    work[var_col] = work[var_col].fillna(work[var_col].median()).clip(lower=eps)
    work["inv_var"] = 1.0 / work[var_col]
    work["weighted_score"] = work[score_col] * work["inv_var"]

    grouped = work.groupby(seq_col, as_index=False).agg(
        sum_w=("inv_var", "sum"),
        sum_wy=("weighted_score", "sum"),
        n_obs=(score_col, "count"),
    )
    grouped["y_ivw"] = grouped["sum_wy"] / grouped["sum_w"]
    grouped["var_ivw"] = 1.0 / grouped["sum_w"]
    grouped["weight_ivw"] = grouped["sum_w"]

    qc_mask = (grouped["var_ivw"] <= max_func_var) & (grouped["n_obs"] >= min_n_obs)
    qc_df = grouped[qc_mask].reset_index(drop=True)
    aux_df = grouped[~qc_mask].reset_index(drop=True)
    return qc_df, aux_df
