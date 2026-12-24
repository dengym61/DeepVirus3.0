import numpy as np
import pandas as pd
from .models import DeepVirus3Model


def bootstrap_epistasis_stability(
    X_sparse,
    dense_meta,
    y,
    prior_vec,
    sample_weight,
    pair_vocab: dict,
    n_bootstrap: int = 15,
    top_k: int = 100,
    random_seed: int = 42,
):
    """
    Performs B-round nonparametric bootstrap to estimate selection frequency of
    pairwise epistatic interaction terms.
    """
    rng = np.random.default_rng(random_seed)
    n_samples = X_sparse.shape[0]
    inv_pair = {idx: pk for pk, idx in pair_vocab.items()}
    pair_indices = sorted(inv_pair.keys())
    if not pair_indices:
        return pd.DataFrame(columns=["mut_i", "mut_j", "selection_freq", "mean_abs_beta"])

    counts = {idx: 0 for idx in pair_indices}
    abs_sum = {idx: 0.0 for idx in pair_indices}

    for b in range(n_bootstrap):
        boot_idx = rng.integers(0, n_samples, size=n_samples)
        model = DeepVirus3Model(random_seed=random_seed + b)
        w_b = sample_weight[boot_idx] if sample_weight is not None else None
        model.fit(X_sparse[boot_idx], dense_meta[boot_idx], y[boot_idx], prior_vec, w_b)
        coefs = model.get_effective_coefficients()

        pair_vals = [(idx, abs(float(coefs[idx]))) for idx in pair_indices]
        pair_vals.sort(key=lambda t: t[1], reverse=True)
        for idx, val in pair_vals:
            abs_sum[idx] += val
        for idx, _ in pair_vals[:top_k]:
            counts[idx] += 1

    rows = []
    for idx in pair_indices:
        m1, m2 = inv_pair[idx]
        rows.append(
            {
                "mut_i": m1,
                "mut_j": m2,
                "selection_freq": counts[idx] / float(n_bootstrap),
                "mean_abs_beta": abs_sum[idx] / float(n_bootstrap),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["selection_freq", "mean_abs_beta"], ascending=False
    ).reset_index(drop=True)


def compute_dual_phenotype_scores(rms_bind: np.ndarray, rms_expr: np.ndarray):
    """
    Computes standardized site-level dual-effect Euclidean score:
    S_i = sqrt(z_bind_i^2 + z_expr_i^2).
    """
    z_bind = (rms_bind - np.mean(rms_bind)) / (np.std(rms_bind) + 1e-8)
    z_expr = (rms_expr - np.mean(rms_expr)) / (np.std(rms_expr) + 1e-8)
    s_score = np.sqrt(z_bind ** 2 + z_expr ** 2)
    return z_bind, z_expr, s_score
