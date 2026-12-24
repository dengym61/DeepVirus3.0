import argparse
import os
import yaml
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error

from deepvirus3 import (
    apply_qc_and_ivw,
    PDBStructure3D,
    MultiScaleEncoder,
    DeepVirus3Model,
    bootstrap_epistasis_stability,
)


def generate_demo_data(n_variants: int = 800, seed: int = 42):
    rng = np.random.default_rng(seed)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    positions = list(range(10, 40))
    true_single = {}
    esm_map = {}
    for p in positions:
        for a in aas[:4]:
            k = f"A{p}{a}"
            val = rng.normal(-0.4, 0.8)
            true_single[k] = val
            esm_map[k] = val + rng.normal(0, 0.25)

    rows = []
    keys = list(true_single.keys())
    for _ in range(n_variants):
        k_order = int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
        chosen = rng.choice(keys, size=k_order, replace=False)
        mut_str = " ".join(chosen)
        phi = sum(true_single[c] for c in chosen)
        y_true = -3.0 + 2.5 / (1.0 + np.exp(-2.0 * (phi + 1.0))) + 2.0 / (1.0 + np.exp(-3.0 * (phi - 0.5)))
        for _rep in range(4):
            var = float(rng.uniform(0.02, 0.15))
            obs = y_true + rng.normal(0, np.sqrt(var))
            rows.append({"aa_substitutions": mut_str, "func_score": obs, "func_score_var": var})
    return pd.DataFrame(rows), esm_map


def main():
    parser = argparse.ArgumentParser(description="DeepVirus 3.0 Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dms_csv", type=str, default=None)
    parser.add_argument("--esm_csv", type=str, default=None)
    parser.add_argument("--pdb", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--demo", action="store_true", help="Run self-contained verification demo")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.out_dir, exist_ok=True)

    if args.demo or args.dms_csv is None:
        raw_df, esm_map = generate_demo_data(seed=cfg["random_seed"])
        pdb_struct = PDBStructure3D(None)
    else:
        raw_df = pd.read_csv(args.dms_csv)
        esm_map = {}
        if args.esm_csv and os.path.exists(args.esm_csv):
            edf = pd.read_csv(args.esm_csv)
            col_m = "mutation" if "mutation" in edf.columns else edf.columns[0]
            col_v = "esm2_3b_delta_llr" if "esm2_3b_delta_llr" in edf.columns else edf.columns[-1]
            esm_map = dict(zip(edf[col_m].astype(str), edf[col_v].astype(float)))
        pdb_struct = PDBStructure3D(args.pdb, chain_id=cfg["encoder"]["target_chain"])

    qc_df, _ = apply_qc_and_ivw(
        raw_df,
        max_func_var=cfg["qc"]["max_func_var"],
        min_n_obs=cfg["qc"]["min_n_obs"],
    )

    encoder = MultiScaleEncoder(
        pdb_struct=pdb_struct,
        esm_llr_map=esm_map,
        d_cutoff=cfg["encoder"]["d_cutoff"],
    )
    encoder.fit(qc_df["aa_substitutions"].tolist())
    X_sparse, dense_meta = encoder.transform(qc_df["aa_substitutions"].tolist())
    y = qc_df["y_ivw"].values
    w = qc_df["weight_ivw"].values if cfg["qc"]["use_ivw"] else None

    kf = KFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["random_seed"])
    oof_pred = np.zeros_like(y)

    for fold, (tr, te) in enumerate(kf.split(X_sparse)):
        model = DeepVirus3Model(
            gamma_prior=cfg["stage1_latent"]["gamma_prior"],
            ridge_alpha=cfg["stage1_latent"]["ridge_alpha"],
            hgbr_params=cfg["stage3_residual_hgbr"],
            random_seed=cfg["random_seed"] + fold,
        )
        w_tr = w[tr] if w is not None else None
        model.fit(X_sparse[tr], dense_meta[tr], y[tr], encoder.prior_vec, w_tr)
        oof_pred[te] = model.predict(X_sparse[te], dense_meta[te])

    r_val, _ = pearsonr(y, oof_pred)
    rho_val, _ = spearmanr(y, oof_pred)
    r2_val = r2_score(y, oof_pred)
    rmse_val = float(np.sqrt(mean_squared_error(y, oof_pred)))

    metrics = pd.DataFrame(
        [{"N_qc": len(y), "Pearson_r": r_val, "Spearman_rho": rho_val, "R2": r2_val, "RMSE": rmse_val}]
    )
    metrics.to_csv(os.path.join(args.out_dir, "cv_metrics.csv"), index=False)

    out_pred = qc_df.copy()
    out_pred["oof_pred"] = oof_pred
    out_pred.to_csv(os.path.join(args.out_dir, "oof_predictions.csv"), index=False)

    epi_df = bootstrap_epistasis_stability(
        X_sparse,
        dense_meta,
        y,
        encoder.prior_vec,
        w,
        encoder.pair_vocab,
        n_bootstrap=min(5, cfg["epistasis"]["n_bootstrap"]) if args.demo else cfg["epistasis"]["n_bootstrap"],
        random_seed=cfg["random_seed"],
    )
    epi_df.to_csv(os.path.join(args.out_dir, "epistasis_stability.csv"), index=False)
    print(f"DeepVirus 3.0 OOF CV: N={len(y)}, r={r_val:.4f}, rho={rho_val:.4f}, R2={r2_val:.4f}, RMSE={rmse_val:.4f}")


if __name__ == "__main__":
    main()
