import argparse
import os
import yaml
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from deepvirus3 import MultiScaleEncoder, DeepVirus3Model, PDBStructure3D


def main():
    parser = argparse.ArgumentParser(description="Run DeepVirus 3.0 on Simulated Benchmark Dataset")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--bench_csv", type=str, default="data/benchmark_simulated_10k.csv")
    parser.add_argument("--esm_csv", type=str, default="data/benchmark_esm2_llr.csv")
    parser.add_argument("--out_dir", type=str, default="outputs/benchmark")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.bench_csv)
    esm_df = pd.read_csv(args.esm_csv)
    esm_map = dict(zip(esm_df["mutation"].astype(str), esm_df["esm2_3b_delta_llr"].astype(float)))

    n_samples = len(df)
    tr_idx, te_idx = train_test_split(
        np.arange(n_samples), test_size=0.2, random_state=cfg["random_seed"]
    )

    encoder = MultiScaleEncoder(
        pdb_struct=PDBStructure3D(None),
        esm_llr_map=esm_map,
        d_cutoff=cfg["encoder"]["d_cutoff"],
        min_pair_count=3,
    )
    encoder.fit(df["aa_substitutions"].iloc[tr_idx].tolist())
    X_tr, meta_tr = encoder.transform(df["aa_substitutions"].iloc[tr_idx].tolist())
    X_te, meta_te = encoder.transform(df["aa_substitutions"].iloc[te_idx].tolist())

    y_tr = df["func_score"].iloc[tr_idx].values
    y_te = df["func_score"].iloc[te_idx].values
    w_tr = 1.0 / np.clip(df["func_score_var"].iloc[tr_idx].values, 1e-4, None)

    model = DeepVirus3Model(
        gamma_prior=cfg["stage1_latent"]["gamma_prior"],
        ridge_alpha=cfg["stage1_latent"]["ridge_alpha"],
        hgbr_params=cfg["stage3_residual_hgbr"],
        random_seed=cfg["random_seed"],
    )
    model.fit(X_tr, meta_tr, y_tr, prior_vec=encoder.prior_vec, sample_weight=w_tr)
    y_pred = model.predict(X_te, meta_te)

    r_val, _ = pearsonr(y_te, y_pred)
    rho_val, _ = spearmanr(y_te, y_pred)
    r2_val = r2_score(y_te, y_pred)
    mae_val = mean_absolute_error(y_te, y_pred)
    rmse_val = float(np.sqrt(mean_squared_error(y_te, y_pred)))

    metrics_df = pd.DataFrame([{
        "Model": "DeepVirus 3.0",
        "N_train": len(tr_idx),
        "N_test": len(te_idx),
        "R2": r2_val,
        "Pearson_r": r_val,
        "Spearman_rho": rho_val,
        "MAE": mae_val,
        "RMSE": rmse_val,
    }])
    metrics_df.to_csv(os.path.join(args.out_dir, "benchmark_metrics.csv"), index=False)

    pred_df = df.iloc[te_idx].copy()
    pred_df["y_pred_deepvirus3"] = y_pred
    pred_df.to_csv(os.path.join(args.out_dir, "benchmark_test_predictions.csv"), index=False)

    print(
        f"DeepVirus 3.0 Benchmark Test (N={len(te_idx)}): "
        f"R2={r2_val:.4f}, r={r_val:.4f}, rho={rho_val:.4f}, MAE={mae_val:.4f}, RMSE={rmse_val:.4f}"
    )


if __name__ == "__main__":
    main()
