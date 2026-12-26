import argparse
import os
import re
import yaml
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error

from deepvirus3 import (
    PDBStructure3D,
    MultiScaleEncoder,
    DeepVirus3Model,
    compute_dual_phenotype_scores,
)

SINGLE_MUT_RE = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")


def generate_demo_dual_data(n_sites: int = 40, seed: int = 42):
    rng = np.random.default_rng(seed)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    rows = []
    esm_map = {}
    for pos in range(331, 331 + n_sites):
        wt = aas[pos % len(aas)]
        site_bind_scale = rng.uniform(0.3, 1.5)
        site_expr_scale = rng.uniform(0.3, 1.5)
        for mt in aas:
            if mt == wt:
                continue
            mut = f"{wt}{pos}{mt}"
            llr = float(rng.normal(-1.5, 1.2))
            esm_map[mut] = llr
            phi_b = 0.35 * llr + rng.normal(0.0, site_bind_scale)
            phi_e = 0.45 * llr + rng.normal(0.0, site_expr_scale)
            y_b = -2.5 + 3.0 / (1.0 + np.exp(-1.5 * (phi_b + 0.5))) + rng.normal(0, 0.15)
            y_e = -2.5 + 3.0 / (1.0 + np.exp(-1.5 * (phi_e + 0.5))) + rng.normal(0, 0.15)
            rows.append({"mutation": mut, "bind_avg": y_b, "expr_avg": y_e})
    return pd.DataFrame(rows), esm_map


def compute_site_rms(single_vocab: dict, eff_coefs: np.ndarray) -> pd.DataFrame:
    site_vals = {}
    for mut, idx in single_vocab.items():
        m = SINGLE_MUT_RE.match(mut)
        if not m:
            continue
        pos = int(m.group(2))
        site_vals.setdefault(pos, []).append(float(eff_coefs[idx]))
    rows = []
    for pos in sorted(site_vals.keys()):
        arr = np.asarray(site_vals[pos], dtype=np.float64)
        rms = float(np.sqrt(np.mean(arr ** 2)))
        rows.append({"site": pos, "rms": rms, "n_muts": len(arr)})
    return pd.DataFrame(rows)


def compute_interface_min_dist(pdb_path: str, target_chain: str, receptor_chain: str):
    if not pdb_path or not os.path.exists(pdb_path):
        return {}
    target_atoms = {}
    receptor_atoms = []
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            ch = line[21].strip()
            try:
                res_seq = int(line[22:26].strip())
                coord = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float64,
                )
            except ValueError:
                continue
            if ch == target_chain:
                target_atoms.setdefault(res_seq, []).append(coord)
            elif ch == receptor_chain:
                receptor_atoms.append(coord)
    if not target_atoms or not receptor_atoms:
        return {}
    rec_mat = np.vstack(receptor_atoms)
    min_dists = {}
    for pos, coords in target_atoms.items():
        t_mat = np.vstack(coords)
        dmat = np.linalg.norm(t_mat[:, None, :] - rec_mat[None, :, :], axis=2)
        min_dists[pos] = float(np.min(dmat))
    return min_dists


def fit_channel_cv(X_sparse, dense_meta, y, prior_vec, cfg, seed_offset: int = 0):
    kf = KFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["random_seed"] + seed_offset)
    oof_pred = np.zeros_like(y, dtype=np.float64)
    oof_phi = np.zeros_like(y, dtype=np.float64)

    for fold, (tr, te) in enumerate(kf.split(X_sparse)):
        model = DeepVirus3Model(
            gamma_prior=cfg["stage1_latent"]["gamma_prior"],
            ridge_alpha=cfg["stage1_latent"]["ridge_alpha"],
            hgbr_params=cfg["stage3_residual_hgbr"],
            random_seed=cfg["random_seed"] + seed_offset + fold,
        )
        model.fit(X_sparse[tr], dense_meta[tr], y[tr], prior_vec, None)
        oof_pred[te] = model.predict(X_sparse[te], dense_meta[te])
        oof_phi[te] = model.predict_latent(X_sparse[te])

    full_model = DeepVirus3Model(
        gamma_prior=cfg["stage1_latent"]["gamma_prior"],
        ridge_alpha=cfg["stage1_latent"]["ridge_alpha"],
        hgbr_params=cfg["stage3_residual_hgbr"],
        random_seed=cfg["random_seed"] + seed_offset,
    )
    full_model.fit(X_sparse, dense_meta, y, prior_vec, None)

    metrics = {
        "N": int(len(y)),
        "Pearson_r": float(pearsonr(y, oof_pred)[0]),
        "Spearman_rho": float(spearmanr(y, oof_pred)[0]),
        "R2": float(r2_score(y, oof_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, oof_pred))),
    }
    return oof_pred, oof_phi, full_model.get_effective_coefficients(), metrics


def main():
    parser = argparse.ArgumentParser(description="DeepVirus 3.0 Dual-Phenotype Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dms_csv", type=str, default=None)
    parser.add_argument("--mut_col", type=str, default="mutation")
    parser.add_argument("--bind_col", type=str, default="bind_avg")
    parser.add_argument("--expr_col", type=str, default="expr_avg")
    parser.add_argument("--esm_csv", type=str, default=None)
    parser.add_argument("--pdb", type=str, default=None)
    parser.add_argument("--target_chain", type=str, default="E")
    parser.add_argument("--receptor_chain", type=str, default="A")
    parser.add_argument("--interface_cutoff", type=float, default=4.5)
    parser.add_argument("--out_dir", type=str, default="outputs/multiphenotype")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.demo or args.dms_csv is None:
        df, esm_map = generate_demo_dual_data(seed=cfg["random_seed"])
        mut_col, bind_col, expr_col = "mutation", "bind_avg", "expr_avg"
        pdb_struct = PDBStructure3D(None)
    else:
        df = pd.read_csv(args.dms_csv)
        mut_col, bind_col, expr_col = args.mut_col, args.bind_col, args.expr_col
        df = df[df[mut_col].notna() & df[bind_col].notna() & df[expr_col].notna()].reset_index(drop=True)
        esm_map = {}
        if args.esm_csv and os.path.exists(args.esm_csv):
            edf = pd.read_csv(args.esm_csv)
            c_m = "mutation" if "mutation" in edf.columns else edf.columns[0]
            c_v = "esm2_3b_delta_llr" if "esm2_3b_delta_llr" in edf.columns else edf.columns[-1]
            esm_map = dict(zip(edf[c_m].astype(str), edf[c_v].astype(float)))
        pdb_struct = PDBStructure3D(args.pdb, chain_id=args.target_chain)

    encoder = MultiScaleEncoder(
        pdb_struct=pdb_struct,
        esm_llr_map=esm_map,
        d_cutoff=cfg["encoder"]["d_cutoff"],
    )
    mut_list = df[mut_col].astype(str).tolist()
    encoder.fit(mut_list)
    X_sparse, dense_meta = encoder.transform(mut_list)

    y_bind = df[bind_col].astype(float).values
    y_expr = df[expr_col].astype(float).values

    pred_bind, phi_bind, coef_bind, m_bind = fit_channel_cv(
        X_sparse, dense_meta, y_bind, encoder.prior_vec, cfg, seed_offset=0
    )
    pred_expr, phi_expr, coef_expr, m_expr = fit_channel_cv(
        X_sparse, dense_meta, y_expr, encoder.prior_vec, cfg, seed_offset=100
    )

    metrics_df = pd.DataFrame([
        {"phenotype": "binding", **m_bind},
        {"phenotype": "expression", **m_expr},
    ])
    metrics_df.to_csv(os.path.join(args.out_dir, "dual_cv_metrics.csv"), index=False)

    pred_df = pd.DataFrame({
        "mutation": mut_list,
        "true_bind": y_bind,
        "pred_bind": pred_bind,
        "phi_bind": phi_bind,
        "true_expr": y_expr,
        "pred_expr": pred_expr,
        "phi_expr": phi_expr,
    })
    pred_df.to_csv(os.path.join(args.out_dir, "dual_oof_predictions.csv"), index=False)

    rms_b = compute_site_rms(encoder.single_vocab, coef_bind).rename(columns={"rms": "rms_bind"})
    rms_e = compute_site_rms(encoder.single_vocab, coef_expr).rename(columns={"rms": "rms_expr"})
    site_df = pd.merge(rms_b[["site", "rms_bind"]], rms_e[["site", "rms_expr"]], on="site", how="inner")

    z_b, z_e, s_score = compute_dual_phenotype_scores(
        site_df["rms_bind"].values, site_df["rms_expr"].values
    )
    site_df["z_bind"] = z_b
    site_df["z_expr"] = z_e
    site_df["dual_score"] = s_score

    top_thresh = float(np.percentile(s_score, 95))
    site_df["tag"] = np.where(site_df["dual_score"] >= top_thresh, "Dual-Regulatory", "Standard")

    if args.pdb and os.path.exists(args.pdb):
        min_dists = compute_interface_min_dist(args.pdb, args.target_chain, args.receptor_chain)
        site_df["interface_min_dist"] = site_df["site"].map(min_dists)
        site_df["is_interface"] = site_df["interface_min_dist"] <= args.interface_cutoff

    site_df = site_df.sort_values("dual_score", ascending=False).reset_index(drop=True)
    site_df.to_csv(os.path.join(args.out_dir, "site_dual_scores.csv"), index=False)

    print("Binding CV:", m_bind)
    print("Expression CV:", m_expr)
    print("Top 5 dual-regulatory sites:")
    print(site_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
