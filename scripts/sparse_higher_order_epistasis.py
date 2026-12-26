import argparse
import itertools
import os
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from deepvirus3 import apply_qc_and_ivw, parse_mutations, SumOfTwoSigmoids


def build_higher_order_matrix(mut_strings, max_order: int = 4, min_count: int = 3):
    term_counts = {}
    parsed_list = []
    for s in mut_strings:
        muts = parse_mutations(s)
        keys = sorted(list({f"{wt}{pos}{mt}" for wt, pos, mt in muts}))
        parsed_list.append(keys)
        upper = min(len(keys), max_order)
        for order in range(1, upper + 1):
            for comb in itertools.combinations(keys, order):
                term_counts[comb] = term_counts.get(comb, 0) + 1

    vocab = {}
    orders = []
    idx = 0
    for comb in sorted(term_counts.keys(), key=lambda c: (len(c), c)):
        if len(comb) == 1 or term_counts[comb] >= min_count:
            vocab[comb] = idx
            orders.append(len(comb))
            idx += 1

    rows, cols, data = [], [], []
    for r_idx, keys in enumerate(parsed_list):
        upper = min(len(keys), max_order)
        for order in range(1, upper + 1):
            for comb in itertools.combinations(keys, order):
                if comb in vocab:
                    rows.append(r_idx)
                    cols.append(vocab[comb])
                    data.append(1.0)

    X = sparse.csr_matrix((data, (rows, cols)), shape=(len(mut_strings), len(vocab)), dtype=np.float64)
    return X, vocab, np.asarray(orders, dtype=np.int32)


def main():
    parser = argparse.ArgumentParser(description="Sparse Higher-Order Epistasis Analysis")
    parser.add_argument("--dms_csv", type=str, required=True)
    parser.add_argument("--max_order", type=int, default=4)
    parser.add_argument("--min_count", type=int, default=3)
    parser.add_argument("--ridge_alpha", type=float, default=1.5)
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--out_dir", type=str, default="outputs/higher_order")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    raw_df = pd.read_csv(args.dms_csv)
    qc_df, _ = apply_qc_and_ivw(raw_df)

    muts = qc_df["aa_substitutions"].tolist()
    y = qc_df["y_ivw"].values
    w = qc_df["weight_ivw"].values

    X, vocab, orders = build_higher_order_matrix(muts, max_order=args.max_order, min_count=args.min_count)
    inv_vocab = {idx: "+".join(comb) for comb, idx in vocab.items()}

    ridge = Ridge(alpha=args.ridge_alpha, solver="lsqr", random_state=42)
    ridge.fit(X, y, sample_weight=w)
    phi = ridge.predict(X)

    g_map = SumOfTwoSigmoids()
    g_map.fit(phi, y, sample_weight=w)
    y_global = g_map.predict(phi)

    coefs = ridge.coef_
    coef_df = pd.DataFrame({
        "term": [inv_vocab[i] for i in range(len(coefs))],
        "order": orders,
        "coef": coefs,
        "abs_coef": np.abs(coefs),
    }).sort_values("abs_coef", ascending=False).reset_index(drop=True)
    coef_df.head(args.top_k).to_csv(os.path.join(args.out_dir, "top_sparse_coefficients.csv"), index=False)

    var_rows = []
    for k in range(1, args.max_order + 1):
        mask = orders <= k
        if not np.any(mask):
            continue
        Xk = X[:, mask]
        rk = Ridge(alpha=args.ridge_alpha, solver="lsqr", random_state=42)
        rk.fit(Xk, y, sample_weight=w)
        r2_lin = float(r2_score(y, rk.predict(Xk)))
        var_rows.append({"max_order": k, "n_terms": int(np.sum(mask)), "linear_R2": r2_lin})

    var_rows.append({
        "max_order": args.max_order,
        "n_terms": int(X.shape[1]),
        "linear_R2": float(r2_score(y, y_global)),
        "note": "with_SumOfTwoSigmoids_global_epistasis",
    })
    var_df = pd.DataFrame(var_rows)
    var_df.to_csv(os.path.join(args.out_dir, "variance_decomposition.csv"), index=False)
    print(var_df.to_string(index=False))


if __name__ == "__main__":
    main()
