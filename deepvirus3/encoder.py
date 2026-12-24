import re
import numpy as np
import pandas as pd
from scipy import sparse

MUT_PATTERN = re.compile(r"^([A-Za-z*])(\d+)([A-Za-z*])$")


def parse_mutations(mut_str: str):
    if not isinstance(mut_str, str) or mut_str.strip() in ("", "WT", "wt", "wildtype"):
        return []
    tokens = re.split(r"[\s,;]+", mut_str.strip())
    parsed = []
    for tok in tokens:
        m = MUT_PATTERN.match(tok)
        if m:
            parsed.append((m.group(1), int(m.group(2)), m.group(3)))
    return parsed


class PDBStructure3D:
    """Parses C-alpha coordinates from PDB and computes 3D Euclidean contact gates."""

    def __init__(self, pdb_path: str = None, chain_id: str = "A"):
        self.ca_coords = {}
        if pdb_path is not None:
            self._load_pdb(pdb_path, chain_id)

    def _load_pdb(self, pdb_path: str, chain_id: str):
        with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    ch = line[21].strip()
                    if chain_id and ch != chain_id:
                        continue
                    try:
                        res_seq = int(line[22:26].strip())
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])
                        self.ca_coords[res_seq] = np.array([x, y, z], dtype=np.float64)
                    except ValueError:
                        continue

    def distance(self, pos_i: int, pos_j: int) -> float:
        if pos_i in self.ca_coords and pos_j in self.ca_coords:
            return float(np.linalg.norm(self.ca_coords[pos_i] - self.ca_coords[pos_j]))
        return 999.0

    def is_contact(self, pos_i: int, pos_j: int, d_cutoff: float = 10.0) -> bool:
        if not self.ca_coords:
            return abs(pos_i - pos_j) <= 5
        return self.distance(pos_i, pos_j) <= d_cutoff


class MultiScaleEncoder:
    """
    Builds sparse first-order additive features + 3D structure-gated pairwise
    epistatic features + ESM-2 3B LLR prior vector.
    """

    def __init__(
        self,
        pdb_struct: PDBStructure3D = None,
        esm_llr_map: dict = None,
        d_cutoff: float = 10.0,
        min_pair_count: int = 3,
    ):
        self.pdb_struct = pdb_struct if pdb_struct is not None else PDBStructure3D()
        self.esm_llr_map = esm_llr_map if esm_llr_map is not None else {}
        self.d_cutoff = d_cutoff
        self.min_pair_count = min_pair_count
        self.single_vocab = {}
        self.pair_vocab = {}
        self.prior_vec = None

    def fit(self, mut_strings):
        single_set = set()
        pair_counts = {}

        for s in mut_strings:
            muts = parse_mutations(s)
            keys = sorted(list({f"{wt}{pos}{mt}" for wt, pos, mt in muts}))
            pos_map = {f"{wt}{pos}{mt}": pos for wt, pos, mt in muts}
            for k in keys:
                single_set.add(k)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    p1, p2 = pos_map[keys[i]], pos_map[keys[j]]
                    if self.pdb_struct.is_contact(p1, p2, self.d_cutoff):
                        pk = (keys[i], keys[j])
                        pair_counts[pk] = pair_counts.get(pk, 0) + 1

        self.single_vocab = {k: idx for idx, k in enumerate(sorted(single_set))}
        offset = len(self.single_vocab)
        valid_pairs = sorted([pk for pk, cnt in pair_counts.items() if cnt >= self.min_pair_count])
        self.pair_vocab = {pk: offset + idx for idx, pk in enumerate(valid_pairs)}

        n_features = len(self.single_vocab) + len(self.pair_vocab)
        self.prior_vec = np.zeros(n_features, dtype=np.float64)
        for k, idx in self.single_vocab.items():
            self.prior_vec[idx] = float(self.esm_llr_map.get(k, 0.0))
        return self

    def transform(self, mut_strings):
        n_samples = len(mut_strings)
        n_features = len(self.single_vocab) + len(self.pair_vocab)
        rows, cols, data = [], [], []
        dense_meta = np.zeros((n_samples, 3), dtype=np.float64)

        for r_idx, s in enumerate(mut_strings):
            muts = parse_mutations(s)
            keys = sorted(list({f"{wt}{pos}{mt}" for wt, pos, mt in muts}))
            llr_vals = [float(self.esm_llr_map.get(k, 0.0)) for k in keys]
            dense_meta[r_idx, 0] = len(keys)
            dense_meta[r_idx, 1] = sum(llr_vals) if llr_vals else 0.0
            dense_meta[r_idx, 2] = min(llr_vals) if llr_vals else 0.0

            for k in keys:
                if k in self.single_vocab:
                    rows.append(r_idx)
                    cols.append(self.single_vocab[k])
                    data.append(1.0)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    pk = (keys[i], keys[j])
                    if pk in self.pair_vocab:
                        rows.append(r_idx)
                        cols.append(self.pair_vocab[pk])
                        data.append(1.0)

        X_sparse = sparse.csr_matrix(
            (data, (rows, cols)), shape=(n_samples, n_features), dtype=np.float64
        )
        return X_sparse, dense_meta
