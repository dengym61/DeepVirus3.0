# DeepVirus 3.0

**DeepVirus 3.0: Structure-Gated, Evolution-Informed, and Biophysical-ML Coupled Modeling of Viral Mutational Landscapes**

## Architecture Overview
DeepVirus 3.0 implements a three-stage decoupled inference pipeline strictly aligned with biophysical constraints:
1. **Experimental Quality Control & Inverse-Variance Weighting (IVW)**: Filters noisy biological replicates (`func_score_var <= 0.20`, `n_obs >= 4`) and aggregates variants via unbiased IVW.
2. **Multi-Scale Feature Encoder**: Integrates ESM-2 3B zero-shot evolutionary log-likelihood ratios (LLR) and 3D PDB C-alpha spatial contact gating (`d_ij <= 10.0 A`) to construct sparse additive and pairwise epistatic bases.
3. **Three-Stage Decoupled Inference**:
   - **Stage 1**: Evolution-prior regularized Ridge regression to infer latent additive phenotype `phi`.
   - **Stage 2**: Sum-of-Two-Sigmoids global nonlinear mapping `g(phi)` decoupling protein folding/expression threshold (`c1`) and receptor-binding saturation (`c2`).
   - **Stage 3**: Inverse-variance weighted Histogram-based Gradient Boosting Regressor (HGBR) for orthogonal residual enhancement.
4. **Mechanistic Epistasis & Multi-Phenotype Decoupling**: Bootstrap stability selection (`B=15`), domain-level epistatic interaction matrices, and dual-phenotype free-energy decoupling.

## Installation
```bash
pip install -r requirements.txt
```

## Quick Start
```bash
python run_deepvirus3.py --config config.yaml --demo
```

To run on your own DMS dataset:
```bash
python run_deepvirus3.py --config config.yaml --dms_csv path/to/dms.csv --esm_csv path/to/esm2_llr.csv --pdb path/to/structure.pdb
```
