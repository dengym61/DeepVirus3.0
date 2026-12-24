import numpy as np
from scipy.optimize import curve_fit
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor


class SumOfTwoSigmoids:
    """
    Stage 2 Global Nonlinear Mapping:
    g(phi) = L1 / (1 + exp(-k1 * (phi - c1))) + L2 / (1 + exp(-k2 * (phi - c2))) + b
    Decouples protein folding/expression threshold (c1) and receptor saturation (c2).
    """

    def __init__(self, method: str = "trf", max_nfev: int = 5000):
        self.method = method
        self.max_nfev = max_nfev
        self.params_ = None

    @staticmethod
    def _func(phi, b, L1, k1, c1, L2, k2, c2):
        z1 = np.clip(-k1 * (phi - c1), -50.0, 50.0)
        z2 = np.clip(-k2 * (phi - c2), -50.0, 50.0)
        return b + L1 / (1.0 + np.exp(z1)) + L2 / (1.0 + np.exp(z2))

    def fit(self, phi: np.ndarray, y: np.ndarray, sample_weight: np.ndarray = None):
        y_min, y_max = float(np.percentile(y, 2)), float(np.percentile(y, 98))
        span = max(y_max - y_min, 0.5)
        p_lo, p_hi = float(np.percentile(phi, 20)), float(np.percentile(phi, 80))

        p0 = [y_min, 0.5 * span, 2.0, p_lo, 0.5 * span, 2.0, p_hi]
        bounds = (
            [y_min - 5.0, 0.0, 0.05, np.min(phi) - 5.0, 0.0, 0.05, np.min(phi) - 5.0],
            [y_max + 2.0, span * 3.0, 25.0, np.max(phi) + 5.0, span * 3.0, 25.0, np.max(phi) + 5.0],
        )

        sigma = None
        if sample_weight is not None:
            w = np.clip(sample_weight, 1e-6, None)
            sigma = 1.0 / np.sqrt(w)

        try:
            popt, _ = curve_fit(
                self._func,
                phi,
                y,
                p0=p0,
                sigma=sigma,
                bounds=bounds,
                method=self.method,
                maxfev=self.max_nfev,
            )
            self.params_ = popt
        except Exception:
            self.params_ = np.array(p0, dtype=np.float64)
        return self

    def predict(self, phi: np.ndarray) -> np.ndarray:
        if self.params_ is None:
            raise RuntimeError("SumOfTwoSigmoids must be fitted before predict.")
        return self._func(phi, *self.params_)


class DeepVirus3Model:
    """
    DeepVirus 3.0 Three-Stage Decoupled Inference Framework:
      Stage 1: PLM-prior regularized Ridge regression -> latent additive trait phi
      Stage 2: Sum-of-Two-Sigmoids global nonlinear mapping -> g(phi)
      Stage 3: IVW-weighted HGBR orthogonal residual enhancement -> f_res
    """

    def __init__(
        self,
        gamma_prior: float = 0.35,
        ridge_alpha: float = 1.5,
        hgbr_params: dict = None,
        random_seed: int = 42,
    ):
        self.gamma_prior = gamma_prior
        self.ridge_alpha = ridge_alpha
        self.random_seed = random_seed
        default_hgbr = {
            "max_iter": 120,
            "max_depth": 4,
            "learning_rate": 0.05,
            "l2_regularization": 2.0,
            "random_state": random_seed,
        }
        if hgbr_params:
            default_hgbr.update(hgbr_params)
        self.hgbr_params = default_hgbr

        self.ridge_ = None
        self.prior_vec_ = None
        self.global_map_ = SumOfTwoSigmoids()
        self.residual_hgbr_ = None

    def fit(self, X_sparse, dense_meta, y, prior_vec=None, sample_weight=None):
        n_features = X_sparse.shape[1]
        if prior_vec is None:
            self.prior_vec_ = np.zeros(n_features, dtype=np.float64)
        else:
            self.prior_vec_ = np.asarray(prior_vec, dtype=np.float64)

        # Stage 1: Evolution-prior regularized Ridge (shift target by gamma * X @ prior)
        prior_contrib = self.gamma_prior * X_sparse.dot(self.prior_vec_)
        y_shifted = y - prior_contrib

        self.ridge_ = Ridge(alpha=self.ridge_alpha, solver="lsqr", random_state=self.random_seed)
        self.ridge_.fit(X_sparse, y_shifted, sample_weight=sample_weight)

        phi_train = self.predict_latent(X_sparse)

        # Stage 2: Sum-of-Two-Sigmoids global nonlinear mapping
        self.global_map_.fit(phi_train, y, sample_weight=sample_weight)
        g_train = self.global_map_.predict(phi_train)

        # Stage 3: IVW-weighted HGBR orthogonal residual enhancement
        residual = y - g_train
        res_features = np.column_stack([phi_train, dense_meta])
        self.residual_hgbr_ = HistGradientBoostingRegressor(**self.hgbr_params)
        self.residual_hgbr_.fit(res_features, residual, sample_weight=sample_weight)
        return self

    def predict_latent(self, X_sparse) -> np.ndarray:
        return self.ridge_.predict(X_sparse) + self.gamma_prior * X_sparse.dot(self.prior_vec_)

    def predict(self, X_sparse, dense_meta, use_residual: bool = True) -> np.ndarray:
        phi = self.predict_latent(X_sparse)
        g_pred = self.global_map_.predict(phi)
        if not use_residual or self.residual_hgbr_ is None:
            return g_pred
        res_features = np.column_stack([phi, dense_meta])
        return g_pred + self.residual_hgbr_.predict(res_features)

    def get_effective_coefficients(self) -> np.ndarray:
        return self.ridge_.coef_ + self.gamma_prior * self.prior_vec_
