"""Data sintetis pelanggan toko daring dalam ruang (log recency, log frequency,
log monetary). Empat segmen tersembunyi dengan ukuran dan bentuk berbeda."""
import numpy as np

SEGMEN = ["setia", "baru", "musiman", "tidur"]

def bangkitkan(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    pi = np.array([0.20, 0.30, 0.25, 0.25])
    mu = np.array([[1.0, 2.8, 13.6], [1.6, 0.6, 12.0], [3.2, 1.6, 12.9], [4.8, 0.9, 12.3]])
    sd = np.array([[0.5, 0.35, 0.45], [0.6, 0.35, 0.6], [0.45, 0.4, 0.5], [0.35, 0.45, 0.6]])
    rho = [0.0, 0.5, -0.4, 0.0]                          # korelasi recency-monetary
    z = rng.choice(4, n, p=pi)
    X = np.empty((n, 3))
    for k in range(4):
        m = z == k
        C = np.diag(sd[k] ** 2); C[0, 2] = C[2, 0] = rho[k] * sd[k, 0] * sd[k, 2]
        X[m] = rng.multivariate_normal(mu[k], C, m.sum())
    return X, z
