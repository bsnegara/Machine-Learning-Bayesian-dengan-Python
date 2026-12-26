import numpy as np
from scipy.stats import norm
from data_aktivitas import bangkitkan, A as A_benar, MU as MU_benar

x, _ = bangkitkan(T=3000, seed=1)                     # rekaman tanpa label
T, K, D = len(x), 3, 2
rng = np.random.default_rng(0)
A = np.full((K, K), 0.1) + 0.7 * np.eye(K); A /= A.sum(1, keepdims=True)
mu = x[rng.choice(T, K, replace=False)]; sd = np.tile(x.std(0), (K, 1)); pi0 = np.full(K, 1 / K)
for it in range(100):
    B = np.prod(norm.pdf(x[:, None, :], mu[None], sd[None]), axis=2) + 1e-300
    alfa = np.zeros((T, K)); c = np.zeros(T)
    alfa[0] = pi0 * B[0]; c[0] = alfa[0].sum(); alfa[0] /= c[0]
    for t in range(1, T):
        alfa[t] = (alfa[t-1] @ A) * B[t]; c[t] = alfa[t].sum(); alfa[t] /= c[t]
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[t+1] * beta[t+1]) / c[t+1]
    g = alfa * beta                                   # langkah E: gamma dan xi  #<1>
    xi = alfa[:-1, :, None] * A[None] * (B[1:] * beta[1:])[:, None, :] / c[1:, None, None]
    pi0 = g[0]                                        # langkah M  #<2>
    A = xi.sum(0) / xi.sum(0).sum(1, keepdims=True)
    mu = (g.T @ x) / g.sum(0)[:, None]
    sd = np.sqrt((g.T @ x**2) / g.sum(0)[:, None] - mu**2)
    if it in (0, 5, 20, 99):
        print(f"iterasi {it:2d}: log-likelihood {np.log(c).sum():9.1f}")
urut = np.argsort(mu[:, 0]); urut_b = np.argsort(MU_benar[:, 0])   # samakan urutan keadaan  #<3>
print("diagonal A taksiran:", np.round(np.diag(A[np.ix_(urut, urut)]), 3))
print("diagonal A benar   :", np.round(np.diag(A_benar[np.ix_(urut_b, urut_b)]), 3))
print("rerata magnitudo taksiran:", np.round(mu[urut, 0], 2), "| benar:", np.round(MU_benar[urut_b, 0], 2))
