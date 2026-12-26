import numpy as np
from scipy.stats import multivariate_normal as mvn
from sklearn.mixture import GaussianMixture
from data_rfm import bangkitkan

X, z = bangkitkan()
N, D = X.shape; K = 4
rng = np.random.default_rng(1)
mu = X[rng.choice(N, K, replace=False)]               # inisialisasi dari data
S = np.array([np.cov(X.T)] * K); pi = np.full(K, 1 / K)
ll_lama = -np.inf
for it in range(500):
    # Langkah E: responsibility r_nk = P(z_n = k | x_n)            #<1>
    logp = np.column_stack([np.log(pi[k]) + mvn.logpdf(X, mu[k], S[k]) for k in range(K)])
    ll = np.logaddexp.reduce(logp, axis=1)
    r = np.exp(logp - ll[:, None])
    # Langkah M: perbarui parameter dengan bobot responsibility      #<2>
    Nk = r.sum(0); pi = Nk / N
    mu = (r.T @ X) / Nk[:, None]
    for k in range(K):
        d = X - mu[k]
        S[k] = (r[:, k, None] * d).T @ d / Nk[k] + 1e-6 * np.eye(D)
    if it % 20 == 0 or ll.sum() - ll_lama < 1e-6:
        print(f"iterasi {it:3d}: log-likelihood {ll.sum():9.2f}")   #<3>
    if ll.sum() - ll_lama < 1e-6:
        break
    ll_lama = ll.sum()
sk = GaussianMixture(4, covariance_type="full", n_init=5, random_state=0).fit(X)
print(f"scikit-learn   : log-likelihood {sk.score(X) * N:9.2f}")
urut = np.argsort(mu[:, 0])
print("bobot:", np.round(pi[urut], 3), "| rerata log recency:", np.round(mu[urut, 0], 2))
ragu = r.max(1) < 0.7                                  # pelanggan di perbatasan segmen  #<4>
print(f"pelanggan dengan responsibility maksimum < 0.7: {ragu.sum()} dari {N}")

# elips 2 simpangan baku pada bidang (recency, monetary) untuk gambar
t = np.linspace(0, 2 * np.pi, 80)
with open("gambar/bab10/elips.dat", "w") as f:
    f.write("x y\n")
    for k in urut:
        C2 = S[k][np.ix_([0, 2], [0, 2])]; w, V = np.linalg.eigh(C2)
        E = mu[k][[0, 2]] + (V @ (2 * np.sqrt(w)[:, None] * np.vstack([np.cos(t), np.sin(t)]))).T
        for a, b in E: f.write(f"{a:.3f} {b:.3f}\n")
        f.write("\n")
np.savetxt("gambar/bab10/rfm.dat", np.column_stack([X[:, 0], X[:, 2], r.max(1)]), header="r m rmax",
           comments="", fmt="%.3f")
