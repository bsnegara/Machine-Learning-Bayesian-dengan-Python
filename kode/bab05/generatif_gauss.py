import numpy as np
from data_mahasiswa import bangkitkan

X, y = bangkitkan()
X = X[:, :2]                                        # IPK dan kehadiran saja
Xl, yl, Xu, yu = X[:1000], y[:1000], X[1000:], y[1000:]

def latih(Xl, yl, bersama):
    pi = np.array([np.mean(yl == k) for k in (0, 1)])            # prior kelas  #<1>
    mu = np.array([Xl[yl == k].mean(0) for k in (0, 1)])
    S = [np.cov(Xl[yl == k].T, bias=True) for k in (0, 1)]       # kovarians tiap kelas
    if bersama:                                                  # LDA: satu kovarians  #<2>
        Sb = pi[0] * S[0] + pi[1] * S[1]; S = [Sb, Sb]
    return pi, mu, S

def log_gauss(X, mu, S):
    d = X - mu; Si = np.linalg.inv(S)
    return -0.5 * np.einsum("ij,jk,ik->i", d, Si, d) - 0.5 * np.linalg.slogdet(2 * np.pi * S)[1]

def posterior(X, pi, mu, S):                                     #<3>
    la = np.column_stack([np.log(pi[k]) + log_gauss(X, mu[k], S[k]) for k in (0, 1)])
    la -= la.max(1, keepdims=True)
    p = np.exp(la); return p[:, 1] / p.sum(1)

for nama, bersama in [("LDA", True), ("QDA", False)]:
    par = latih(Xl, yl, bersama)
    p = np.clip(posterior(Xu, *par), 1e-9, 1 - 1e-9)
    ll = -np.mean(yu * np.log(p) + (1 - yu) * np.log(1 - p))     #<4>
    print(f"{nama}: akurasi {np.mean((p > 0.5) == yu):.3f} | log loss {ll:.4f} | "
          f"P(putus) rerata {p.mean():.3f}")
print(f"proporsi putus di data uji: {yu.mean():.3f}")
