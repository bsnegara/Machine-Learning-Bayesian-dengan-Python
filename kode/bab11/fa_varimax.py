import numpy as np
from sklearn.decomposition import FactorAnalysis, PCA
from data_survei import bangkitkan, BUTIR

X, _ = bangkitkan(); Xu, _ = bangkitkan(n=800, seed=5)
mu = X.mean(0)

def ppca(X, q):                                      # PCA probabilistik, bentuk tertutup  #<1>
    S = np.cov(X.T, bias=True); lam, V = np.linalg.eigh(S); lam, V = lam[::-1], V[:, ::-1]
    s2 = lam[q:].mean()                              # varians derau = rerata eigen sisa
    W = V[:, :q] * np.sqrt(lam[:q] - s2)
    return W, s2

def loglik(Xn, C):
    d = Xn - mu; sign, ld = np.linalg.slogdet(C)
    return np.mean(-0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(C), d) - 0.5 * ld
                   - 0.5 * X.shape[1] * np.log(2 * np.pi))
print(" q | PPCA uji  |  FA uji")
for q in [1, 2, 3, 4, 6]:
    W, s2 = ppca(X, q)
    fa = FactorAnalysis(q, random_state=0).fit(X)    # derau berbeda per butir  #<2>
    print(f"{q:2d} | {loglik(Xu, W @ W.T + s2 * np.eye(12)):8.3f} | {fa.score(Xu):8.3f}")

def varimax(L, iterasi=100):                          # rotasi agar muatan "jarang"  #<3>
    p, k = L.shape; R = np.eye(k)
    for _ in range(iterasi):
        Lr = L @ R
        u, _, vt = np.linalg.svd(L.T @ (Lr**3 - Lr @ np.diag(np.sum(Lr**2, 0)) / p))
        R = u @ vt
    return L @ R
fa = FactorAnalysis(3, random_state=0).fit(X)
L = varimax(fa.components_.T)
print("muatan FA setelah varimax (|muatan| > 0.35):")
for k in range(3):
    j = np.argsort(-np.abs(L[:, k]))
    print(f"  F{k+1}: " + ", ".join(f"{BUTIR[i]}({L[i,k]:+.2f})" for i in j if abs(L[i, k]) > 0.35))
print("varians khas butir (psi):", np.round(fa.noise_variance_[:4], 2), "...")   #<4>
