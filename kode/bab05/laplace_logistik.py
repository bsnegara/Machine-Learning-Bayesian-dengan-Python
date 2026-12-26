import numpy as np
from data_mahasiswa import bangkitkan

X, y = bangkitkan(n=80, seed=3)                     # angkatan kecil: 80 mahasiswa
X = X[:, :2]; mu, sd = X.mean(0), X.std(0)
Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
alpha = 1.0                                         # prior w ~ N(0, I)  #<1>
sig = lambda a: 1 / (1 + np.exp(-a))

w = np.zeros(3)
for _ in range(50):                                 # cari MAP dengan Newton
    p = sig(Z @ w)
    g = Z.T @ (p - y) + alpha * w
    H = Z.T @ (Z * (p * (1 - p))[:, None]) + alpha * np.eye(3)
    w -= np.linalg.solve(H, g)
S = np.linalg.inv(H)                                # aproksimasi Laplace: N(w_MAP, H^-1)  #<2>
print("w_MAP =", np.round(w, 3), "| sd =", np.round(np.sqrt(np.diag(S)), 3))

rng = np.random.default_rng(0)
W = rng.multivariate_normal(w, S, 20_000)           # sampel posterior aproksimasi
calon = {"tipikal (IPK 3,0; hadir 85%)": (3.0, 0.85),
         "di tepi data (IPK 2,0; hadir 60%)": (2.0, 0.60),
         "jauh di luar (IPK 1,2; hadir 35%)": (1.2, 0.35)}
for nama, x in calon.items():
    z = np.r_[1, (np.array(x) - mu) / sd]
    p_map = sig(z @ w)                              # plug-in MAP  #<3>
    p_mc = sig(W @ z).mean()                        # rata-rata posterior (Monte Carlo)
    s2 = z @ S @ z
    p_probit = sig(z @ w / np.sqrt(1 + np.pi * s2 / 8))   # aproksimasi probit  #<4>
    print(f"{nama:34s}: MAP {p_map:.3f} | Bayes MC {p_mc:.3f} | probit {p_probit:.3f}")

# kontur 0,5 dan 0,9 untuk gambar (MAP vs Bayes)
g1, g2 = np.meshgrid(np.linspace(1.0, 4.0, 121), np.linspace(0.3, 1.0, 121))
Zg = np.column_stack([np.ones(g1.size), (g1.ravel() - mu[0]) / sd[0], (g2.ravel() - mu[1]) / sd[1]])
a = Zg @ w; s2 = np.einsum("ij,jk,ik->i", Zg, S, Zg)
pb = sig(a / np.sqrt(1 + np.pi * s2 / 8)).reshape(g1.shape); pm = sig(a).reshape(g1.shape)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for nama, P in [("map", pm), ("bayes", pb)]:
    for lv in (0.5, 0.9):
        cs = plt.contour(g1, g2, P, levels=[lv])
        v = max(cs.allsegs[0], key=len)
        np.savetxt(f"gambar/bab05/kontur-{nama}-{int(lv*10)}.dat", v, header="x y", comments="", fmt="%.4f")
np.savetxt("gambar/bab05/titik.dat", np.column_stack([X, y]), header="ipk hadir y", comments="", fmt="%.4f")
