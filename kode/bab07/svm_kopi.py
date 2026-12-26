import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from data_kopi import bangkitkan

X, y = bangkitkan()
mu, sd = X[:400].mean(0), X[:400].std(0)
Z = (X - mu) / sd
Zl, yl, Zu, yu = Z[:400], y[:400], Z[400:], y[400:]
print(f"proporsi lolos mutu: {y.mean():.2f}")

# 1) SVM linear dari nol: Pegasos (subgradien hinge loss)          #<1>
s = 2 * yl - 1                                     # label -1/+1
A = np.column_stack([Zl, np.ones(len(Zl))])        # kolom 1 untuk bias
w = np.zeros(4); lam = 0.01
rng = np.random.default_rng(0)
for it in range(1, 20001):
    i = rng.integers(len(s)); eta = 1 / (lam * it)
    w *= 1 - eta * lam                             # suku regularisasi
    if s[i] * (A[i] @ w) < 1:                      # titik di dalam margin  #<2>
        w += eta * s[i] * A[i]
benar = ((np.column_stack([Zu, np.ones(len(Zu))]) @ w > 0) == yu).mean()
print(f"Pegasos linear  : akurasi uji {benar:.3f}")

# 2) SVM kernel RBF dengan C dan gamma dipilih lewat validasi silang  #<3>
grid = GridSearchCV(SVC(kernel="rbf"), {"C": [0.1, 1, 10, 100], "gamma": [0.03, 0.1, 0.3, 1]}, cv=5)
grid.fit(Zl, yl)
m = grid.best_estimator_
print(f"SVM RBF         : akurasi uji {m.score(Zu, yu):.3f} (C={m.C}, gamma={m.gamma})")
lin = SVC(kernel="linear", C=1).fit(Zl, yl)
print(f"SVM linear (SVC): akurasi uji {lin.score(Zu, yu):.3f}")
print(f"vektor pendukung: RBF {m.n_support_.sum()}, linear {lin.n_support_.sum()} "
      f"dari {len(yl)}")                           #<4>

# batas keputusan pada bidang (kadar air, cacat) dengan ukuran = rerata, untuk gambar
m2 = SVC(kernel="rbf", C=m.C, gamma=m.gamma).fit(Zl[:, :2], yl)
g1, g2 = np.meshgrid(np.linspace(8, 15, 141), np.linspace(0, 25, 141))
G = (np.column_stack([g1.ravel(), g2.ravel()]) - mu[:2]) / sd[:2]
f = m2.decision_function(G).reshape(g1.shape)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for lv, nm in [(0, "0"), (-1, "m1"), (1, "p1")]:
    for j, seg in enumerate(plt.contour(g1, g2, f, levels=[lv]).allsegs[0]):
        if len(seg) > 10:
            np.savetxt(f"gambar/bab07/svm-{nm}-{j}.dat", seg, header="x y", comments="", fmt="%.3f")
sv = m2.support_
np.savetxt("gambar/bab07/kopi.dat", np.column_stack([X[:400, :2], yl, np.isin(np.arange(400), sv)]),
           header="air cacat y sv", comments="", fmt="%.3f")
