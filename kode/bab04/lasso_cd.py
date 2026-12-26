import numpy as np
from sklearn.linear_model import Lasso
from data_beban import bangkitkan

suhu, libur, beban = bangkitkan(n=120, seed=8)
rng = np.random.default_rng(8)
nama = ["suhu", "suhu^2", "libur", "lembap"] + [f"acak{i}" for i in range(1, 9)]
z = (suhu - 32) / 2
lembap = rng.normal(0, 1, 120)                     # tidak memengaruhi beban
X = np.column_stack([z, z**2, libur, lembap, rng.normal(0, 1, (120, 8))])
X = (X - X.mean(0)) / X.std(0)                     # standarisasi wajib untuk lasso  #<1>
y = beban - beban.mean()

def lasso(X, y, lam, iterasi=500):
    N, D = X.shape; w = np.zeros(D)
    for _ in range(iterasi):
        for j in range(D):                         # coordinate descent  #<2>
            r = y - X @ w + X[:, j] * w[j]         # sisa tanpa fitur j
            rho = X[:, j] @ r / N
            w[j] = np.sign(rho) * max(abs(rho) - lam, 0) / (X[:, j] @ X[:, j] / N)   #<3>
    return w

w = lasso(X, y, lam=2.0)
w_sk = Lasso(alpha=2.0, fit_intercept=False).fit(X, y).coef_
print("fitur     NumPy  sklearn")
for n_, a, b in zip(nama, w, w_sk):
    print(f"{n_:8s} {a:6.2f} {b:7.2f}")
print(f"selisih maks: {np.abs(w - w_sk).max():.1e}")

lams = np.geomspace(0.05, 40, 40)                  # jalur lasso  #<4>
jalur = np.array([lasso(X, y, l, 200) for l in lams])
np.savetxt("gambar/bab04/jalur.dat", np.column_stack([lams, jalur[:, :4], np.abs(jalur[:, 4:]).max(1)]),
           header="lam suhu suhu2 libur lembap acakmaks", comments="", fmt="%.4f")
