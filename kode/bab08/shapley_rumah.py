import numpy as np
from itertools import combinations
from math import factorial
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from data_rumah import bangkitkan, NAMA

X, y = bangkitkan(); y = np.log(y)
model = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X[:2000], y[:2000])

imp = permutation_importance(model, X[2000:], y[2000:], n_repeats=10, random_state=0)   #<1>
print("kepentingan permutasi (kenaikan MSE):")
for j in np.argsort(-imp.importances_mean):
    print(f"  {NAMA[j]:13s} {imp.importances_mean[j]:.4f}")

latar = X[np.random.default_rng(0).choice(2000, 200, replace=False)]   # data latar
def v(S, x):                                               # nilai koalisi S  #<2>
    Z = latar.copy(); Z[:, list(S)] = x[list(S)]
    return model.predict(Z).mean()

def shapley(x):
    D = len(x); phi = np.zeros(D)
    for j in range(D):
        lain = [k for k in range(D) if k != j]
        for r in range(D):
            for S in combinations(lain, r):                # semua 2^(D-1) koalisi  #<3>
                bobot = factorial(r) * factorial(D - r - 1) / factorial(D)
                phi[j] += bobot * (v(S + (j,), x) - v(S, x))
    return phi

x = X[2005]
phi = shapley(x)
print(f"rumah #2005: prediksi {np.exp(model.predict(x[None])[0]):.0f} juta, "
      f"acuan latar {np.exp(v((), x)):.0f} juta")
for j in np.argsort(-np.abs(phi)):
    print(f"  {NAMA[j]:13s} = {x[j]:6.1f}  ->  {phi[j]:+.3f} (x{np.exp(phi[j]):.2f})")
print(f"jumlah phi {phi.sum():+.3f} = selisih log {model.predict(x[None])[0] - v((), x):+.3f}")   #<4>
urut = np.argsort(np.abs(phi))
with open("gambar/bab08/shapley.dat", "w") as f:
    f.write("i nama phi\n")
    for i, j in enumerate(urut):
        f.write(f"{i} {NAMA[j].replace('_', '-')} {phi[j]:.4f}\n")
