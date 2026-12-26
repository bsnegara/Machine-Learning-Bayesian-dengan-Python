import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from data_rawat import bangkitkan

X, y, _ = bangkitkan(n=12000, seed=1)
Xl, yl, Xu, yu = X[:8000], y[:8000], X[8000:], y[8000:]
mu, sd = Xl.mean(0), Xl.std(0)
model = {"logistik": LogisticRegression(max_iter=2000), "naive Bayes": GaussianNB()}

def reliabilitas(p, y, B=10):
    tepi = np.quantile(p, np.linspace(0, 1, B + 1))           # wadah berisi sama banyak  #<1>
    k = np.clip(np.searchsorted(tepi, p, side="right") - 1, 0, B - 1)
    rp = np.array([p[k == b].mean() for b in range(B)])
    ry = np.array([y[k == b].mean() for b in range(B)])
    n = np.bincount(k, minlength=B)
    ece = np.sum(n * np.abs(rp - ry)) / len(p)                 # expected calibration error  #<2>
    return rp, ry, ece

baris = {}
for nama, m in model.items():
    p = m.fit((Xl - mu) / sd, yl).predict_proba((Xu - mu) / sd)[:, 1]
    rp, ry, ece = reliabilitas(p, yu)
    brier = np.mean((p - yu) ** 2)                             # Brier score  #<3>
    print(f"{nama:11s}: Brier {brier:.4f} | ECE {ece:.4f} | P maks {p.max():.3f}")
    baris[nama] = (rp, ry)
np.savetxt("gambar/bab06/reliabilitas.dat", np.column_stack([*baris["logistik"], *baris["naive Bayes"]]),
           header="lp ly np ny", comments="", fmt="%.4f")
print(f"Brier model konstan (prevalensi): {np.mean((yl.mean() - yu) ** 2):.4f}")
