import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from data_rawat import bangkitkan

X, y, _ = bangkitkan()
Xl, yl, Xu, yu = X[:3000], y[:3000], X[3000:], y[3000:]
mu, sd = Xl.mean(0), Xl.std(0)
lengkap = LogisticRegression(max_iter=2000).fit((Xl - mu) / sd, yl)
ringkas = LogisticRegression(max_iter=2000).fit(((Xl - mu) / sd)[:, [0, 3]], yl)   # umur & IGD saja
s1 = lengkap.predict_proba((Xu - mu) / sd)[:, 1]
s2 = ringkas.predict_proba(((Xu - mu) / sd)[:, [0, 3]])[:, 1]
print(f"AUC lengkap {roc_auc_score(yu, s1):.4f} | ringkas {roc_auc_score(yu, s2):.4f}")

rng = np.random.default_rng(0)
d = []
for _ in range(2000):
    i = rng.integers(0, len(yu), len(yu))           # sampel ulang PASIEN yang sama untuk kedua model  #<1>
    if yu[i].min() == yu[i].max():
        continue
    d.append(roc_auc_score(yu[i], s1[i]) - roc_auc_score(yu[i], s2[i]))
d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
print(f"selisih AUC: {d.mean():+.4f}, selang 95% [{lo:+.4f}, {hi:+.4f}], "
      f"P(selisih <= 0) = {np.mean(d <= 0):.3f}")    #<2>
