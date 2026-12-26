import numpy as np
from sklearn.linear_model import LogisticRegression
from data_mahasiswa import bangkitkan

Xa, ya = bangkitkan(n=3000, seed=1)                         # kampus A (data latih)
Xb, yb = bangkitkan(n=3000, seed=2, prevalensi_dasar=-0.4)  # kampus B: angka putus lebih tinggi  #<1>
m = LogisticRegression(max_iter=2000).fit(Xa, ya)
pa, pb = ya.mean(), yb.mean()
print(f"prevalensi: kampus A {pa:.3f}, kampus B {pb:.3f}")

q = m.predict_proba(Xb)[:, 1]                               # model kampus A dipakai di B
odds = q / (1 - q) * (pb / (1 - pb)) / (pa / (1 - pa))      # koreksi rasio odds prior  #<2>
q2 = odds / (1 + odds)
for nama, p in [("tanpa koreksi", q), ("dengan koreksi", q2)]:
    ll = -np.mean(yb * np.log(p) + (1 - yb) * np.log(1 - p))
    print(f"{nama:15s}: rerata P(putus) {p.mean():.3f} | log loss {ll:.4f}")
