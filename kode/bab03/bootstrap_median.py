import numpy as np

rng = np.random.default_rng(11)                          # data sama dengan waktu_tempuh_t.py
w = np.r_[rng.normal(52, 3, 60), rng.uniform(78, 96, 5)]

rng = np.random.default_rng(0)
B = 5000
idx = rng.integers(0, len(w), size=(B, len(w)))          # sampel ulang dengan pengembalian  #<1>
med = np.median(w[idx], axis=1)
rer = w[idx].mean(axis=1)
for nama, s in [("median", med), ("rerata", rer)]:
    lo, hi = np.percentile(s, [2.5, 97.5])               # selang persentil  #<2>
    print(f"{nama}: galat baku bootstrap {s.std():.2f}, selang 95% [{lo:.2f}, {hi:.2f}]")
