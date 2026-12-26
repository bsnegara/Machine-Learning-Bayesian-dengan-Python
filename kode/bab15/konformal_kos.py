import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from data_kos import bangkitkan

X, y = bangkitkan(6000, seed=1)
Xl, yl, Xk, yk, Xu, yu = X[:3000], y[:3000], X[3000:4500], y[3000:4500], X[4500:], y[4500:]
alpha = 0.1                                          # target cakupan 90%

def kuantil_konformal(skor, alpha):                  # koreksi sampel hingga  #<1>
    n = len(skor)
    return np.quantile(skor, np.ceil((n + 1) * (1 - alpha)) / n, method="higher")

f = GradientBoostingRegressor(random_state=0).fit(Xl, yl)
q = kuantil_konformal(np.abs(yk - f.predict(Xk)), alpha)   # skor: galat mutlak  #<2>
lo1, hi1 = f.predict(Xu) - q, f.predict(Xu) + q

gbk = lambda a: GradientBoostingRegressor(loss="quantile", alpha=a, random_state=0)
ql, qh = gbk(alpha / 2).fit(Xl, yl), gbk(1 - alpha / 2).fit(Xl, yl)
skor = np.maximum(ql.predict(Xk) - yk, yk - qh.predict(Xk))   # CQR  #<3>
q2 = kuantil_konformal(skor, alpha)
lo2, hi2 = ql.predict(Xu) - q2, qh.predict(Xu) + q2
lo0, hi0 = ql.predict(Xu), qh.predict(Xu)            # regresi kuantil tanpa kalibrasi

dekat = Xu[:, 0] < 1.5
print(f"{'metode':24s}{'cakupan':>9s}{'dekat':>8s}{'jauh':>8s}{'lebar (juta)':>14s}")
for nama, lo, hi in [("kuantil tanpa konformal", lo0, hi0),
                     ("konformal galat mutlak", lo1, hi1),
                     ("konformal kuantil (CQR)", lo2, hi2)]:
    ok = (yu >= lo) & (yu <= hi)                     #<4>
    print(f"{nama:24s}{ok.mean():9.3f}{ok[dekat].mean():8.3f}{ok[~dekat].mean():8.3f}"
          f"{np.mean(hi - lo):14.3f}")
g = np.linspace(0.1, 8, 80)
Xg = np.column_stack([g, np.full(80, 14), np.ones(80), np.ones(80)])
np.savetxt("gambar/bab15/kos.dat", np.column_stack([g, f.predict(Xg) - q, f.predict(Xg) + q,
           ql.predict(Xg) - q2, qh.predict(Xg) + q2]),
           header="j lo1 hi1 lo2 hi2", comments="", fmt="%.4f")
k = (Xu[:, 2] == 1) & (Xu[:, 3] == 1) & (np.abs(Xu[:, 1] - 14) < 3)
np.savetxt("gambar/bab15/kos-titik.dat", np.column_stack([Xu[k, 0], yu[k]]),
           header="j y", comments="", fmt="%.4f")
