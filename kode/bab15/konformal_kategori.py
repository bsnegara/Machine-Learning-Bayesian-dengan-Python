import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from data_hujan import bangkitkan

X, _, c = bangkitkan(9000, seed=1)
NAMA = ["kering", "ringan", "sedang", "lebat"]
m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
m.fit(X[:5000], c[:5000])
Pk, Pu = m.predict_proba(X[5000:7000]), m.predict_proba(X[7000:])
ck, cu = c[5000:7000], c[7000:]
print(f"akurasi tebakan tunggal: {np.mean(Pu.argmax(1) == cu):.3f}")
for alpha in [0.2, 0.1, 0.05]:
    skor = 1 - Pk[np.arange(len(ck)), ck]            # skor ketidaksesuaian  #<1>
    n = len(skor)
    q = np.quantile(skor, np.ceil((n + 1) * (1 - alpha)) / n, method="higher")
    himpunan = Pu >= 1 - q                           # kategori yang masuk akal  #<2>
    cakup = himpunan[np.arange(len(cu)), cu]
    ukuran = himpunan.sum(1)
    print(f"target {1 - alpha:.0%}: cakupan {cakup.mean():.3f}, "
          f"rerata ukuran {ukuran.mean():.2f}, "
          f"ukuran 1/2/3/4: {np.round(np.bincount(ukuran, minlength=5)[1:] / len(cu), 2)}")
    if alpha == 0.1: q90 = q
print("cakupan per kategori pada target 90%:")
h90 = Pu >= 1 - q90
for i in range(4):                                   # cakupan bersyarat kelas  #<3>
    k = cu == i
    print(f"  {NAMA[i]:6s} (n={k.sum():4d}): cakupan {h90[k, i].mean():.3f}, "
          f"rerata ukuran {h90[k].sum(1).mean():.2f}")
