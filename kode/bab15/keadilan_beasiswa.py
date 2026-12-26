import numpy as np
from sklearn.linear_model import LogisticRegression
from data_beasiswa import bangkitkan

X, g, y = bangkitkan(12000, seed=1)
Xl, gl, yl, Xu, gu, yu = X[:8000], g[:8000], y[:8000], X[8000:], g[8000:], y[8000:]
m = LogisticRegression(max_iter=1000).fit(Xl, yl)    # model tidak memakai asal daerah  #<1>
p = m.predict_proba(Xu)[:, 1]
KUOTA = 800                                          # 20% pendaftar uji mendapat beasiswa

def laporan(nama, pilih):
    baris = [nama]
    for k in [0, 1]:
        s = gu == k
        baris += [pilih[s].mean(), pilih[s & (yu == 1)].mean()]   # laju terpilih, TPR  #<2>
    print(f"{baris[0]:24s} {baris[1]:6.3f} {baris[2]:6.3f}   {baris[3]:6.3f} {baris[4]:6.3f}"
          f"  lulus/penerima {yu[pilih].mean():.3f}")

print("kalibrasi per kelompok (rerata prediksi vs frekuensi lulus):")
for k, nama in [(0, "kota"), (1, "3T  ")]:
    s = gu == k
    print(f"  {nama}: prediksi {p[s].mean():.3f}, sebenarnya {yu[s].mean():.3f}")   #<3>
print(f"{'aturan seleksi':24s} {'kota: terpilih  TPR':>19s}   {'3T: terpilih  TPR':>17s}")
laporan("peringkat peluang", p >= np.sort(p)[-KUOTA])
laporan("peringkat nilai tes", Xu[:, 0] >= np.sort(Xu[:, 0])[-KUOTA])

def ambang_sama_tpr(p, target):                      # ambang per kelompok  #<4>
    t = np.zeros(len(p))
    for k in [0, 1]:
        s = gu == k
        t[s] = np.quantile(p[s & (yu == 1)], 1 - target)
    return p >= t
lo, hi = 0.0, 1.0
for _ in range(40):                                  # bagi dua: TPR yang pas kuota
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if ambang_sama_tpr(p, mid).sum() < KUOTA else (lo, mid)
laporan("TPR disamakan", ambang_sama_tpr(p, lo))
Xl2, Xu2 = np.column_stack([Xl, gl]), np.column_stack([Xu, gu])   # + asal daerah  #<5>
m2 = LogisticRegression(max_iter=1000).fit(Xl2, yl)
p2 = m2.predict_proba(Xu2)[:, 1]
laporan("model + asal daerah", p2 >= np.sort(p2)[-KUOTA])
print("kalibrasi model + asal daerah: " + ", ".join(
      f"{n} {p2[gu == k].mean():.3f} vs {yu[gu == k].mean():.3f}"
      for k, n in [(0, "kota"), (1, "3T")]))
