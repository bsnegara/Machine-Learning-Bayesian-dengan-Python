"""Data sintetis: pengamatan harian stasiun cuaca dan curah hujan esok hari."""
import numpy as np

def bangkitkan(N, seed=0):
    rng = np.random.default_rng(seed)
    lembap = rng.uniform(55, 100, N)                 # kelembapan relatif (%)
    tekanan = rng.normal(1009, 2.5, N)               # tekanan udara (hPa)
    awan = np.clip(rng.normal(0.02 * (lembap - 55), 0.25), 0, 1)   # tutupan awan, berkorelasi
    angin = rng.gamma(2, 2, N)                       # kecepatan angin (m/s)
    hujan_kemarin = rng.uniform(size=N) < 0.25 + 0.4 * awan
    musim = rng.uniform(size=N) < 0.5                # 1 = musim hujan
    z = (-8.0 + 0.09 * lembap - 0.3 * (tekanan - 1009) + 2.0 * awan
         + 0.6 * hujan_kemarin + 1.2 * musim + rng.normal(0, 0.6, N))
    mm = np.where(rng.uniform(size=N) < 1 / (1 + np.exp(-z)), rng.gamma(1.4, 9 + 6 * musim), 0)
    lembap_pagi = lembap + rng.normal(0, 3, N)       # sensor yang saling berkorelasi kuat
    titik_embun = 0.3 * lembap + rng.normal(0, 1, N)
    awan_satelit = np.clip(awan + rng.normal(0, 0.08, N), 0, 1)
    X = np.column_stack([lembap, lembap_pagi, titik_embun, tekanan, awan, awan_satelit,
                         angin, hujan_kemarin, musim])
    kategori = np.digitize(mm, [0.5, 20, 50])        # 0 kering, 1 ringan, 2 sedang, 3 lebat
    return X, mm, kategori
