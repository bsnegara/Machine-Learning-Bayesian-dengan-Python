"""Data sintetis: harga sewa kamar kos per bulan di sekitar kampus."""
import numpy as np

def bangkitkan(N, seed=0):
    rng = np.random.default_rng(seed)
    jarak = rng.gamma(2.0, 1.2, N)                   # jarak ke kampus (km)
    luas = rng.uniform(8, 24, N)                     # luas kamar (m2)
    ac = rng.uniform(size=N) < 0.45
    km_dalam = rng.uniform(size=N) < 0.55
    dasar = 0.55 + 0.035 * luas + 0.35 * ac + 0.2 * km_dalam + 0.6 * np.exp(-jarak / 1.2)
    sebar = 0.06 + 0.12 * np.exp(-jarak / 1.5) + 0.08 * ac   # dekat kampus: harga sangat beragam
    harga = dasar * np.exp(rng.normal(0, 1, N) * sebar / dasar * 2.2)
    return np.column_stack([jarak, luas, ac, km_dalam]), harga   # harga dalam juta rupiah
