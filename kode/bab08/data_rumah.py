"""Data sintetis harga rumah tapak (juta rupiah) di sebuah kota menengah."""
import numpy as np

NAMA = ["luas_tanah", "luas_bangunan", "jarak_pusat", "umur", "lebar_jalan", "rawan_banjir"]

def bangkitkan(n=2500, seed=0):
    rng = np.random.default_rng(seed)
    tanah = rng.gamma(4.0, 40.0, n) + 60                  # m2
    bangunan = np.clip(tanah * rng.uniform(0.4, 1.1, n), 36, None)
    jarak = rng.gamma(2.0, 4.0, n)                        # km ke pusat kota
    umur = rng.integers(0, 35, n)                         # tahun
    jalan = rng.choice([3, 4, 6, 8, 12], n, p=[.25, .3, .25, .12, .08])   # meter
    banjir = (rng.random(n) < 0.18).astype(float)
    harga_m2_tanah = 3.2 * np.exp(-jarak / 9) * (1 + 0.04 * (jalan - 4))  # juta/m2
    nilai = (harga_m2_tanah * tanah + 2.8 * bangunan * (1 - 0.012 * umur)) * (1 - 0.22 * banjir)
    harga = nilai * np.exp(rng.normal(0, 0.15, n))        # derau multiplikatif
    X = np.column_stack([tanah, bangunan, jarak, umur, jalan, banjir])
    return X, harga
