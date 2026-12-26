"""Data sintetis beban puncak harian (MW) sebuah sistem kelistrikan kota
sebagai fungsi suhu maksimum harian dan jenis hari."""
import numpy as np

def bangkitkan(n=365, seed=0):
    rng = np.random.default_rng(seed)
    suhu = np.clip(rng.normal(32.5, 1.8, n), 27, 37.5)          # suhu maks harian (C)
    libur = rng.random(n) < 2 / 7                               # akhir pekan / libur
    beban = (610 + 14 * (suhu - 32) + 4.5 * np.maximum(suhu - 33, 0) ** 2
             - 55 * libur + rng.normal(0, 12, n))
    return suhu, libur.astype(float), beban
