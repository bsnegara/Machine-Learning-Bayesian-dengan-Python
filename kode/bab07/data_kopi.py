"""Data sintetis sampel biji kopi hijau: lolos mutu spesialti (1) atau tidak (0)
berdasarkan kadar air (%) dan nilai cacat per 300 g, plus ukuran biji."""
import numpy as np

def bangkitkan(n=600, seed=0):
    rng = np.random.default_rng(seed)
    air = rng.normal(11.5, 1.2, n)                       # kadar air (%)
    cacat = rng.gamma(2.0, 3.0, n)                       # nilai cacat
    ukuran = rng.normal(16, 1.3, n)                      # ukuran saringan
    # mutu baik bila kadar air di "jendela" 10-12,5% DAN cacat sedikit: batas tidak linear
    skor = (2.2 - 1.3 * (air - 11.2) ** 2 - 0.32 * cacat + 0.25 * (ukuran - 16)
            + rng.normal(0, 0.6, n))
    y = (skor > 0).astype(int)
    return np.column_stack([air, cacat, ukuran]), y
