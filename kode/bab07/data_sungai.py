"""Data sintetis muka air harian (meter) sebuah pos duga air sungai di
Riau selama tiga tahun. Musim hujan membuat puncak sekitar Desember.
Sensor hanya terbaca rata-rata sekali per tiga hari dan sempat mati."""
import numpy as np

def bangkitkan(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(3 * 365)                                   # hari ke-
    musim = 0.9 * np.cos(2 * np.pi * (t - 340) / 365) + 0.25 * np.cos(4 * np.pi * (t - 100) / 365)
    # gangguan halus (curah hujan lokal) lewat proses AR(1) yang dihaluskan
    e = np.zeros_like(t, dtype=float)
    for i in range(1, len(t)):
        e[i] = 0.97 * e[i - 1] + rng.normal(0, 0.06)
    tinggi = 2.6 + musim + e + 0.0004 * t
    ambil = rng.random(len(t)) < 0.33
    ambil[400:470] = False                                   # sensor mati 70 hari
    ambil[t >= 3 * 365 - 120] = False                        # 120 hari terakhir: masa depan
    y = tinggi + rng.normal(0, 0.05, len(t))
    return t[ambil].astype(float), y[ambil], t.astype(float), tinggi
