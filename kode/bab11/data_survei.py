"""Data sintetis survei kepuasan layanan publik: 12 butir skala 1-5 yang
dibangkitkan dari 3 faktor laten (kecepatan, keramahan, kejelasan informasi)."""
import numpy as np

BUTIR = ["antre", "proses", "tepat_waktu", "online",         # kecepatan
         "sapa", "sabar", "sopan", "bantu",                  # keramahan
         "syarat", "biaya", "papan_info", "jelas_alur"]      # kejelasan

def bangkitkan(n=800, seed=0):
    rng = np.random.default_rng(seed)
    kelompok = rng.choice(3, n, p=[0.4, 0.35, 0.25])        # tiga jenis kantor layanan
    pusat = np.array([[0.6, 0.3, 0.2], [-0.5, 0.4, -0.4], [-0.2, -0.8, 0.5]])
    F = pusat[kelompok] + rng.normal(0, 0.7, (n, 3))        # skor faktor laten
    W = np.zeros((12, 3))
    W[0:4, 0] = [0.9, 0.8, 0.85, 0.6]; W[4:8, 1] = [0.8, 0.9, 0.85, 0.7]
    W[8:12, 2] = [0.85, 0.7, 0.8, 0.9]; W[3, 2] = 0.3        # "online" juga soal kejelasan
    psi = np.random.default_rng(99).uniform(0.25, 0.6, 12)    # derau khas tiap butir (tetap)
    Z = F @ W.T + rng.normal(0, 1, (n, 12)) * np.sqrt(psi)
    X = np.clip(np.round(3.2 + 1.0 * Z), 1, 5)                # skala Likert 1-5
    return X, kelompok
