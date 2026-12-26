"""Data sintetis mahasiswa tahun pertama: fitur akademik dan status
putus kuliah (1) atau bertahan (0) di akhir tahun kedua."""
import numpy as np

NAMA = ["ipk", "hadir", "kerja", "beasiswa", "jarak"]

def bangkitkan(n=1500, seed=0, prevalensi_dasar=-1.6):
    rng = np.random.default_rng(seed)
    ipk = np.clip(rng.normal(3.0, 0.45, n), 1.0, 4.0)          # IPK semester 1
    hadir = np.clip(rng.beta(8, 1.6, n), 0.3, 1.0)              # proporsi kehadiran
    kerja = (rng.random(n) < 0.25).astype(float)                # bekerja paruh waktu
    beasiswa = (rng.random(n) < 0.2).astype(float)
    jarak = rng.gamma(2.0, 6.0, n)                              # km ke kampus
    logit = (prevalensi_dasar - 2.2 * (ipk - 3.0) - 6.0 * (hadir - 0.83)
             + 0.9 * kerja - 0.8 * beasiswa + 0.03 * (jarak - 12))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = np.column_stack([ipk, hadir, kerja, beasiswa, jarak])
    return X, y
