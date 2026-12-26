"""Data sintetis: pendaftar beasiswa dari sekolah di kota dan di daerah 3T.
Kemampuan sebenarnya sama sebarannya; nilai tes daerah 3T lebih rendah karena
akses bimbingan belajar, dan angka lulus tepat waktu dipengaruhi juga oleh dukungan."""
import numpy as np

def bangkitkan(N, seed=0):
    rng = np.random.default_rng(seed)
    t3 = rng.uniform(size=N) < 0.35                  # 1 = sekolah di daerah 3T
    mampu = rng.normal(0, 1, N)                      # tidak teramati
    tes = 60 + 10 * mampu - 7 * t3 + rng.normal(0, 6, N)
    rapor = 80 + 4 * mampu + rng.normal(0, 4, N)
    organisasi = rng.poisson(1.2 - 0.5 * t3)
    z = -0.2 + 1.4 * mampu - 0.3 * t3 + rng.normal(0, 0.5, N)
    lulus = rng.uniform(size=N) < 1 / (1 + np.exp(-z))   # lulus tepat waktu
    return np.column_stack([tes, rapor, organisasi]), t3, lulus.astype(int)
