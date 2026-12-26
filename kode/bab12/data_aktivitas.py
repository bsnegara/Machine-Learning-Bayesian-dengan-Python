"""Data sintetis sensor percepatan ponsel per detik: dua fitur (rerata
magnitudo dan simpangan baku dalam jendela 1 detik) dari tiga aktivitas."""
import numpy as np

AKT = ["diam", "jalan", "motor"]
A = np.array([[0.95, 0.04, 0.01], [0.05, 0.92, 0.03], [0.01, 0.02, 0.97]])
MU = np.array([[0.10, 0.05], [1.10, 0.80], [0.80, 0.55]])
SD = np.array([[0.08, 0.04], [0.35, 0.30], [0.30, 0.25]])

def bangkitkan(T=1200, seed=0):
    rng = np.random.default_rng(seed)
    z = np.zeros(T, int)
    for t in range(1, T):
        z[t] = rng.choice(3, p=A[z[t - 1]])
    x = MU[z] + SD[z] * rng.normal(size=(T, 2))
    return x, z
