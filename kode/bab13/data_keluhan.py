"""Data sintetis: aduan warga ke kanal layanan publik kota, sebagai kantong kata."""
import numpy as np

TOPIK = {
    "air":     "air keruh mati pipa bocor tagihan meteran pdam",
    "jalan":   "jalan berlubang aspal rusak drainase genangan banjir macet",
    "sampah":  "sampah menumpuk bau truk tps angkut lalat liar",
    "lampu":   "lampu padam gelap tiang kabel pju rawan malam",
}
UMUM = "warga tolong segera sudah minggu rt mohon kami".split()

def bangkitkan(D=400, seed=21):
    rng = np.random.default_rng(seed)
    kata = sorted({w for s in TOPIK.values() for w in s.split()} | set(UMUM))
    idx = {w: i for i, w in enumerate(kata)}
    V, K = len(kata), len(TOPIK)
    beta = np.full((K, V), 0.004)
    for k, s in enumerate(TOPIK.values()):
        for w in s.split(): beta[k, idx[w]] += 1.0
        for w in UMUM: beta[k, idx[w]] += 0.5
    beta /= beta.sum(1, keepdims=True)
    theta = rng.dirichlet(np.full(K, 0.3), D)        # kebanyakan aduan didominasi 1-2 topik
    X = np.zeros((D, V), int)
    for d in range(D):
        z = rng.choice(K, rng.integers(12, 40), p=theta[d])
        for k in z: X[d, rng.choice(V, p=beta[k])] += 1
    return X, kata, theta
