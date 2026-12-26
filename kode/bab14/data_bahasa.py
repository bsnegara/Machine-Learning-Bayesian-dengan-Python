"""Data sintetis: pesan singkat warga dalam bahasa Indonesia, Jawa, Sunda, atau
Minang. Pesan dibangkitkan sebagai urutan kata acak (tidak gramatikal): sebagian
kecil kata khas bahasanya, sisanya kata yang dipakai bersama (nama tempat,
kata serapan)."""
import numpy as np

KHAS = {
    "indonesia": "saya kamu tidak apa bagaimana sudah akan makan tidur rumah air bagus yang dan di mau pergi besok sekarang belum",
    "jawa":      "aku kowe ora opo piye wis arep mangan turu omah banyu apik sing karo neng pengin lunga sesuk saiki durung",
    "sunda":     "abdi anjeun teu naon kumaha atos bade tuang sare bumi cai sae nu sareng di hoyong angkat enjing ayeuna acan",
    "minang":    "ambo awak indak apo baa alah ka makan lalok rumah aia rancak nan jo di nio pai isuak kini alun",
}
BERSAMA = ("pasar sekolah motor hp kantor pekanbaru bandung padang solo jakarta bus online "
           "bank warung masjid dokter uang kopi").split()
BAHASA = list(KHAS)

def bangkitkan(N, p_khas=0.1, seed=0):
    rng = np.random.default_rng(seed)
    kosakata = sorted({w for s in KHAS.values() for w in s.split()} | set(BERSAMA))
    idx = {w: i + 1 for i, w in enumerate(kosakata)}   # 0 dipakai untuk bantalan
    y = rng.integers(0, 4, N); L = rng.integers(5, 25, N)
    X = np.zeros((N, 24), int)
    for n in range(N):
        khas = KHAS[BAHASA[y[n]]].split()
        kata = [khas[rng.integers(len(khas))] if rng.uniform() < p_khas
                else BERSAMA[rng.integers(len(BERSAMA))] for _ in range(L[n])]
        if not any(w in khas for w in kata): kata[rng.integers(L[n])] = khas[rng.integers(len(khas))]
        X[n, :L[n]] = [idx[w] for w in kata]
    return X, y, ["<pad>"] + kosakata
