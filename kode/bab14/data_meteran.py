"""Data sintetis: angka pada layar tujuh segmen meteran listrik prabayar,
difoto petugas dengan pencahayaan dan posisi yang berbeda-beda."""
import numpy as np

SEG = {0: "abcdef", 1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg", 5: "acdfg",
       6: "acdefg", 7: "abc", 8: "abcdefg", 9: "abcdfg"}
HURUF = {"E": "adefg", "H": "bcefg", "P": "abefg", "L": "def", "U": "bcdef", "A": "abcefg"}
TINGGI, LEBAR = 14, 9

def gambar_segmen(seg, rng):
    img = np.zeros((TINGGI, LEBAR))
    t = rng.integers(1, 3)                           # tebal garis 1-2 piksel
    x0, x1, y0, y1, y2 = 1, 6, 1, 6, 11
    kotak = {"a": (y0, y0 + t, x0, x1 + t), "g": (y1, y1 + t, x0, x1 + t), "d": (y2, y2 + t, x0, x1 + t),
             "f": (y0, y1 + t, x0, x0 + t), "b": (y0, y1 + t, x1, x1 + t),
             "e": (y1, y2 + t, x0, x0 + t), "c": (y1, y2 + t, x1, x1 + t)}
    for s in seg:
        if rng.uniform() < 0.04: continue            # segmen mati (layar tua)
        r0, r1, c0, c1 = kotak[s]
        img[r0:r1, c0:c1] = np.maximum(img[r0:r1, c0:c1], rng.uniform(0.5, 1.0))
    img = np.roll(img, (rng.integers(-1, 2), rng.integers(-1, 3)), (0, 1))   # bergeser
    return np.clip(img + rng.normal(0, 0.25, img.shape), 0, 1).ravel()

def bangkitkan(N, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, N)
    return np.array([gambar_segmen(SEG[k], rng) for k in y]), y

def huruf(N, seed=0):
    rng = np.random.default_rng(seed)
    kunci = list(HURUF)
    return np.array([gambar_segmen(HURUF[kunci[rng.integers(len(kunci))]], rng) for _ in range(N)])

def simpan_contoh(Xu, yu, berkas):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    contoh = np.vstack([Xu[[np.argmax(yu == k) for k in range(10)]], huruf(6, seed=3)])
    kanvas = np.ones((TINGGI + 2, 16 * (LEBAR + 2)))
    for i, c in enumerate(contoh):
        kanvas[1:-1, i * (LEBAR + 2) + 1:i * (LEBAR + 2) + 1 + LEBAR] = 1 - c.reshape(TINGGI, LEBAR)
    plt.imsave(berkas, np.kron(kanvas, np.ones((8, 8))), cmap="gray", vmin=0, vmax=1)
