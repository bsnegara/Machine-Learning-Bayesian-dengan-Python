import numpy as np
from data_rumah import bangkitkan, NAMA

X, y = bangkitkan()
y = np.log(y)                                              # bekerja di skala log harga

def belah_terbaik(X, y, min_daun=20):
    terbaik = (np.inf, None, None)
    for j in range(X.shape[1]):
        urut = np.argsort(X[:, j]); xs, ys = X[urut, j], y[urut]
        s1 = np.cumsum(ys); s2 = np.cumsum(ys**2); n = np.arange(1, len(ys) + 1)
        # SSE kiri + SSE kanan untuk setiap posisi belahan, dihitung sekaligus  #<1>
        sse_k = s2 - s1**2 / n
        sse_n = (s2[-1] - s2) - (s1[-1] - s1) ** 2 / np.maximum(len(ys) - n, 1)
        sse = sse_k + sse_n
        sah = (n >= min_daun) & (len(ys) - n >= min_daun) & (np.r_[xs[1:] > xs[:-1], False])
        if sah.any():
            i = np.where(sah, sse, np.inf).argmin()
            if sse[i] < terbaik[0]:
                terbaik = (sse[i], j, (xs[i] + xs[i + 1]) / 2)
    return terbaik

def tumbuh(X, y, kedalaman, maks=3, ind="", label=""):     # rekursif  #<2>
    _, j, ambang = belah_terbaik(X, y)
    if kedalaman == maks or j is None:
        print(f"{ind}{label}daun: n={len(y):4d}, harga ~ {np.exp(y.mean()):5.0f} juta")
        return
    print(f"{ind}{label}{NAMA[j]} <= {ambang:.1f}?")
    kiri = X[:, j] <= ambang
    tumbuh(X[kiri], y[kiri], kedalaman + 1, maks, ind + "    ", "ya  -> ")
    tumbuh(X[~kiri], y[~kiri], kedalaman + 1, maks, ind + "    ", "tdk -> ")
tumbuh(X, y, 0, maks=2)
