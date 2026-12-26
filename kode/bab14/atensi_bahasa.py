import numpy as np
from data_bahasa import bangkitkan, BAHASA

X, y, kosa = bangkitkan(6000, seed=1)
Xu, yu, _ = bangkitkan(2000, seed=2)
V, d, K = len(kosa), 16, 4
rng = np.random.default_rng(0)

def maju(p, X, atensi=True):
    M = X > 0                                        # topeng: abaikan bantalan
    E = p["E"][X]                                    # (N, T, d) embedding kata  #<1>
    s = E @ p["u"] if atensi else np.zeros(X.shape)  # skor relevansi setiap kata  #<2>
    s = np.where(M, s, -1e9)
    a = np.exp(s - s.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
    h = (a[..., None] * E).sum(1)                    # rangkuman: rerata tertimbang atensi
    z = h @ p["W"] + p["b"]; z -= z.max(1, keepdims=True)
    P = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    return P, (E, a, h)

def mundur(p, X, y, P, cache, atensi=True):          #<3>
    E, a, h = cache; N = len(y)
    dz = P.copy(); dz[np.arange(N), y] -= 1; dz /= N
    g = {"W": h.T @ dz, "b": dz.sum(0)}
    dh = dz @ p["W"].T                               # (N, d)
    da = E @ dh[:, :, None]                          # (N, T, 1)
    ds = a[..., None] * (da - (a[..., None] * da).sum(1, keepdims=True))   # turunan softmax
    dE = a[..., None] * dh[:, None, :]
    if atensi:
        g["u"] = (ds * E).sum((0, 1)); dE = dE + ds * p["u"]
    else:
        g["u"] = np.zeros(d)
    g["E"] = np.zeros_like(p["E"]); np.add.at(g["E"], X, dE)
    return g

def latih(atensi):
    p = {"E": rng.normal(0, 0.1, (V, d)), "u": rng.normal(0, 0.1, d),
         "W": rng.normal(0, 0.1, (d, K)), "b": np.zeros(K)}
    for ep in range(30):
        for i in range(0, len(y), 50):
            j = slice(i, i + 50)
            P, c = maju(p, X[j], atensi); g = mundur(p, X[j], y[j], P, c, atensi)
            for k in p: p[k] -= 0.5 * g[k]
    return p

for atensi in [False, True]:
    p = latih(atensi)
    P, (E, a, h) = maju(p, Xu, atensi)
    nll = -np.log(P[np.arange(len(yu)), yu]).mean()
    nama = "atensi      " if atensi else "rerata biasa"
    print(f"{nama}: akurasi uji {np.mean(P.argmax(1) == yu):.3f}, NLL {nll:.3f}")
print("contoh pesan uji: kata yang mendapat atensi >= 1%")
banyak = (a >= 0.01).sum(1)
contoh = [np.argmax(banyak == 1), np.argmax(banyak >= 3),
          np.argmax(P.argmax(1) != yu)]              # contoh terakhir: salah tebak
for n in contoh:
    L = (Xu[n] > 0).sum(); t = np.nonzero(a[n] >= 0.01)[0]
    print(f"  {BAHASA[yu[n]]:9s} -> {BAHASA[P[n].argmax()]:9s} p={P[n].max():.2f}, "
          f"{L:2d} kata: "
          + ", ".join(f"{kosa[Xu[n, i]]} {100 * a[n, i]:.0f}%" for i in t))
skor = p["E"][1:] @ p["u"]                           # #<4>
top = np.argsort(skor)[::-1][:8]; bawah = np.argsort(skor)[:6]
print("skor atensi tertinggi:", ", ".join(kosa[i + 1] for i in top))
print("skor atensi terendah :", ", ".join(kosa[i + 1] for i in bawah))
