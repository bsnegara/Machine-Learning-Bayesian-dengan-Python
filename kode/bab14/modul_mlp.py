"""Jaringan saraf dua lapis dari nol dengan NumPy."""
import numpy as np

class MLP:
    def __init__(self, d_in, d_tersembunyi, d_out, seed=0):
        rng = np.random.default_rng(seed)
        he = np.sqrt(2 / d_in)                       # inisialisasi He  #<1>
        self.p = {"W1": rng.normal(0, he, (d_in, d_tersembunyi)),
                  "b1": np.zeros(d_tersembunyi),
                  "W2": rng.normal(0, np.sqrt(1 / d_tersembunyi), (d_tersembunyi, d_out)),
                  "b2": np.zeros(d_out)}

    def maju(self, X):
        self.X = X
        self.a1 = X @ self.p["W1"] + self.p["b1"]
        self.h1 = np.maximum(self.a1, 0)             # ReLU
        z = self.h1 @ self.p["W2"] + self.p["b2"]
        z = z - z.max(1, keepdims=True)              # stabil numerik
        self.prob = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return self.prob

    def rugi(self, y, lam=0.0):                      # entropi silang + peluruhan bobot  #<2>
        N = len(y)
        nll = -np.log(self.prob[np.arange(N), y] + 1e-12).mean()
        return nll + 0.5 * lam * (np.sum(self.p["W1"]**2) + np.sum(self.p["W2"]**2))

    def mundur(self, y, lam=0.0):                    # backpropagation  #<3>
        N = len(y)
        dz = self.prob.copy(); dz[np.arange(N), y] -= 1; dz /= N
        g = {"W2": self.h1.T @ dz + lam * self.p["W2"], "b2": dz.sum(0)}
        dh = dz @ self.p["W2"].T
        da = dh * (self.a1 > 0)                      # turunan ReLU
        g["W1"] = self.X.T @ da + lam * self.p["W1"]; g["b1"] = da.sum(0)
        return g

def latih(model, X, y, epoch=20, bs=64, lr=1e-3, lam=1e-4, seed=0,
          Xu=None, yu=None, cetak=False):
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(w) for k, w in model.p.items()}
    v = {k: np.zeros_like(w) for k, w in model.p.items()}
    t = 0
    for ep in range(1, epoch + 1):
        urut = rng.permutation(len(y))
        for i in range(0, len(y), bs):               # minibatch SGD dengan Adam  #<4>
            j = urut[i:i + bs]; t += 1
            model.maju(X[j]); g = model.mundur(y[j], lam)
            for k in model.p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]; v[k] = 0.999 * v[k] + 0.001 * g[k]**2
                mh, vh = m[k] / (1 - 0.9**t), v[k] / (1 - 0.999**t)
                model.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        if cetak and ep in (1, 2, 5, 10, epoch):
            akl = (model.maju(X).argmax(1) == y).mean(); rl = model.rugi(y)
            aku = (model.maju(Xu).argmax(1) == yu).mean()
            print(f"epoch {ep:2d}: rugi latih {rl:.3f}, "
                  f"akurasi latih {akl:.3f}, uji {aku:.3f}")
    return model
