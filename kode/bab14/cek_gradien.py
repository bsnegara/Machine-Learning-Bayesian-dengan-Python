import numpy as np
from modul_mlp import MLP

rng = np.random.default_rng(0)
X, y = rng.normal(size=(5, 7)), rng.integers(0, 3, 5)
net = MLP(7, 4, 3, seed=1)
net.maju(X); g = net.mundur(y, lam=0.1)              # gradien dari backpropagation
h = 1e-5
for k in ["W1", "b1", "W2", "b2"]:
    num = np.zeros_like(net.p[k])
    for idx in np.ndindex(net.p[k].shape):           # beda hingga terpusat  #<1>
        asli = net.p[k][idx]
        net.p[k][idx] = asli + h; net.maju(X); naik = net.rugi(y, 0.1)
        net.p[k][idx] = asli - h; net.maju(X); turun = net.rugi(y, 0.1)
        net.p[k][idx] = asli
        num[idx] = (naik - turun) / (2 * h)
    galat = np.abs(num - g[k]).max() / (np.abs(num).max() + np.abs(g[k]).max())   #<2>
    print(f"{k}: galat relatif {galat:.1e}")
