import numpy as np
from data_puskesmas import logp_grad, J     # model yang sama dengan hmc_hirarki.py

rng = np.random.default_rng(11)
D = J + 2
m, ls = np.zeros(D), np.full(D, -1.0)        # q(z) = N(m, diag(exp(ls))^2)  #<1>
adam = {"m": [0, 0], "v": [0, 0]}
lr, b1, b2 = 0.03, 0.9, 0.999
jejak = []
for it in range(1, 4001):
    e = rng.normal(size=(8, D))
    z = m + np.exp(ls) * e                   # trik reparameterisasi  #<2>
    lg = [logp_grad(zi) for zi in z]
    g = np.array([gi for _, gi in lg])
    gm = g.mean(0)                           # gradien ELBO terhadap m
    gs = (g * e).mean(0) * np.exp(ls) + 1    # ... terhadap log s (+1 dari entropi)  #<3>
    for k, (par, gr) in enumerate([(m, gm), (ls, gs)]):   # Adam, naik gradien
        adam["m"][k] = b1 * adam["m"][k] + (1 - b1) * gr
        adam["v"][k] = b2 * adam["v"][k] + (1 - b2) * gr**2
        par += lr * (adam["m"][k] / (1 - b1**it)) / (np.sqrt(adam["v"][k] / (1 - b2**it)) + 1e-8)
    elbo = np.mean([l for l, _ in lg]) + ls.sum()
    jejak.append(elbo)
    if it in (1, 100, 500, 4000):
        print(f"iterasi {it:4d}: ELBO ~ {np.mean(jejak[-50:]):8.2f}")

H = np.load("kode/bab13/sampel_hmc.npy")    #<4>
zq = m + np.exp(ls) * rng.normal(size=(4000, D))
def ringkas(Z):
    tau = np.exp(Z[:, 1]); th = 1 / (1 + np.exp(-(Z[:, :1] + tau[:, None] * Z[:, 2:])))
    return Z[:, 0], tau, th
for nama, Z in [("HMC ", H), ("ADVI", zq)]:
    mu, tau, th = ringkas(Z)
    print(f"{nama}: mu {mu.mean():.2f} (sd {mu.std():.2f}), tau {tau.mean():.2f} (sd {tau.std():.2f}), "
          f"rerata sd peluang {th.std(0).mean():.3f}")
g = np.linspace(-3, 1, 200)
kde = lambda x: np.exp(-0.5 * ((g[:, None] - x) / 0.08)**2).mean(1) / (0.08 * np.sqrt(2 * np.pi))
np.savetxt("gambar/bab13/vi.dat", np.column_stack([g, kde(H[:, 1]),
           np.exp(-0.5 * ((g - m[1]) / np.exp(ls[1]))**2) / (np.exp(ls[1]) * np.sqrt(2 * np.pi))]),
           header="lt hmc vi", comments="", fmt="%.4f")
