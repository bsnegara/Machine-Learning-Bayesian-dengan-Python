import numpy as np

rng = np.random.default_rng(3)
x = rng.gamma(4.0, 4.5, 40)                          # waktu tunggu antrean poli (menit)
n, xb = len(x), x.mean()
m0, s0 = 15.0, 10.0                                  # prior mu ~ N(m0, s0^2)
a0, b0 = 2.0, 50.0                                   # prior presisi ~ Gamma(a0, b0)

def gibbs(S=3000, mu=0.0, lam=1.0):
    out = np.empty((S, 2))
    for s in range(S):
        v = 1 / (1 / s0**2 + n * lam)                # mu | lam, x : Gaussian  #<1>
        mu = rng.normal(v * (m0 / s0**2 + lam * n * xb), np.sqrt(v))
        b = b0 + 0.5 * np.sum((x - mu)**2)
        lam = rng.gamma(a0 + n / 2, 1 / b)           # lam | mu, x : Gamma  #<2>
        out[s] = mu, 1 / np.sqrt(lam)
    return out

awal = [(0, 1), (60, 1), (15, 1e-4), (30, 0.1)]      # empat rantai, titik awal berjauhan  #<3>
rantai = np.array([gibbs(mu=m, lam=l)[500:] for m, l in awal])

def rhat(c):                                         # Gelman-Rubin, c: (rantai, sampel)  #<4>
    M, N = c.shape
    B = N * c.mean(1).var(ddof=1); W = c.var(1, ddof=1).mean()
    return np.sqrt(((N - 1) / N * W + B / N) / W)

print(f"rerata sampel {xb:.1f} menit, simpangan baku sampel {x.std(ddof=1):.1f}")
for i, nama in enumerate(["mu (rerata)", "sigma"]):
    c = rantai[:, :, i]
    lo, hi = np.percentile(c, [5, 95])
    print(f"{nama:12s}: posterior {c.mean():5.2f}, interval 90% [{lo:5.2f}, {hi:5.2f}], "
          f"R-hat {rhat(c):.3f}")
print(f"P(rerata tunggu > 20 menit | data) = {np.mean(rantai[:, :, 0] > 20):.3f}")
