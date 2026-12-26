import numpy as np
from scipy.stats import gamma, nbinom

rng = np.random.default_rng(3)
lam_benar = 17.0                                    # penumpang per menit (tidak diketahui)
x = rng.poisson(lam_benar, size=12)                 # 12 menit pengamatan di gerbang  #<1>
print("data per menit:", x.tolist())

a0, b0 = 30.0, 2.0                                  # prior: minggu lalu ~15/menit  #<2>
a, b = a0 + x.sum(), b0 + len(x)                    # posterior Gamma(a, b)          #<3>
print(f"MLE (rerata sampel)  : {x.mean():.2f}")
print(f"prior    rerata {a0/b0:.2f}, 95% [{gamma.ppf(.025,a0,scale=1/b0):.2f}, {gamma.ppf(.975,a0,scale=1/b0):.2f}]")
print(f"posterior rerata {a/b:.2f}, 95% [{gamma.ppf(.025,a,scale=1/b):.2f}, {gamma.ppf(.975,a,scale=1/b):.2f}]")

# Prediktif posterior satu menit berikutnya: binomial negatif         #<4>
for n in [3, 12]:
    an, bn = a0 + x[:n].sum(), b0 + n
    pred = nbinom(an, bn / (bn + 1))
    plug = rng.poisson(x[:n].mean(), 200_000)
    print(f"n={n:2d}: prediktif 90% [{pred.ppf(.05):.0f}, {pred.ppf(.95):.0f}], "
          f"lebar {pred.ppf(.95)-pred.ppf(.05):.0f} | plug-in Poisson 90% "
          f"[{np.percentile(plug,5):.0f}, {np.percentile(plug,95):.0f}]")

L = np.linspace(5, 30, 251)
np.savetxt("gambar/bab03/gamma.dat", np.column_stack([L, gamma.pdf(L, a0, scale=1/b0),
           gamma.pdf(L, a, scale=1/b)]), header="lam prior post", comments="", fmt="%.5f")
