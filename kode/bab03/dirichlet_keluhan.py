import numpy as np

kategori = ["padat", "telat", "bersih", "fasilitas"]
stasiun = {"Stasiun A": np.array([48, 30, 9, 13]),       # jumlah keluhan per kategori  #<1>
           "Stasiun B": np.array([21, 25, 6, 8])}
alpha0 = np.ones(4)                                      # prior Dirichlet(1,1,1,1)     #<2>
rng = np.random.default_rng(5)
sampel = {}
for nama, n in stasiun.items():
    alpha = alpha0 + n                                   # posterior konjugat            #<3>
    sampel[nama] = rng.dirichlet(alpha, 100_000)
    teks = " ".join(f"{k} {a/alpha.sum():.3f}" for k, a in zip(kategori, alpha))
    print(f"{nama} (n={n.sum():3d}): {teks}")

d = sampel["Stasiun A"][:, 0] - sampel["Stasiun B"][:, 0]  #<4>
lo, hi = np.percentile(d, [2.5, 97.5])
print(f"porsi 'padat' A - B: {d.mean():+.3f}, 95% [{lo:+.3f}, {hi:+.3f}]")
print(f"P(porsi 'padat' A > B) = {np.mean(d > 0):.3f}")
