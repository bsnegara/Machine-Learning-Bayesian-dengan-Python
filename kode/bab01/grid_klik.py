import numpy as np

# Keyakinan tentang laju klik p dinyatakan pada 101 titik grid
p = np.linspace(0, 1, 101)                               #<1>
prior = np.ones_like(p) / len(p)                         # semua nilai sama mungkin

tayang, klik = 40, 3                                     # data iklan A
likelihood = p**klik * (1 - p)**(tayang - klik)          #<2>
posterior = prior * likelihood
posterior /= posterior.sum()                             #<3>

rerata = (p * posterior).sum()
modus = p[posterior.argmax()]
kum = posterior.cumsum()
lo, hi = p[np.searchsorted(kum, 0.025)], p[np.searchsorted(kum, 0.975)]
print(f"proporsi sampel : {klik/tayang:.3f}")
print(f"modus posterior : {modus:.3f}")
print(f"rerata posterior: {rerata:.3f}")
print(f"selang 95%      : [{lo:.2f}, {hi:.2f}]")
print(f"P(p > 0.10)     : {posterior[p > 0.10].sum():.3f}")   #<4>
