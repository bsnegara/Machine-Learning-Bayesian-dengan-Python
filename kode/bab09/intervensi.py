import numpy as np

rng = np.random.default_rng(1)
n = 200_000
# Z: pelanggan korporat (1) atau perorangan (0); korporat jarang berhenti
Z = rng.random(n) < 0.3
# X: diberi promo; tim pemasaran lebih sering memberi promo ke perorangan  #<1>
X = rng.random(n) < np.where(Z, 0.2, 0.6)
# Y: berhenti berlangganan; promo MENURUNKAN peluang berhenti 4 poin
Y = rng.random(n) < np.where(Z, 0.08, 0.30) - 0.04 * X

naif = Y[X].mean() - Y[~X].mean()                   # perbandingan observasional  #<2>
efek = sum((Y[X & (Z == z)].mean() - Y[~X & (Z == z)].mean()) * np.mean(Z == z)
           for z in (0, 1))                         # rumus penyesuaian (backdoor)  #<3>
print(f"P(Y|X=1) - P(Y|X=0)         = {naif:+.4f}  (promo tampak merugikan)")
print(f"P(Y|do(X=1)) - P(Y|do(X=0)) = {efek:+.4f}  (efek sebenarnya -0.04)")
