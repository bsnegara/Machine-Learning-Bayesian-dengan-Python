import numpy as np

rng = np.random.default_rng(1)
S = 200_000
pA = rng.beta(1 + 3, 1 + 37, S)                          # posterior iklan A  #<1>
pB = rng.beta(1 + 30, 1 + 470, S)                        # posterior iklan B

print(f"P(pB > pA)          = {np.mean(pB > pA):.3f}")   #<2>
print(f"E[pB - pA]          = {np.mean(pB - pA):+.4f}")

# Kerugian harapan bila memilih satu iklan padahal yang lain lebih baik
rugi_A = np.mean(np.maximum(pB - pA, 0))                 #<3>
rugi_B = np.mean(np.maximum(pA - pB, 0))
print(f"rugi harapan pilih A = {rugi_A:.4f} klik/tayang")
print(f"rugi harapan pilih B = {rugi_B:.4f} klik/tayang")

# Prediksi: berapa klik dari 1000 tayang berikutnya?        #<4>
klik_B = rng.binomial(1000, pB)
lo, hi = np.percentile(klik_B, [5, 95])
print(f"klik B per 1000 tayang: median {np.median(klik_B):.0f}, 90% [{lo:.0f}, {hi:.0f}]")
