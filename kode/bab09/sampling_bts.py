import numpy as np

rng = np.random.default_rng(0)
pC1 = 0.15; pL1 = {0: 0.03, 1: 0.20}; pK1 = {0: 0.005, 1: 0.03}
pB1 = {(0, 0): 0.01, (1, 0): 0.30, (0, 1): 0.95, (1, 1): 0.98}; pY1 = {0: 0.05, 1: 0.90}

def sampel_leluhur(n):                              # ancestral sampling: induk dulu  #<1>
    C = rng.random(n) < pC1
    L = rng.random(n) < np.where(C, pL1[1], pL1[0])
    K = rng.random(n) < np.where(C, pK1[1], pK1[0])
    pb = np.select([~L & ~K, L & ~K, ~L & K, L & K], [pB1[0, 0], pB1[1, 0], pB1[0, 1], pB1[1, 1]])
    B = rng.random(n) < pb
    Y = rng.random(n) < np.where(B, pY1[1], pY1[0])
    return C, L, K, B, Y

for n in [1_000, 100_000]:
    C, L, K, B, Y = sampel_leluhur(n)
    sah = B & L                                     # rejection: buang yang tak sesuai bukti  #<2>
    print(f"n={n:7d}: sampel sesuai bukti {sah.sum():5d}, P(K=1|B=1,L=1) ~ "
          f"{K[sah].mean() if sah.any() else float('nan'):.4f}")

# likelihood weighting: bukti tidak diundi tetapi dijadikan bobot   #<3>
n = 100_000
C = rng.random(n) < pC1
L = np.ones(n, bool)
wL = np.where(C, pL1[1], pL1[0])                   # bobot P(L=1 | C)
K = rng.random(n) < np.where(C, pK1[1], pK1[0])
wB = np.where(K, pB1[1, 1], pB1[1, 0])             # bobot P(B=1 | L=1, K)
w = wL * wB
print(f"likelihood weighting n={n}: P(K=1|B=1,L=1) ~ {np.sum(w * K) / w.sum():.4f}, "
      f"ukuran sampel efektif {w.sum()**2 / np.sum(w**2):.0f}")    #<4>
