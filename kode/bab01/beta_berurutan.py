import numpy as np
from scipy.stats import beta

# Iklan B selama lima hari: (tayang, klik) per hari
harian = [(80, 7), (120, 6), (95, 5), (110, 8), (95, 4)]
a, b = 1, 1                                              # prior Beta(1,1) = seragam  #<1>
print("hari  tayang klik |   a    b | rerata  selang 95%")
for h, (n, m) in enumerate(harian, start=1):
    a, b = a + m, b + n - m                              # posterior kemarin = prior hari ini  #<2>
    lo, hi = beta.ppf([0.025, 0.975], a, b)
    print(f"{h:4d} {n:7d} {m:4d} | {a:3d} {b:4d} | {a/(a+b):.4f} [{lo:.4f}, {hi:.4f}]")

N = sum(n for n, _ in harian); M = sum(m for _, m in harian)
print(f"sekaligus: Beta({1+M}, {1+N-M})")                #<3>

# simpan kurva untuk gambar: A (3/40) dan B (30/500)
x = np.linspace(0, 0.25, 251)
np.savetxt("gambar/bab01/posterior-ab.dat",
           np.column_stack([x, beta.pdf(x, 1+3, 1+37), beta.pdf(x, 1+M, 1+N-M)]),
           header="p A B", comments="", fmt="%.5f")
