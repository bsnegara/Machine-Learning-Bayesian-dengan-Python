import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from data_rfm import bangkitkan

X, z = bangkitkan()
Xu, _ = bangkitkan(n=1200, seed=9)                     # pelanggan baru untuk uji
print(" K |  inersia k-means |     BIC | log-lik uji/n")
baris = []
for K in range(1, 8):
    km = KMeans(K, n_init=10, random_state=0).fit(X)
    g = GaussianMixture(K, n_init=5, random_state=0).fit(X)
    bic = g.bic(X)                                     # -2 logL + p ln N   #<1>
    print(f"{K:2d} | {km.inertia_:16.1f} | {bic:7.1f} | {g.score(Xu):8.4f}")
    baris.append((K, km.inertia_, bic, g.score(Xu)))
np.savetxt("gambar/bab10/pilihk.dat", baris, header="K inersia bic llu", comments="", fmt="%.4f")
