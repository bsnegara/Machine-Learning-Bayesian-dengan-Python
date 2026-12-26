import numpy as np
from sklearn.cluster import DBSCAN, KMeans

rng = np.random.default_rng(4)
# koordinat proyeksi (km). Zona subduksi: pita miring panjang
s = rng.uniform(0, 900, 500)
sub = np.column_stack([s, 0.45 * s + rng.normal(0, 18, 500)])
gunung = np.vstack([rng.normal(c, 9, (70, 2)) for c in [(250, 260), (520, 360), (700, 470)]])  # klaster vulkanik
latar = rng.uniform([0, -50], [900, 600], (150, 2))   # kejadian tersebar  #<1>
X = np.vstack([sub, gunung, latar])

db = DBSCAN(eps=22, min_samples=8).fit(X)              # radius 22 km, minimal 8 tetangga  #<2>
lab = db.labels_
print(f"DBSCAN: {lab.max() + 1} klaster, {np.sum(lab == -1)} titik derau dari {len(X)}")
for k in range(lab.max() + 1):
    P = X[lab == k]
    print(f"  klaster {k}: {len(P):3d} gempa, rentang {np.ptp(P[:, 0]):5.0f} x {np.ptp(P[:, 1]):4.0f} km")
km = KMeans(4, n_init=10, random_state=0).fit(X)       # pembanding: k-means memaksa bola  #<3>
print("k-means K=4 ukuran klaster:", np.bincount(km.labels_))
np.savetxt("gambar/bab10/gempa.dat", np.column_stack([X, lab]), header="x y lab", comments="", fmt="%.2f")
