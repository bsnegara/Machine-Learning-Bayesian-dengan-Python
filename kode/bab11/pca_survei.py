import numpy as np
from data_survei import bangkitkan, BUTIR

X, _ = bangkitkan()
Xc = X - X.mean(0)                                   # pusatkan
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)    # PCA lewat SVD  #<1>
var = s**2 / (len(X) - 1)
prop = var / var.sum()
print("proporsi varians:", np.round(prop[:6], 3))
print(f"kumulatif 3 komponen: {prop[:3].sum():.3f}")
print("muatan komponen 1-3 (paling banyak 5 butir dengan |muatan| > 0.3):")  #<2>
for k in range(3):
    besar = [f"{BUTIR[j]}({Vt[k, j]:+.2f})" for j in np.argsort(-np.abs(Vt[k]))[:5] if abs(Vt[k, j]) > 0.3]
    print(f"  PC{k+1}: " + ", ".join(besar))
for q in [1, 3, 6]:
    Xr = U[:, :q] * s[:q] @ Vt[:q]                   # rekonstruksi dari q komponen  #<3>
    print(f"q={q}: RMSE rekonstruksi {np.sqrt(np.mean((Xc - Xr)**2)):.3f} poin skala")
np.savetxt("gambar/bab11/scree.dat", np.column_stack([np.arange(1, 13), var]), header="k var",
           comments="", fmt="%.4f")
