import numpy as np
from data_meteran import bangkitkan, simpan_contoh
from modul_mlp import MLP, latih

X, y = bangkitkan(8000, seed=1)
Xu, yu = bangkitkan(2000, seed=2)
print(f"data latih {X.shape}, data uji {Xu.shape}")
for nama, model in [("regresi logistik", None), ("MLP 126-64-10", MLP(126, 64, 10))]:
    if model is None:                                # pembanding tanpa lapisan tersembunyi  #<1>
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(max_iter=2000).fit(X, y)
        print(f"{nama}: akurasi uji {lr.score(Xu, yu):.3f}")
        continue
    print(nama)
    latih(model, X, y, epoch=20, Xu=Xu, yu=yu, cetak=True)  #<2>
pred = model.maju(Xu).argmax(1)
C = np.zeros((10, 10), int); np.add.at(C, (yu, pred), 1)
np.fill_diagonal(C, 0)
salah = sorted(((C[i, j], i, j) for i in range(10) for j in range(10)), reverse=True)[:4]
print("kekeliruan terbanyak:", ", ".join(f"{i}->{j} ({c}x)" for c, i, j in salah))  #<3>
simpan_contoh(Xu, yu, "gambar/bab14/contoh.png")       # gambar contoh untuk buku
