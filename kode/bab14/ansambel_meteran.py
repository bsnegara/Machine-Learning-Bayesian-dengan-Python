import numpy as np
from data_meteran import bangkitkan, huruf
from modul_mlp import MLP, latih

X, y = bangkitkan(8000, seed=1)
Xu, yu = bangkitkan(2000, seed=2)
uji = {"angka": Xu,
       "huruf": huruf(1000, seed=3),                 # kode E, H, P, L, U, A  #<1>
       "derau": np.random.default_rng(5).uniform(0, 1, (1000, 126))}   # kamera rusak
P = {k: [] for k in uji}
for s in range(5):                                   # lima jaringan berbeda  #<2>
    net = latih(MLP(126, 64, 10, seed=s), X, y, epoch=20, seed=100 + s)
    for k in uji: P[k].append(net.maju(uji[k]))
P = {k: np.array(v) for k, v in P.items()}           # (anggota, sampel, kelas)

def ent(p): return -(p * np.log(p + 1e-12)).sum(-1)
def nll(p): return -np.log(p[np.arange(len(yu)), yu] + 1e-12).mean()

pa = P["angka"]
print(f"satu jaringan: akurasi {np.mean(pa[0].argmax(1) == yu):.3f}, NLL uji {nll(pa[0]):.3f}")
pr = pa.mean(0)                                      # rerata peluang anggota  #<3>
print(f"ansambel lima: akurasi {np.mean(pr.argmax(1) == yu):.3f}, NLL uji {nll(pr):.3f}")
print("masukan  entropi(satu)  entropi(ansambel)  beda pendapat  lolos p>=0,9")
for k, p in P.items():
    rata = p.mean(0)
    beda = ent(rata) - ent(p).mean(0)                # informasi bersama antaranggota  #<4>
    print(f"{k:7s}  {ent(p[0]).mean():12.2f}  {ent(rata).mean():17.2f}  {beda.mean():13.3f}  "
          f"{np.mean(rata.max(1) >= 0.9):11.1%}")
b = np.linspace(0, 0.5, 21)
h = [np.histogram(ent(P[k].mean(0)) - ent(P[k]).mean(0), b)[0] for k in uji]
np.savetxt("gambar/bab14/beda.dat",
           np.column_stack([b[:-1] + 0.0125, *[x / x.sum() for x in h]]),
           header="b angka huruf derau", comments="", fmt="%.4f")
