import numpy as np

rng = np.random.default_rng(1)
y, n = 7, 9                                          # puskesmas kecil: 7 dari 9 pasien sembuh

def logpost(b):                                      # b = logit peluang sembuh  #<1>
    return y * b - n * np.log1p(np.exp(b)) - 0.5 * (b - 1.5)**2

def metropolis(langkah, S=5000, b=-3.0):
    jejak, terima = np.empty(S), 0
    lp = logpost(b)
    for s in range(S):
        usul = b + langkah * rng.normal()            # usulan acak simetris  #<2>
        lp_usul = logpost(usul)
        if np.log(rng.uniform()) < lp_usul - lp:     # terima dengan peluang min(1, rasio)  #<3>
            b, lp = usul, lp_usul; terima += 1
        jejak[s] = b
    return jejak, terima / S

def ess(x):                                          # ukuran sampel efektif  #<4>
    x = x - x.mean(); S = len(x)
    ac = np.correlate(x, x, "full")[S - 1:] / (x @ x)
    k = np.argmax(ac[1:] < 0.05) + 1                 # jumlahkan sampai autokorelasi kecil
    return S / (1 + 2 * ac[1:k].sum())

g = np.linspace(-3, 6, 4001); w = np.exp(logpost(g)); w /= w.sum()
print(f"rerata posterior eksak (grid): {1/(1+np.exp(-g)) @ w:.3f}")
jejak = {}
for langkah in [0.05, 1.5, 15.0]:
    j, a = metropolis(langkah); jejak[langkah] = j
    th = 1 / (1 + np.exp(-j[1000:]))                 # buang 1000 sampel awal (burn-in)
    print(f"langkah {langkah:5.2f}: diterima {a:5.1%}, rerata {th.mean():.3f}, "
          f"ESS {ess(j[1000:]):6.0f} dari 4000")
np.savetxt("gambar/bab13/jejak.dat", np.column_stack([np.arange(600), *[jejak[k][:600] for k in jejak]]),
           header="s kecil sedang besar", comments="", fmt="%.4f")
