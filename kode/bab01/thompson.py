import numpy as np

laju_benar = np.array([0.040, 0.055, 0.065])             # tidak diketahui pemilik UMKM
T, R = 20_000, 400                                       # tayang, ulangan simulasi

def jalankan(strategi, rng):
    a = np.ones((R, 3)); b = np.ones((R, 3))             # R simulasi berjalan bersamaan
    sesal = np.zeros(T); baris = np.arange(R)
    for t in range(T):
        if strategi == "thompson":
            k = np.argmax(rng.beta(a, b), axis=1)        #<1>
        elif strategi == "rakus":
            k = np.argmax(a / (a + b), axis=1)           #<2>
        else:                                            # bagi rata
            k = np.full(R, t % 3)
        klik = rng.random(R) < laju_benar[k]
        a[baris, k] += klik; b[baris, k] += 1 - klik
        sesal[t] = np.mean(laju_benar.max() - laju_benar[k])   #<3>
    salah = np.mean(np.argmax(a + b, axis=1) != 2)       # iklan C bukan yang paling sering tayang
    return sesal.cumsum(), salah

rng = np.random.default_rng(7)
hasil = {}
for s in ["bagi rata", "rakus", "thompson"]:
    kurva, salah = jalankan(s, rng)
    hasil[s] = kurva
    teks = "   -" if s == "bagi rata" else f"{100*salah:4.1f}%"
    print(f"{s:9s}: sesal {kurva[4999]:5.1f} (5000 tayang), "
          f"{kurva[-1]:5.1f} (20000 tayang), terjebak {teks}")
idx = np.r_[0:T:200, T - 1]
np.savetxt("gambar/bab01/sesal.dat",
           np.column_stack([idx + 1] + [hasil[s][idx] for s in hasil]),
           header="t rata rakus thompson", comments="", fmt="%.3f")
