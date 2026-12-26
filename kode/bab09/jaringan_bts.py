import numpy as np

# Variabel biner (0 = tidak, 1 = ya). Peluang ilustratif per hari untuk satu BTS.
pC = np.array([0.85, 0.15])                         # C: cuaca buruk
pL_C = np.array([[0.97, 0.03], [0.80, 0.20]])       # L | C : listrik PLN padam   #<1>
pK_C = np.array([[0.995, 0.005], [0.97, 0.03]])     # K | C : kabel transmisi putus
pB_LK = np.zeros((2, 2, 2))                         # B | L, K : BTS mati
pB_LK[0, 0] = [0.99, 0.01]; pB_LK[1, 0] = [0.70, 0.30]   # genset menolong 70% kasus
pB_LK[0, 1] = [0.05, 0.95]; pB_LK[1, 1] = [0.02, 0.98]
pY_B = np.array([[0.95, 0.05], [0.10, 0.90]])       # Y | B : lonjakan keluhan

# Distribusi bersama sebagai tensor 2x2x2x2x2: P(C,L,K,B,Y)     #<2>
P = np.einsum("c,cl,ck,lkb,by->clkby", pC, pL_C, pK_C, pB_LK, pY_B)
print(f"jumlah semua peluang = {P.sum():.6f}")

def tanya(target, **bukti):                         # inferensi eksak dengan enumerasi  #<3>
    idx = {"C": 0, "L": 1, "K": 2, "B": 3, "Y": 4}
    Q = P.copy()
    for v, nilai in bukti.items():
        sl = [slice(None)] * 5; sl[idx[v]] = 1 - nilai; Q[tuple(sl)] = 0
    sumbu = tuple(i for i in range(5) if i != idx[target])
    m = Q.sum(axis=sumbu)
    return m[1] / m.sum()

print(f"P(K=1)                 = {tanya('K'):.4f}   (prior kabel putus)")
print(f"P(K=1 | Y=1)           = {tanya('K', Y=1):.4f}   (ada lonjakan keluhan)")
print(f"P(K=1 | B=1)           = {tanya('K', B=1):.4f}   (BTS diketahui mati)")
print(f"P(K=1 | B=1, L=1)      = {tanya('K', B=1, L=1):.4f}   (dan listrik padam)")   #<4>
print(f"P(K=1 | B=1, L=0)      = {tanya('K', B=1, L=0):.4f}   (listrik normal)")
print(f"P(C=1 | B=1)           = {tanya('C', B=1):.4f}")
print(f"P(K=1 | C=1) vs P(K=1 | C=1, B=1, L=1): {tanya('K', C=1):.4f} vs {tanya('K', C=1, B=1, L=1):.4f}")
