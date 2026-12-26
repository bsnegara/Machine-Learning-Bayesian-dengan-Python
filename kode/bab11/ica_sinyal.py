import numpy as np
from sklearn.decomposition import FastICA

rng = np.random.default_rng(2)
t = np.linspace(0, 2, 4000)
s1 = np.sign(np.sin(2 * np.pi * 7 * t))                 # getaran bantalan rusak (kotak)
s2 = np.sin(2 * np.pi * 23 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.8 * t))   # motor
s3 = rng.laplace(0, 0.6, len(t))                         # benturan acak
S = np.column_stack([s1, s2, s3])
A = np.array([[1.0, 0.6, 0.4], [0.5, 1.0, 0.7], [0.3, 0.8, 1.0]])   # tiga sensor bercampur  #<1>
X = S @ A.T

Xc = X - X.mean(0)                                       # pemutihan (whitening)  #<2>
d, E = np.linalg.eigh(np.cov(Xc.T))
Z = Xc @ E / np.sqrt(d)
W = np.linalg.qr(rng.normal(size=(3, 3)))[0]
for it in range(200):                                    # FastICA simetris, g = tanh  #<3>
    G = np.tanh(Z @ W.T)
    W_baru = (G.T @ Z) / len(Z) - np.diag((1 - G**2).mean(0)) @ W
    u, _, vt = np.linalg.svd(W_baru); W_baru = u @ vt    # dekorelasi simetris
    beda = np.max(np.abs(np.abs(np.diag(W_baru @ W.T)) - 1))
    W = W_baru
    if beda < 1e-8:
        break
Y = Z @ W.T
print(f"FastICA dari nol konvergen dalam {it+1} iterasi")
def cocok(Y):                                            # |korelasi| terbaik tiap sumber  #<4>
    C = np.abs(np.corrcoef(S.T, Y.T)[:3, 3:]); return C.max(1)
print("|korelasi| sumber-taksiran (nol)   :", np.array2string(cocok(Y), precision=3, floatmode="fixed"))
print("|korelasi| sumber-taksiran (sklearn):", np.array2string(cocok(FastICA(3, random_state=0).fit_transform(X)), precision=3, floatmode="fixed"))
print("|korelasi| sumber-sensor mentah    :", np.array2string(np.abs(np.corrcoef(S.T, X.T)[:3, 3:]).max(1), precision=3, floatmode="fixed"))
