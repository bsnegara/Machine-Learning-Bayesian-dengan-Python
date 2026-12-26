import numpy as np
from scipy.stats import norm
from data_aktivitas import bangkitkan, A, MU, SD, AKT

x, z = bangkitkan()
T, K = len(x), 3
pi0 = np.full(K, 1 / K)
B = np.prod(norm.pdf(x[:, None, :], MU[None], SD[None]), axis=2)   # p(x_t | z_t=k)  #<1>

alfa = np.zeros((T, K)); c = np.zeros(T)              # forward dengan normalisasi  #<2>
alfa[0] = pi0 * B[0]; c[0] = alfa[0].sum(); alfa[0] /= c[0]
for t in range(1, T):
    alfa[t] = (alfa[t - 1] @ A) * B[t]; c[t] = alfa[t].sum(); alfa[t] /= c[t]
beta = np.ones((T, K))                                # backward
for t in range(T - 2, -1, -1):
    beta[t] = A @ (B[t + 1] * beta[t + 1]) / c[t + 1]
gamma = alfa * beta                                   # posterior marginal p(z_t | x_1..T)  #<3>
print(f"log-likelihood barisan: {np.log(c).sum():.1f}")

delta = np.log(pi0) + np.log(B[0]); asal = np.zeros((T, K), int)   # Viterbi  #<4>
for t in range(1, T):
    s = delta[:, None] + np.log(A)
    asal[t] = s.argmax(0); delta = s.max(0) + np.log(B[t])
jalur = np.zeros(T, int); jalur[-1] = delta.argmax()
for t in range(T - 1, 0, -1):
    jalur[t - 1] = asal[t, jalur[t]]

tanpa_waktu = B.argmax(1)                             # klasifikasi per detik, abaikan urutan
for nama, zz in [("per detik (tanpa HMM)", tanpa_waktu), ("filter (forward saja)", alfa.argmax(1)),
                 ("smoothing (fwd-bwd)", gamma.argmax(1)), ("Viterbi", jalur)]:
    ganti = np.sum(zz[1:] != zz[:-1])
    print(f"{nama:22s}: akurasi {np.mean(zz == z):.3f}, pergantian aktivitas {ganti:3d}")
print(f"pergantian sebenarnya: {np.sum(z[1:] != z[:-1])}")
np.savetxt("gambar/bab12/hmm.dat", np.column_stack([np.arange(300), x[:300, 0], z[:300], gamma[:300]]),
           header="t mag z g0 g1 g2", comments="", fmt="%.3f")
