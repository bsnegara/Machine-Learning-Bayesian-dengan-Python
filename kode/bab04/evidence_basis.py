import numpy as np
from data_beban import bangkitkan

suhu, libur, beban = bangkitkan(n=40, seed=4)      # hanya 40 hari data
def fitur(s, l, d):
    z = (s - 32) / 2
    return np.column_stack([z**k for k in range(d + 1)] + [l])

def log_evidence(Phi, y, iterasi=200):
    N, M = Phi.shape
    alpha, beta = 1.0, 1.0
    eig0 = np.linalg.eigvalsh(Phi.T @ Phi)
    for _ in range(iterasi):                        # re-estimasi alpha, beta  #<1>
        A = alpha * np.eye(M) + beta * Phi.T @ Phi
        m = beta * np.linalg.solve(A, Phi.T @ y)
        lam = beta * eig0
        gamma = np.sum(lam / (lam + alpha))         # jumlah parameter efektif  #<2>
        alpha = gamma / (m @ m)
        beta = (N - gamma) / np.sum((y - Phi @ m) ** 2)
    A = alpha * np.eye(M) + beta * Phi.T @ Phi
    E = beta / 2 * np.sum((y - Phi @ m) ** 2) + alpha / 2 * m @ m
    logev = (M / 2 * np.log(alpha) + N / 2 * np.log(beta) - E
             - 0.5 * np.linalg.slogdet(A)[1] - N / 2 * np.log(2 * np.pi))   #<3>
    return logev, gamma, 1 / np.sqrt(beta)

s_uji, l_uji, y_uji = bangkitkan(n=2000, seed=99)
baris = []
for d in range(0, 9):
    Phi = fitur(suhu, libur, d)
    le, g, sig = log_evidence(Phi, beban)
    w, *_ = np.linalg.lstsq(Phi, beban, rcond=None)
    rmse = np.sqrt(np.mean((y_uji - fitur(s_uji, l_uji, d) @ w) ** 2))
    print(f"d={d}: log ev {le:8.2f} | gamma {g:4.1f} | sigma {sig:5.2f} | RMSE uji {rmse:6.2f}")
    baris.append((d, le, rmse))
np.savetxt("gambar/bab04/evidence.dat", np.array(baris), header="d le rmse", comments="", fmt="%.3f")
