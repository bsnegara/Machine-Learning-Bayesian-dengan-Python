import numpy as np
from data_puskesmas import N_PASIEN as n, Y_SEMBUH as y, J, logp_grad  #<1>
from data_puskesmas import THETA_BENAR as theta_benar
rng = np.random.default_rng(7)

def hmc(q, eps, L, S):
    out, terima = np.empty((S, len(q))), 0
    lp, g = logp_grad(q)
    for s in range(S):
        p0 = rng.normal(size=len(q))                 # momentum acak  #<2>
        qn, p, gn = q.copy(), p0 + 0.5 * eps * g, g
        for l in range(L):                           # integrator leapfrog  #<3>
            qn = qn + eps * p
            lpn, gn = logp_grad(qn)
            if l < L - 1: p = p + eps * gn
        p = p + 0.5 * eps * gn
        dH = (lpn - 0.5 * p @ p) - (lp - 0.5 * p0 @ p0)
        if np.log(rng.uniform()) < dH:               # koreksi Metropolis atas galat numerik  #<4>
            q, lp, g = qn, lpn, gn; terima += 1
        out[s] = q
    return out, terima / S

rantai, laju = [], []
for c in range(4):
    q0 = np.r_[rng.normal(1.5, 1), rng.normal(-1, 0.5), rng.normal(size=J)]
    d, a = hmc(q0, eps=0.07, L=30, S=1500)
    rantai.append(d[500:]); laju.append(a)
R = np.array(rantai)                                 # (4 rantai, 1000 sampel, 2+J)
np.save("kode/bab13/sampel_hmc.npy", R.reshape(-1, J + 2))

def rhat(c):
    M, N = c.shape
    B = N * c.mean(1).var(ddof=1); W = c.var(1, ddof=1).mean()
    return np.sqrt(((N - 1) / N * W + B / N) / W)

tau = np.exp(R[:, :, 1])
th = 1 / (1 + np.exp(-(R[:, :, :1] + tau[..., None] * R[:, :, 2:])))
print(f"laju penerimaan per rantai: {np.round(laju, 2)}")
print(f"mu : rerata {R[:, :, 0].mean():.2f}, R-hat {rhat(R[:, :, 0]):.3f}")
print(f"tau: rerata {tau.mean():.2f}, R-hat {rhat(tau):.3f}")
print(f"R-hat terbesar untuk 18 peluang sembuh: {max(rhat(th[:, :, j]) for j in range(J)):.3f}")
print(" n   y   mentah  posterior  interval 90%     benar")
thf = th.reshape(-1, J)
for j in [0, 1, 2, 9, 17]:
    lo, hi = np.percentile(thf[:, j], [5, 95])
    print(f"{n[j]:3d} {y[j]:3d}   {y[j]/n[j]:.3f}    {thf[:, j].mean():.3f}   [{lo:.3f}, {hi:.3f}]   "
          f"{theta_benar[j]:.3f}")
mentah, post = y / n, thf.mean(0)
print(f"RMSE terhadap peluang benar: mentah {np.sqrt(np.mean((mentah - theta_benar)**2)):.3f}, "
      f"hierarkis {np.sqrt(np.mean((post - theta_benar)**2)):.3f}")
np.savetxt("gambar/bab13/susut.dat", np.column_stack([n, mentah, post, *np.percentile(thf, [5, 95], 0), theta_benar]),
           header="n mentah post lo hi benar", comments="", fmt="%.4f")
