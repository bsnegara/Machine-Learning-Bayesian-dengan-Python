import numpy as np
from scipy.optimize import minimize
from data_sungai import bangkitkan

t, y, _, _ = bangkitkan()
ym = y.mean(); yc = y - ym

def rbf(a, b, ell, sf):                               # kernel eksponensial kuadrat  #<1>
    return sf**2 * np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / ell**2)

def log_ml(theta):                                    # log likelihood marginal  #<2>
    ell, sf, sn = np.exp(theta)
    K = rbf(t, t, ell, sf) + sn**2 * np.eye(len(t))
    L = np.linalg.cholesky(K)                         # K = L L^T
    a = np.linalg.solve(L.T, np.linalg.solve(L, yc))
    return -0.5 * yc @ a - np.log(np.diag(L)).sum() - 0.5 * len(t) * np.log(2 * np.pi)

for nama, th in [("tebakan awal", np.log([5.0, 1.0, 0.3])),
                 ("tebakan awal", np.log([200.0, 1.0, 0.3]))]:
    print(f"{nama} ell={np.exp(th[0]):6.1f}: log ML {log_ml(th):9.2f}")
best = minimize(lambda th: -log_ml(th), np.log([20.0, 1.0, 0.1]), method="L-BFGS-B")   #<3>
ell, sf, sn = np.exp(best.x)
print(f"optimum: ell = {ell:.1f} hari, sf = {sf:.2f} m, sn = {sn:.3f} m, log ML {-best.fun:.2f}")

def prediksi(ts):                                     # rerata & varians posterior  #<4>
    K = rbf(t, t, ell, sf) + sn**2 * np.eye(len(t))
    Ks = rbf(ts, t, ell, sf)
    L = np.linalg.cholesky(K)
    a = np.linalg.solve(L.T, np.linalg.solve(L, yc))
    v = np.linalg.solve(L, Ks.T)
    return ym + Ks @ a, sf**2 - np.sum(v**2, 0)
for hari in [300.0, 435.0, 1100.0]:
    m, v = prediksi(np.array([hari]))
    print(f"hari {hari:6.0f}: {m[0]:.2f} m +- {1.96*np.sqrt(v[0]):.2f}")
