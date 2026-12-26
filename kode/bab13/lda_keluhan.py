import numpy as np
from scipy.special import digamma, gammaln
from data_keluhan import bangkitkan

X, kata, theta_benar = bangkitkan()
D, V = X.shape; K = 4
a0, e0 = 0.3, 0.05                                   # prior Dirichlet untuk theta dan beta
rng = np.random.default_rng(0)
lam = rng.gamma(100, 0.01, (K, V))                   # q(beta_k) = Dir(lam_k)  #<1>
gam = np.ones((D, K))                                # q(theta_d) = Dir(gam_d)

def Elog(a):                                         # E[log x] di bawah Dirichlet(a)
    return digamma(a) - digamma(a.sum(-1, keepdims=True))

def elbo(gam, lam):                                  # #<2>
    Et, Eb = Elog(gam), Elog(lam)
    L = 0.0
    for d in range(D):
        w = np.nonzero(X[d])[0]
        s = Et[d][:, None] + Eb[:, w]                # log phi tak ternormalkan
        L += X[d, w] @ np.logaddexp.reduce(s, 0)
    L += np.sum((a0 - gam) * Et) + np.sum(gammaln(gam).sum(1) - gammaln(gam.sum(1)))
    L += np.sum((e0 - lam) * Eb) + np.sum(gammaln(lam).sum(1) - gammaln(lam.sum(1)))
    return L + D * (gammaln(K * a0) - K * gammaln(a0)) + K * (gammaln(V * e0) - V * gammaln(e0))

for it in range(1, 61):
    Eb = np.exp(Elog(lam)); lam_baru = np.full((K, V), e0)
    for d in range(D):                               # langkah lokal, per dokumen  #<3>
        w = np.nonzero(X[d])[0]; c = X[d, w]
        for _ in range(20):
            phi = np.exp(Elog(gam[d]))[:, None] * Eb[:, w]
            phi /= phi.sum(0)                        # responsibility topik untuk setiap kata
            gam[d] = a0 + phi @ c
        lam_baru[:, w] += phi * c
    lam = lam_baru                                   # langkah global  #<4>
    if it in (1, 2, 5, 20, 60):
        print(f"iterasi {it:2d}: ELBO {elbo(gam, lam):10.1f}")

print("kata teratas setiap topik:")
for k in range(K):
    top = np.argsort(lam[k])[::-1][:7]
    print(f"  topik {k + 1}: " + ", ".join(kata[i] for i in top))
th = gam / gam.sum(1, keepdims=True)
for d in [0, 1]:
    print(f"aduan {d}: proporsi topik {np.round(th[d], 2)}, kata: "
          + " ".join(kata[i] for i in np.nonzero(X[d])[0][:9]))
