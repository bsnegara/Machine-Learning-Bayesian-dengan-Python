"""Data sintetis: keberhasilan pengobatan TB di 18 puskesmas satu kabupaten."""
import numpy as np

def bangkitkan(seed=13):
    rng = np.random.default_rng(seed)
    J = 18
    n = np.array([9, 12, 15, 18, 22, 25, 30, 34, 40, 46, 55, 62, 70, 85, 96, 110, 128, 150])
    logit = rng.normal(1.6, 0.5, J)                  # rerata sekitar 83%, beda antarpuskesmas
    theta = 1 / (1 + np.exp(-logit))
    y = rng.binomial(n, theta)
    return n, y, theta


N_PASIEN, Y_SEMBUH, THETA_BENAR = bangkitkan()
J = len(N_PASIEN)

def logp_grad(q, n=N_PASIEN, y=Y_SEMBUH):
    """Log posterior model hierarkis dan gradiennya.
    q = [mu, log tau, eta_1..eta_J], peluang sembuh = sigmoid(mu + tau*eta_j)."""
    mu, lt, eta = q[0], q[1], q[2:]
    tau = np.exp(lt); th = mu + tau * eta            # parameterisasi non-terpusat
    r = y - n / (1 + np.exp(-th))
    lp = np.sum(y * th - n * np.logaddexp(0, th)) - 0.5 * eta @ eta \
         - 0.5 * (mu - 1.5)**2 - 0.5 * tau**2 + lt   # prior mu~N(1.5,1), tau~half-N(1), Jacobian
    g = np.r_[r.sum() - (mu - 1.5), tau * (r @ eta) - tau**2 + 1, tau * r - eta]
    return lp, g
