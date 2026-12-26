import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t, norm

rng = np.random.default_rng(11)
normal = rng.normal(52, 3, 60)                      # 60 perjalanan biasa (menit)
gangguan = rng.uniform(78, 96, 5)                   # 5 perjalanan saat gangguan sinyal  #<1>
w = np.r_[normal, gangguan]

mu_g, sd_g = w.mean(), w.std()                      # MLE Gaussian  #<2>

def nll(theta):                                     # negatif log-likelihood Student-t  #<3>
    mu, log_s, log_nu = theta
    return -student_t.logpdf(w, df=np.exp(log_nu), loc=mu, scale=np.exp(log_s)).sum()
hasil = minimize(nll, x0=[np.median(w), np.log(3), np.log(5)], method="Nelder-Mead")
mu_t, s_t, nu_t = hasil.x[0], np.exp(hasil.x[1]), np.exp(hasil.x[2])

print(f"Gaussian : mu = {mu_g:.2f}, sigma = {sd_g:.2f}, -logL = {-norm.logpdf(w,mu_g,sd_g).sum():.1f}")
print(f"Student-t: mu = {mu_t:.2f}, skala = {s_t:.2f}, nu = {nu_t:.2f}, -logL = {hasil.fun:.1f}")
print(f"median   : {np.median(w):.2f}")
p_g = norm.sf(60, mu_g, sd_g); p_t = student_t.sf(60, nu_t, mu_t, s_t)
print(f"P(tempuh > 60 menit): Gaussian {p_g:.3f}, Student-t {p_t:.3f}, "
      f"empiris {np.mean(w > 60):.3f}")                #<4>

xs = np.linspace(40, 100, 301)
np.savetxt("gambar/bab03/tempuh-kurva.dat", np.column_stack([xs, norm.pdf(xs, mu_g, sd_g),
           student_t.pdf(xs, nu_t, mu_t, s_t)]), header="x g t", comments="", fmt="%.5f")
h, tepi = np.histogram(w, bins=np.arange(40, 101, 2), density=True)
np.savetxt("gambar/bab03/tempuh-hist.dat", np.column_stack([tepi[:-1], h]),
           header="x h", comments="", fmt="%.5f")
