import numpy as np
from scipy.stats import norm

# Skor AI rontgen dada: sehat ~ N(0,1), TB ~ N(2.2,1) (ilustrasi)
prev, mu_tb = 0.01, 2.2
biaya_fn, biaya_fp = 50.0, 1.0        # lewatkan penderita TB vs rujukan yang tak perlu  #<1>

def risiko(ambang):
    fn = prev * norm.cdf(ambang, mu_tb)                   # TB tetapi skor < ambang
    fp = (1 - prev) * norm.sf(ambang)                     # sehat tetapi skor >= ambang
    return biaya_fn * fn + biaya_fp * fp, fn, fp

ambang = np.linspace(-1, 5, 601)
R = np.array([risiko(a)[0] for a in ambang])
a_opt = ambang[R.argmin()]                                #<2>

# Aturan Bayes: rujuk jika P(TB|skor) > biaya_fp/(biaya_fp+biaya_fn)   #<3>
t_post = biaya_fp / (biaya_fp + biaya_fn)
def posterior(s):
    l1 = prev * norm.pdf(s, mu_tb); l0 = (1 - prev) * norm.pdf(s)
    return l1 / (l1 + l0)
s_bayes = ambang[np.argmax(posterior(ambang) > t_post)]

print("aturan            ambang  dirujuk  TB terlewat  biaya/orang")
for nama, a in [("posterior > 0.5", ambang[np.argmax(posterior(ambang) > 0.5)]),
                ("optimal (grid)", a_opt), ("aturan Bayes", s_bayes)]:
    r, fn, fp = risiko(a)
    print(f"{nama:16s} {a:7.2f} {100*(fp+prev-fn):7.2f}% {100*fn/prev:10.1f}% {r:12.4f}")
print(f"ambang posterior = {t_post:.4f}")
np.savetxt("gambar/bab02/risiko.dat", np.column_stack([ambang, R])[::5],
           header="a R", comments="", fmt="%.4f")
