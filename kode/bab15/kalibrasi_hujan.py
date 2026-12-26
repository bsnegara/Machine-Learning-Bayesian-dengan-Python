import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from data_hujan import bangkitkan

X, mm, _ = bangkitkan(9000, seed=1)
y = (mm >= 20).astype(int)                           # hujan >= 20 mm: sedang atau lebat
Xl, yl = X[:5000], y[:5000]                          # latih model
Xk, yk = X[5000:7000], y[5000:7000]                  # kalibrasi, terpisah  #<1>
Xu, yu = X[7000:], y[7000:]                          # uji

def ece(p, y, B=10):                                 # galat kalibrasi harapan  #<2>
    b = np.minimum((p * B).astype(int), B - 1)
    return sum(np.abs(p[b == i].mean() - y[b == i].mean()) * np.mean(b == i)
               for i in range(B) if np.any(b == i))
def ringkas(nama, p):
    ll = -np.mean(yu * np.log(p + 1e-12) + (1 - yu) * np.log(1 - p + 1e-12))
    br = np.mean((p - yu)**2)
    print(f"{nama:22s} ECE {ece(p, yu):.3f}  Brier {br:.4f}  log-loss {ll:.3f}")

print(f"frekuensi hujan >= 20 mm: {y.mean():.3f}")
hasil = {}
for nama, m in [("naive Bayes", GaussianNB()),
                ("hutan acak", RandomForestClassifier(300, min_samples_leaf=3,
                                                      random_state=0))]:
    m.fit(Xl, yl)
    sk, su = m.predict_proba(Xk)[:, 1], m.predict_proba(Xu)[:, 1]
    ringkas(nama, su)
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    platt = LogisticRegression(alpha=0.0).fit(logit(sk)[:, None], yk)   # Platt  #<3>
    iso = IsotonicRegression(out_of_bounds="clip").fit(sk, yk)   # isotonik  #<4>
    ringkas("  + Platt", platt.predict_proba(logit(su)[:, None])[:, 1])
    ringkas("  + isotonik", iso.predict(su))
    hasil[nama] = (su, iso.predict(su))
B = 10; tepi = np.linspace(0, 1, B + 1); baris = []
for i in range(B):
    r = [tepi[i] + 0.05]
    for p in [hasil["naive Bayes"][0], hasil["naive Bayes"][1], hasil["hutan acak"][0]]:
        k = (p >= tepi[i]) & (p < tepi[i + 1] + (i == B - 1))
        r.append(yu[k].mean() if k.sum() >= 15 else np.nan)
    baris.append(r)
np.savetxt("gambar/bab15/kalibrasi.dat", baris, header="p nb nbiso rf",
           comments="", fmt="%.4f")
