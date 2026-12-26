import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from data_rawat import bangkitkan

X, y, _ = bangkitkan(n=1600, seed=4)
rng = np.random.default_rng(4)
X = np.column_stack([X, rng.normal(0, 1, (len(y), 30))])   # 30 fitur derau ditambahkan
Xl, yl = X[:600], y[:600]; Xv, yv = X[600:800], y[600:800]; Xu, yu = X[800:], y[800:]
mu, sd = Xl.mean(0), Xl.std(0); f = lambda A: (A - mu) / sd

hasil = []
for c in range(60):                                         # 60 kombinasi fitur acak  #<1>
    kol = rng.choice(X.shape[1], size=8, replace=False)
    m = LogisticRegression(max_iter=2000).fit(f(Xl)[:, kol], yl)
    hasil.append((roc_auc_score(yv, m.predict_proba(f(Xv)[:, kol])[:, 1]),
                  roc_auc_score(yu, m.predict_proba(f(Xu)[:, kol])[:, 1])))
hasil = np.array(hasil); b = hasil[:, 0].argmax()
print(f"model terbaik di validasi: AUC validasi {hasil[b,0]:.3f}, AUC uji {hasil[b,1]:.3f}")   #<2>
print(f"rerata 60 model         : AUC validasi {hasil[:,0].mean():.3f}, AUC uji {hasil[:,1].mean():.3f}")
