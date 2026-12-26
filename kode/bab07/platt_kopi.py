import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from data_kopi import bangkitkan

X, y = bangkitkan(n=2000, seed=1)
mu, sd = X[:1200].mean(0), X[:1200].std(0); Z = (X - mu) / sd
Zl, yl, Zu, yu = Z[:1200], y[:1200], Z[1200:], y[1200:]
svm = SVC(kernel="rbf", C=10, gamma=0.3).fit(Zl, yl)
f_u = svm.decision_function(Zu)
print(f"rentang skor SVM: [{f_u.min():.2f}, {f_u.max():.2f}] (bukan peluang)")

f_cv = cross_val_predict(SVC(kernel="rbf", C=10, gamma=0.3), Zl, yl, cv=5,
                         method="decision_function")     # skor di luar sampel  #<1>
platt = LogisticRegression().fit(f_cv[:, None], yl)       # p = sigma(A f + B)  #<2>
p = platt.predict_proba(f_u[:, None])[:, 1]
A, B = platt.coef_[0, 0], platt.intercept_[0]
print(f"Platt: A = {A:.2f}, B = {B:.2f}")
naif = 1 / (1 + np.exp(-f_u))                             # sigmoid langsung tanpa penyetelan
for nama, q in [("sigmoid(f) naif", naif), ("Platt", p)]:
    q = np.clip(q, 1e-6, 1 - 1e-6)
    print(f"{nama:15s}: Brier {np.mean((q - yu)**2):.4f} | "
          f"log loss {-np.mean(yu*np.log(q) + (1-yu)*np.log(1-q)):.4f}")
