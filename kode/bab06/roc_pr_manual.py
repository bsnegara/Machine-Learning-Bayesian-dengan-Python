import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from data_rawat import bangkitkan

X, y, _ = bangkitkan()
Xl, yl, Xu, yu = X[:3000], y[:3000], X[3000:], y[3000:]
m = LogisticRegression(max_iter=2000).fit((Xl - Xl.mean(0)) / Xl.std(0), yl)
s = m.predict_proba((Xu - Xl.mean(0)) / Xl.std(0))[:, 1]

urut = np.argsort(-s)                               # skor tertinggi lebih dulu  #<1>
yy = yu[urut]
tp = np.cumsum(yy); fp = np.cumsum(1 - yy)          # ambang turun satu per satu
tpr = np.r_[0, tp / yy.sum()]; fpr = np.r_[0, fp / (1 - yy).sum()]
presisi = tp / np.arange(1, len(yy) + 1)
auc_trap = np.trapezoid(tpr, fpr)                   # luas di bawah ROC  #<2>

pos, neg = s[yu == 1], s[yu == 0]                   # AUC = P(skor pos > skor neg)  #<3>
auc_rank = np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :])
ap = np.sum(presisi * yy) / yy.sum()                # average precision  #<4>
print(f"AUC trapesium {auc_trap:.4f} | AUC peringkat {auc_rank:.4f} | sklearn {roc_auc_score(yu, s):.4f}")
print(f"AP manual {ap:.4f} | sklearn {average_precision_score(yu, s):.4f} | prevalensi {yu.mean():.3f}")
for k in [50, 100, 200]:
    print(f"{k:3d} pasien teratas: presisi {presisi[k-1]:.2f}, recall {tp[k-1]/yy.sum():.2f}")
idx = np.unique(np.r_[np.linspace(0, len(tpr) - 1, 120).astype(int)])
np.savetxt("gambar/bab06/roc.dat", np.column_stack([fpr[idx], tpr[idx]]), header="fpr tpr", comments="", fmt="%.4f")
rec = tp / yy.sum(); idx = np.linspace(4, len(rec) - 1, 120).astype(int)
np.savetxt("gambar/bab06/pr.dat", np.column_stack([rec[idx], presisi[idx]]), header="rec pre", comments="", fmt="%.4f")
