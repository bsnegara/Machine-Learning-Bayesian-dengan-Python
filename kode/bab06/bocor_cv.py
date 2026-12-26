import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, GroupKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from data_rawat import bangkitkan

X, y, rs = bangkitkan()
print(f"pasien {len(y)}, proporsi rawat ulang {y.mean():.3f}")
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))   #<1>

# 1) Kebocoran: fitur yang baru tercatat SETELAH pasien pulang
Xb, yb, _ = bangkitkan(bocor=True)
for nama, XX in [("tanpa fitur bocor", X), ("dengan fitur bocor", Xb)]:
    s = cross_val_score(model, XX, y, cv=KFold(5, shuffle=True, random_state=0), scoring="roc_auc")
    print(f"{nama:19s}: AUC CV {s.mean():.3f}")

# 2) Identitas RS sebagai fitur: CV acak vs CV per RS             #<2>
Xr = np.column_stack([X, OneHotEncoder(sparse_output=False).fit_transform(rs[:, None])])
acak = cross_val_score(model, Xr, y, cv=KFold(5, shuffle=True, random_state=0), scoring="roc_auc")
grup = cross_val_score(model, Xr, y, cv=GroupKFold(4), groups=rs, scoring="roc_auc")   #<3>
print(f"CV acak (RS sudah dikenal) : AUC {acak.mean():.3f} +- {acak.std():.3f}")
print(f"CV per RS (RS baru)        : AUC {grup.mean():.3f} +- {grup.std():.3f}")
