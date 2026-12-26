import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from data_rumah import bangkitkan

X, y = bangkitkan(); y = np.log(y)
Xl, yl, Xu, yu = X[:2000], y[:2000], X[2000:], y[2000:]
rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))

pohon = DecisionTreeRegressor(min_samples_leaf=2, random_state=0).fit(Xl, yl)
print(f"satu pohon dalam    : RMSE log latih {rmse(pohon.predict(Xl), yl):.3f}, uji {rmse(pohon.predict(Xu), yu):.3f}")

rng = np.random.default_rng(0)                             # bagging dari nol  #<1>
pred = []
for b in range(100):
    i = rng.integers(0, len(yl), len(yl))                  # sampel bootstrap
    t = DecisionTreeRegressor(min_samples_leaf=2, random_state=b).fit(Xl[i], yl[i])
    pred.append(t.predict(Xu))
pred = np.array(pred)
print(f"bagging 100 pohon   : RMSE log uji {rmse(pred.mean(0), yu):.3f}")

hutan = RandomForestRegressor(300, max_features=0.5, min_samples_leaf=2, oob_score=True,
                              random_state=0, n_jobs=-1).fit(Xl, yl)   #<2>
print(f"random forest       : RMSE log uji {rmse(hutan.predict(Xu), yu):.3f}, "
      f"R2 OOB {hutan.oob_score_:.3f}")
# sebaran prediksi antar-pohon: apakah dapat dipakai sebagai selang?  #<3>
P = np.array([t.predict(Xu) for t in hutan.estimators_])
lo, hi = np.percentile(P, [5, 95], axis=0)
print(f"cakupan selang 90% antar-pohon: {np.mean((yu >= lo) & (yu <= hi)):.2f}")
