import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from data_rumah import bangkitkan

X, y = bangkitkan(); y = np.log(y)
Xl, yl, Xv, yv, Xu, yu = X[:1600], y[:1600], X[1600:2000], y[1600:2000], X[2000:], y[2000:]
rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))

F_l = np.full(len(yl), yl.mean()); F_v = np.full(len(yv), yl.mean()); F_u = np.full(len(yu), yl.mean())
nu, riwayat = 0.1, []                                      # laju penyusutan  #<1>
for m in range(1, 601):
    sisa = yl - F_l                                        # negatif gradien loss kuadrat  #<2>
    t = DecisionTreeRegressor(max_depth=3, random_state=m).fit(Xl, sisa)
    F_l += nu * t.predict(Xl); F_v += nu * t.predict(Xv); F_u += nu * t.predict(Xu)
    riwayat.append((m, rmse(F_l, yl), rmse(F_v, yv), rmse(F_u, yu)))
r = np.array(riwayat); m_opt = int(r[r[:, 2].argmin(), 0])  # henti dini dari validasi  #<3>
print(f"boosting dari nol: pohon optimal {m_opt}, RMSE log uji {r[m_opt-1, 3]:.3f}, "
      f"setelah 600 pohon {r[-1, 3]:.3f}")
h = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.1, early_stopping=True,
                                  random_state=0).fit(np.r_[Xl, Xv], np.r_[yl, yv])
print(f"HistGradientBoosting: {h.n_iter_} iterasi, RMSE log uji {rmse(h.predict(Xu), yu):.3f}")
print(f"(derau pembangkit data: simpangan baku log 0.150)")
np.savetxt("gambar/bab08/boosting.dat", r[::5], header="m latih val uji", comments="", fmt="%.4f")
