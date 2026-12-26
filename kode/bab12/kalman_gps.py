import numpy as np

rng = np.random.default_rng(5)
dt, T = 1.0, 240                                     # satu titik GPS per detik, 4 menit
F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])   # kecepatan tetap  #<1>
H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
q, r = 0.6, 8.0                                      # derau percepatan (m/s2), derau GPS (m)
G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
Q = q**2 * G @ G.T; R = r**2 * np.eye(2)
s = np.zeros((T, 4)); s[0] = [0, 0, 8, 2]            # lintasan sebenarnya pengemudi
for t in range(1, T):
    s[t] = F @ s[t - 1] + G @ rng.normal(0, q, 2)
y = s[:, :2] + rng.normal(0, r, (T, 2))
hilang = np.zeros(T, bool); hilang[110:140] = True   # 30 detik di bawah jalan layang  #<2>

m = np.zeros((T, 4)); P = np.zeros((T, 4, 4)); mp = np.zeros((T, 4)); Pp = np.zeros((T, 4, 4))
m_ = np.r_[y[0], 0, 0]; P_ = np.diag([r**2, r**2, 100, 100])
for t in range(T):
    if t > 0:                                        # prediksi  #<3>
        m_ = F @ m[t - 1]; P_ = F @ P[t - 1] @ F.T + Q
    mp[t], Pp[t] = m_, P_
    if hilang[t]:
        m[t], P[t] = m_, P_; continue
    S = H @ P_ @ H.T + R
    K = P_ @ H.T @ np.linalg.inv(S)                  # Kalman gain  #<4>
    m[t] = m_ + K @ (y[t] - H @ m_); P[t] = (np.eye(4) - K @ H) @ P_
ms = m.copy(); Ps = P.copy()                         # penghalus Rauch-Tung-Striebel  #<5>
for t in range(T - 2, -1, -1):
    J = P[t] @ F.T @ np.linalg.inv(Pp[t + 1])
    ms[t] = m[t] + J @ (ms[t + 1] - mp[t + 1]); Ps[t] = P[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T
galat = lambda e: np.sqrt(np.mean(np.sum(e**2, 1)))
ada = ~hilang
print(f"GPS mentah   : RMSE {galat(y[ada] - s[ada, :2]):5.2f} m")
print(f"filter Kalman: RMSE {galat(m[ada, :2] - s[ada, :2]):5.2f} m (ada sinyal), "
      f"{galat(m[hilang, :2] - s[hilang, :2]):5.2f} m (hilang)")
print(f"penghalus RTS: RMSE {galat(ms[ada, :2] - s[ada, :2]):5.2f} m (ada sinyal), "
      f"{galat(ms[hilang, :2] - s[hilang, :2]):5.2f} m (hilang)")
print(f"simpangan baku posisi di akhir celah: filter {np.sqrt(P[139, 0, 0]):.1f} m, "
      f"penghalus {np.sqrt(Ps[139, 0, 0]):.1f} m")
np.savetxt("gambar/bab12/gps.dat", np.column_stack([s[:, :2], np.where(hilang[:, None], np.nan, y), m[:, :2], ms[:, :2]]),
           header="sx sy yx yy fx fy hx hy", comments="", fmt="%.2f")
