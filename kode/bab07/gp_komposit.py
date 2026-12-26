import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ExpSineSquared, WhiteKernel, ConstantKernel as C
from data_sungai import bangkitkan

t, y, t_semua, benar = bangkitkan()
kernel = (C(1.0) * ExpSineSquared(length_scale=1.0, periodicity=365.0, periodicity_bounds="fixed")
          * RBF(length_scale=1000.0)                 # pola musiman yang boleh berubah pelan  #<1>
          + C(0.1) * RBF(length_scale=20.0)          # gangguan beberapa minggu  #<2>
          + WhiteKernel(0.01))                       # derau sensor
gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=0)
gp.fit(t[:, None], y)
k = gp.kernel_.get_params()
print(f"musiman : skala {np.sqrt(k['k1__k1__k1__k1__constant_value']):.2f}, "
      f"meluruh dalam {k['k1__k1__k2__length_scale']:.0f} hari")
print(f"gangguan: skala {np.sqrt(k['k1__k2__k1__constant_value']):.2f}, "
      f"panjang {k['k1__k2__k2__length_scale']:.1f} hari")

ts = t_semua[:, None]
m, s = gp.predict(ts, return_std=True)
masa_depan = t_semua >= t_semua[-1] - 119
siaga = 3.8                                          # tinggi muka air siaga (m), ilustrasi  #<3>
p_siaga = norm.sf(siaga, m, np.sqrt(s**2 - gp.kernel_.k2.noise_level * y.var()))
h = np.argmax(np.where(masa_depan, m, -np.inf))
i = np.searchsorted(t_semua, 435)
print(f"hari 435 (sensor mati): {m[i]:.2f} m +- {1.96*s[i]:.2f}")
print(f"puncak ramalan: hari {t_semua[h]:.0f}, {m[h]:.2f} m +- {1.96*s[h]:.2f}")
print(f"peluang maksimum melewati {siaga} m: {p_siaga[masa_depan].max():.2f}")    #<4>
print(f"cakupan selang 95% pada 120 hari ke depan: "
      f"{np.mean(np.abs(benar[masa_depan] - m[masa_depan]) < 1.96 * s[masa_depan]):.2f}")
np.savetxt("gambar/bab07/gp.dat", np.column_stack([t_semua, m, m - 1.96 * s, m + 1.96 * s, benar])[::3],
           header="t m lo hi benar", comments="", fmt="%.3f")
np.savetxt("gambar/bab07/obs.dat", np.column_stack([t, y]), header="t y", comments="", fmt="%.3f")
