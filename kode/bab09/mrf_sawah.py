import numpy as np

rng = np.random.default_rng(3)
H, W = 80, 120
yy, xx = np.mgrid[0:H, 0:W]
# peta sebenarnya: petak sawah (+1) di antara jalan, permukiman, dan sungai (-1)
x_benar = np.where(((xx // 20 + yy // 16) % 3 != 0) & (np.abs(yy - 0.4 * xx - 20) > 6), 1, -1)
balik = rng.random((H, W)) < 0.2                    # 20% piksel klasifikasi awal salah  #<1>
y = np.where(balik, -x_benar, x_benar)

def jumlah_tetangga(x):
    s = np.zeros_like(x, dtype=float)
    s[1:] += x[:-1]; s[:-1] += x[1:]; s[:, 1:] += x[:, :-1]; s[:, :-1] += x[:, 1:]
    return s

beta, eta = 1.0, 1.4                                # bobot kehalusan & kesetiaan data  #<2>
x = y.copy()                                        # ICM: tiap piksel memilih nilai terbaik
for it in range(10):
    for paritas in (0, 1):                          # pola papan catur: tetangga tak saling ubah
        m = (yy + xx) % 2 == paritas
        lokal = beta * jumlah_tetangga(x) + eta * y  #<3>
        x[m] = np.where(lokal[m] >= 0, 1, -1)
print(f"akurasi data mentah: {np.mean(y == x_benar):.3f}")
print(f"akurasi ICM        : {np.mean(x == x_benar):.3f}")

x = y.copy().astype(float); rata = np.zeros_like(x)  # Gibbs: undi menurut peluang  #<4>
for it in range(200):
    for paritas in (0, 1):
        m = (yy + xx) % 2 == paritas
        lokal = beta * jumlah_tetangga(x) + eta * y
        p1 = 1 / (1 + np.exp(-2 * lokal))
        x[m] = np.where(rng.random((H, W))[m] < p1[m], 1, -1)
    if it >= 50:
        rata += (x == 1)
p_sawah = rata / 150
print(f"akurasi Gibbs (P>0.5): {np.mean(np.where(p_sawah > 0.5, 1, -1) == x_benar):.3f}")
ragu = (p_sawah > 0.2) & (p_sawah < 0.8)
print(f"piksel ragu (0.2<P<0.8): {ragu.mean():.3f}, akurasi di sana {np.mean(np.where(p_sawah>0.5,1,-1)[ragu]==x_benar[ragu]):.2f}")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for nama, A, cm in [("benar", x_benar, "Greens"), ("mentah", y, "Greens"), ("gibbs", p_sawah, "BrBG")]:
    plt.imsave(f"gambar/bab09/sawah-{nama}.png", A, cmap=cm, vmin=-1.2 if nama != "gibbs" else 0, vmax=1)
