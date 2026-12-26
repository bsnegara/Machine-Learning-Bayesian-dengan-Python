import numpy as np
from data_beban import bangkitkan

suhu, libur, beban = bangkitkan()
def fitur(suhu, libur, derajat):                       # matriks desain Phi  #<1>
    z = (suhu - 32) / 2                                # skala agar pangkat tidak meledak
    return np.column_stack([z**k for k in range(derajat + 1)] + [libur])

latih, uji = slice(0, 250), slice(250, None)
for d in [1, 2, 3, 6, 10]:
    Phi = fitur(suhu, libur, d)
    w, *_ = np.linalg.lstsq(Phi[latih], beban[latih], rcond=None)   #<2>
    sisa = beban[latih] - Phi[latih] @ w
    sigma = np.sqrt(np.mean(sisa**2))                  # MLE simpangan baku derau  #<3>
    rmse_uji = np.sqrt(np.mean((beban[uji] - Phi[uji] @ w) ** 2))
    print(f"derajat {d:2d}: sigma latih {sigma:5.2f} | RMSE uji {rmse_uji:6.2f} | "
          f"efek libur {w[-1]:6.1f} MW")
