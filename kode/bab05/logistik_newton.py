import numpy as np
from sklearn.linear_model import LogisticRegression
from data_mahasiswa import bangkitkan, NAMA

X, y = bangkitkan()
mu, sd = X.mean(0), X.std(0)
Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])           # bias + fitur baku

def sigmoid(a): return 1 / (1 + np.exp(-a))
w = np.zeros(Z.shape[1])
for it in range(25):                                            # Newton-Raphson (IRLS)  #<1>
    p = sigmoid(Z @ w)
    g = Z.T @ (p - y)                                           # gradien NLL
    H = Z.T @ (Z * (p * (1 - p))[:, None])                      # Hessian  #<2>
    langkah = np.linalg.solve(H, g)
    w -= langkah
    if np.abs(langkah).max() < 1e-10:
        break
print(f"konvergen dalam {it+1} iterasi")
sk = LogisticRegression(alpha=0.0, max_iter=1000).fit((X - mu) / sd, y)   # tanpa regularisasi
se = np.sqrt(np.diag(np.linalg.inv(H)))                         # galat baku dari Hessian  #<3>
print("fitur      w(NumPy)  w(sklearn)   galat baku  rasio odds per 1 sd")
for nama, a, b, s in zip(["bias"] + NAMA, w, np.r_[sk.intercept_, sk.coef_[0]], se):
    print(f"{nama:9s} {a:9.3f} {b:10.3f} {s:11.3f}  {np.exp(a):8.2f}")
