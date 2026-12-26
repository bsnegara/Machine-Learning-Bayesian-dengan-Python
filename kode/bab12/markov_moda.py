import numpy as np

moda = ["motor", "angkot", "bus/KRL", "jalan"]
# P[i, j] = peluang besok memakai moda j bila hari ini moda i (ilustratif)  #<1>
P = np.array([[0.80, 0.05, 0.10, 0.05],
              [0.30, 0.45, 0.15, 0.10],
              [0.15, 0.05, 0.75, 0.05],
              [0.25, 0.15, 0.20, 0.40]])
assert np.allclose(P.sum(1), 1)
x = np.array([0, 1, 0, 0])                       # hari ini naik angkot
for hari in [1, 7, 30]:
    print(f"setelah {hari:2d} hari:", np.round(x @ np.linalg.matrix_power(P, hari), 3))   #<2>
w, V = np.linalg.eig(P.T)                        # distribusi stasioner: vektor eigen kiri  #<3>
pi = np.real(V[:, np.argmin(np.abs(w - 1))]); pi /= pi.sum()
print("stasioner      :", np.round(pi, 3))
print("lama rata-rata tetap di moda yang sama (hari):", np.round(1 / (1 - np.diag(P)), 1))   #<4>
