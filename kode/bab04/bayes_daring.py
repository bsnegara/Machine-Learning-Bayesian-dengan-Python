import numpy as np
from data_beban import bangkitkan

suhu, libur, beban = bangkitkan()
def fitur(s, l):
    z = (s - 32) / 2
    return np.column_stack([np.ones_like(z), z, z**2, l])

alpha, beta = 1e-4, 1 / 12**2                      # presisi prior dan presisi derau  #<1>
D = 4
S_inv = alpha * np.eye(D); b = np.zeros(D)         # parameter natural posterior
for hari in range(60):                             # data datang satu hari sekali  #<2>
    phi = fitur(suhu[hari:hari+1], libur[hari:hari+1])[0]
    S_inv += beta * np.outer(phi, phi)
    b += beta * phi * beban[hari]
    if hari + 1 in (3, 10, 60):
        S = np.linalg.inv(S_inv); m = S @ b
        sd = np.sqrt(np.diag(S))
        print(f"hari {hari+1:2d}: w = {np.round(m, 1)} | sd = {np.round(sd, 1)}")

# Prediktif untuk hari kerja dengan suhu 30, 33, 37,5 C   #<3>
for s in [30.0, 33.0, 37.5]:
    phi = fitur(np.array([s]), np.array([0.0]))[0]
    rerata = phi @ m
    var_model = phi @ S @ phi                      # ketidakpastian w (epistemik)
    sd_total = np.sqrt(1 / beta + var_model)       # + derau (aleatorik)  #<4>
    print(f"suhu {s:4.1f}: {rerata:6.1f} MW +- {1.96*sd_total:5.1f} "
          f"(epistemik {np.sqrt(var_model):5.2f}, aleatorik {np.sqrt(1/beta):5.2f})")

grid = np.linspace(27, 39, 121)
P = fitur(grid, np.zeros_like(grid))
mu = P @ m; sdt = np.sqrt(1 / beta + np.einsum("ij,jk,ik->i", P, S, P))
sde = np.sqrt(np.einsum("ij,jk,ik->i", P, S, P))
np.savetxt("gambar/bab04/prediktif.dat", np.column_stack([grid, mu, mu-1.96*sdt, mu+1.96*sdt,
           mu-1.96*sde, mu+1.96*sde]), header="s mu lo hi elo ehi", comments="", fmt="%.3f")
k = libur[:60] == 0
np.savetxt("gambar/bab04/titik60.dat", np.column_stack([suhu[:60][k], beban[:60][k]]),
           header="s y", comments="", fmt="%.3f")
