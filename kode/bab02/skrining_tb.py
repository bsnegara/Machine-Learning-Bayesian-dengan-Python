import numpy as np

prev, sens, spes = 0.01, 0.90, 0.85        # prevalensi, sensitivitas, spesifisitas (ilustrasi)

# 1) Teorema Bayes dengan rumus
p_pos = sens * prev + (1 - spes) * (1 - prev)            #<1>
ppv = sens * prev / p_pos                                #<2>
npv = spes * (1 - prev) / (1 - p_pos)
print(f"P(rontgen positif)    = {p_pos:.4f}")
print(f"P(TB | positif)  PPV  = {ppv:.4f}")
print(f"P(sehat | negatif) NPV = {npv:.5f}")

# 2) Simulasi 100 ribu orang yang diskrining
rng = np.random.default_rng(0)
N = 100_000
tb = rng.random(N) < prev                                #<3>
positif = np.where(tb, rng.random(N) < sens, rng.random(N) > spes)
print(f"simulasi: {tb.sum()} TB, {positif.sum()} positif, "
      f"{(tb & positif).sum()} TB di antara yang positif -> {(tb & positif).sum()/positif.sum():.4f}")

# 3) Tes kedua (tes cepat molekuler) hanya untuk yang positif rontgen   #<4>
sens2, spes2 = 0.88, 0.98
p_tb = ppv
for hasil in ["positif", "negatif"]:
    if hasil == "positif":
        num, den = sens2 * p_tb, sens2 * p_tb + (1 - spes2) * (1 - p_tb)
    else:
        num, den = (1 - sens2) * p_tb, (1 - sens2) * p_tb + spes2 * (1 - p_tb)
    print(f"rontgen + lalu TCM {hasil}: P(TB) = {num/den:.4f}")
