import numpy as np

def H(p):                                                 # entropi Bernoulli dalam bit  #<1>
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

def info_tes(prior, sens, spes):
    p_pos = sens * prior + (1 - spes) * (1 - prior)
    post_pos = sens * prior / p_pos
    post_neg = (1 - sens) * prior / (1 - p_pos)
    sisa = p_pos * H(post_pos) + (1 - p_pos) * H(post_neg)   #<2>
    return H(prior) - sisa                                # informasi bersama  #<3>

for prior in [0.01, 0.10, 0.30]:
    print(f"prior {prior:.2f}: H = {H(prior):.4f} bit | "
          f"I(rontgen) = {info_tes(prior, 0.90, 0.85):.4f} | "
          f"I(TCM) = {info_tes(prior, 0.88, 0.98):.4f}")

# KL divergence: seberapa jauh keyakinan model q dari kenyataan p   #<4>
p = np.array([0.01, 0.99]); q = np.array([0.20, 0.80])
print(f"KL(p||q) = {np.sum(p*np.log2(p/q)):.4f} bit, KL(q||p) = {np.sum(q*np.log2(q/p)):.4f} bit")
x = np.linspace(0.001, 0.999, 200)
np.savetxt("gambar/bab02/entropi.dat", np.column_stack([x, H(x)]), header="p H",
           comments="", fmt="%.4f")
