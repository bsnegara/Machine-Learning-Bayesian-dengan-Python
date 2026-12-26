import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from data_survei import bangkitkan

X, kel = bangkitkan(n=600, seed=1)
P = PCA(2).fit_transform(X)
T = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)   #<1>
for nama, Y in [("PCA", P), ("t-SNE", T)]:
    tw = trustworthiness(X, Y, n_neighbors=10)          # tetangga di 2D juga tetangga asli?  #<2>
    print(f"{nama:5s}: trustworthiness {tw:.3f}")
np.savetxt("gambar/bab11/peta2d.dat", np.column_stack([P, T, kel]), header="p1 p2 t1 t2 k",
           comments="", fmt="%.3f")
