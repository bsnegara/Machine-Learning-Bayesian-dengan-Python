import numpy as np

rng = np.random.default_rng(5)
n = 1200                                            # status akhir: 0 tepat waktu, 1 terlambat, 2 putus
ipk = np.clip(rng.normal(3.0, 0.45, n), 1.0, 4.0)
sks = np.clip(rng.normal(36, 6, n), 6, 48)          # SKS lulus di tahun pertama
W_benar = np.array([[0.0, 0.0, 0.0], [-1.5, -1.2, 0.0], [-2.5, -2.8, -1.0]])
F = np.column_stack([np.ones(n), (ipk - 3) / 0.45, (sks - 36) / 6])
logit = F @ W_benar.T + np.array([0, 0.3, -0.8])
P = np.exp(logit - logit.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
y = np.array([rng.choice(3, p=p) for p in P])
Y = np.eye(3)[y]                                    # one-hot  #<1>

W = np.zeros((3, 3)); lr = 0.5
for epoch in range(2000):                           # gradient descent pada cross-entropy
    A = F @ W.T
    A -= A.max(1, keepdims=True)                    # stabil numerik  #<2>
    Q = np.exp(A); Q /= Q.sum(1, keepdims=True)
    W -= lr * (Q - Y).T @ F / n                     # gradien softmax: (q - y) x  #<3>
ce = -np.mean(np.log(Q[np.arange(n), y]))
pred = Q.argmax(1)
print(f"cross-entropy {ce:.4f} | akurasi {np.mean(pred == y):.3f}")
print("matriks konfusi (baris = sebenarnya, kolom = prediksi)")
for k, nama in enumerate(["tepat", "telat", "putus"]):
    print(f"  {nama}: {np.bincount(pred[y == k], minlength=3)}")
q = Q[y == 2, 2]
print(f"yang sebenarnya putus: rerata P(putus) {q.mean():.3f}")   #<4>
print(f"proporsi dengan P(putus) > 0.3: {np.mean(q > 0.3):.2f}")
