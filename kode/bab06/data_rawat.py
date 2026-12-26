"""Data sintetis pasien rawat inap dari 8 rumah sakit: rawat inap ulang
dalam 30 hari (1) atau tidak (0)."""
import numpy as np

NAMA = ["umur", "lama_rawat", "n_diagnosis", "igd_6bln", "n_obat"]

def bangkitkan(n=4000, seed=0, bocor=False):
    rng = np.random.default_rng(seed)
    rs = rng.integers(0, 8, n)                                  # rumah sakit asal
    efek_rs = np.array([-1.1, -0.7, -0.3, 0.0, 0.2, 0.5, 0.8, 1.2])[rs]
    umur = np.clip(rng.normal(55, 16, n), 18, 95)
    lama = rng.gamma(2.0, 2.5, n)
    ndiag = rng.poisson(2 + (umur - 55) / 25).clip(0)
    igd = rng.poisson(0.6 + 0.3 * (ndiag > 3), n)
    obat = rng.poisson(4 + ndiag, n)
    logit = (-2.6 + 0.02 * (umur - 55) + 0.08 * (lama - 5) + 0.18 * (ndiag - 2)
             + 0.45 * igd + 0.03 * (obat - 6) + efek_rs)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = np.column_stack([umur, lama, ndiag, igd, obat])
    if bocor:   # jumlah kunjungan kontrol yang DIJADWALKAN ULANG setelah pulang
        kontrol = rng.poisson(0.3 + 1.5 * y)
        X = np.column_stack([X, kontrol])
    return X, y, rs
