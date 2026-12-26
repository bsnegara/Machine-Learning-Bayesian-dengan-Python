# Machine Learning Bayesian dengan Python

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25649757.svg)](https://doi.org/10.5281/zenodo.25649757)

Kode pendamping buku **Machine Learning Bayesian dengan Python: Inferensi, Model Laten, dan Kuantifikasi Ketidakpastian**
karya Benny Sukma Negara (Nalar Press Indonesia, 2027).

Setiap listing di buku adalah satu skrip di folder `kode/babNN/`. Hampir semua algoritma ditulis sendiri dengan NumPy;
scikit-learn dipakai sebagai pembanding. Semua data dibangkitkan secara sintetis, jadi tidak perlu mengunduh apa pun,
dan tidak ada skrip yang memerlukan GPU.

## Memasang

```bash
git clone https://github.com/bsnegara/Machine-Learning-Bayesian-dengan-Python.git
cd Machine-Learning-Bayesian-dengan-Python
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Diuji dengan Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.10, dan Matplotlib 3.11.

## Menjalankan

Jalankan skrip dari akar repositori, karena skrip menulis berkas data gambar ke `gambar/babNN/`:

```bash
python3 kode/bab12/kalman_gps.py
```

Untuk menjalankan semua listing satu atau beberapa bab sekaligus dan menyimpan keluarannya ke `kode/babNN/keluaran/`:

```bash
python3 alat/jalankan.py bab13 bab14     # tanpa argumen: semua bab (sekitar 1,5 menit)
```

Folder `kode/babNN/keluaran/` berisi keluaran yang tercetak di buku, sehingga hasil Anda dapat dibandingkan langsung.
Angka dapat berbeda di digit terakhir pada versi pustaka atau sistem operasi yang lain.

Jenis berkas di setiap folder bab:
- **listing**: skrip yang dicetak di buku;
- `data_*.py`: pembangkit data sintetis yang diimpor listing di folder yang sama;
- `modul_*.py`: kode pendukung yang dipakai beberapa listing (misalnya MLP di Bab 14).

Catatan: `kode/bab13/vi_hirarki.py` memakai sampel yang disimpan `kode/bab13/hmc_hirarki.py`, jadi jalankan HMC lebih dulu.

## Isi

| Bab | Topik | Kasus (data sintetis) |
|---|---|---|
| 1 | Memperbarui keyakinan, uji A/B, Thompson sampling | klik iklan toko daring |
| 2 | Peluang, teori keputusan, informasi | skrining TB |
| 3 | Distribusi konjugat dan estimasi | penumpang halte, waktu tempuh, keluhan penumpang |
| 4 | Regresi linear Bayesian, evidence, lasso | beban listrik kota |
| 5 | Klasifikasi generatif dan logistik, Laplace, softmax | mahasiswa tahun pertama |
| 6 | Evaluasi, kebocoran data, ROC/PR, reliabilitas | rawat inap ulang |
| 7 | Kernel, proses Gaussian, SVM | muka air sungai, mutu biji kopi |
| 8 | Pohon keputusan, hutan acak, boosting, Shapley | harga rumah |
| 9 | Jaringan Bayes, MRF, intervensi | gangguan BTS, citra sawah |
| 10 | GMM dan EM, pemilihan K, DBSCAN | pelanggan RFM, episenter gempa |
| 11 | PCA, analisis faktor, ICA, t-SNE | survei kepuasan layanan publik |
| 12 | Rantai Markov, HMM, Baum–Welch, filter Kalman | moda transportasi, sensor ponsel, GPS ojek daring |
| 13 | Metropolis, Gibbs, HMC, inferensi variasional, LDA | puskesmas, antrean poli, aduan warga |
| 14 | MLP dari nol, ansambel, atensi | digit meteran listrik, pesan empat bahasa |
| 15 | Kalibrasi, prediksi konformal, keadilan | prakiraan hujan, sewa kos, seleksi beasiswa |

## Mengutip

Buku:

> Negara, B. S. (2027). *Machine Learning Bayesian dengan Python: Inferensi, Model Laten, dan Kuantifikasi Ketidakpastian*. Pekanbaru: Nalar Press Indonesia.

Kode:

> Negara, B. S. (2026). *Machine Learning Bayesian dengan Python: kode pendamping buku* [Perangkat lunak]. Zenodo. https://doi.org/10.5281/zenodo.25649757
