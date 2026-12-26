"""Menjalankan semua skrip kode/babNN/*.py dari akar proyek dan menyimpan
keluarannya ke kode/babNN/keluaran/<nama>.txt. Buku membaca berkas
keluaran ini lewat \\keluaran{...}, jadi yang tercetak selalu keluaran asli.
Pemakaian: python alat/jalankan.py [bab01 bab02 ...]"""
import subprocess, sys, pathlib, time
akar = pathlib.Path(__file__).resolve().parent.parent
bab = sys.argv[1:] or sorted(p.name for p in (akar / "kode").glob("bab*"))
for b in bab:
    d = akar / "kode" / b
    (d / "keluaran").mkdir(exist_ok=True)
    for f in sorted(p for p in d.glob("*.py") if not p.name.startswith(("data_", "modul_"))):
        t = time.time()
        r = subprocess.run([sys.executable, str(f.relative_to(akar))], cwd=akar,
                           capture_output=True, text=True)
        if r.returncode:
            print(f"GAGAL {f.relative_to(akar)}\n{r.stderr}"); sys.exit(1)
        (d / "keluaran" / (f.stem + ".txt")).write_text(r.stdout)
        print(f"{f.relative_to(akar)}  ({time.time()-t:.1f} dtk, {len(r.stdout.splitlines())} baris)")
