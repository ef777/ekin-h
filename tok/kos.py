"""Dil modeli koşuları sırayla; her koşu ayrı süreç, biten atlanır, yarım kalan sürer.  python tok/kos.py"""
import os, subprocess, sys
K = os.path.dirname(os.path.abspath(__file__))
SIRA = [(a, t, "h") for t in range(3) for a in ("B", "H", "HB")] + [("G", t, "h") for t in range(3)]
for a, t, b in SIRA:
    if os.path.exists(os.path.join(K, "lm", f"{a}_{b}_{t}.json")): continue
    for deneme in range(3):
        if subprocess.run([sys.executable, "-u", os.path.join(K, "lm.py"), a, str(t), b]).returncode == 0: break
        print("yeniden deneniyor", a, t, b, flush=True)
    else:
        sys.exit(f"olmadı: {a} {t} {b}")
print("HEPSİ BİTTİ")
