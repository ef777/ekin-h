"""Dil modeli koşuları sırayla; her koşu ayrı süreç, biten atlanır, yarım kalan sürer.  python tok/kos.py"""
import os, subprocess, sys
K = os.path.dirname(os.path.abspath(__file__))
SIRA = [(a, t, "h") for t in range(3) for a in ("B", "H", "HB")] + [("G", t, "h") for t in range(3)]
def sira():
    """python tok/kos.py sira.txt: satırlar "H+F3:0:h"; dosya her koşudan sonra yeniden okunur"""
    if len(sys.argv) > 1 and sys.argv[1].endswith(".txt"):
        return [(a, int(t), b) for a, t, b in (x.strip().split(":") for x in open(sys.argv[1], encoding="utf-8") if x.strip() and x[0] != "#")]
    return [(a, int(t), b) for a, t, b in (x.split(":") for x in sys.argv[1:])] or SIRA


while True:
    kalan = [x for x in sira() if not os.path.exists(os.path.join(K, "lm", "%s_%s_%s.json" % (x[0], x[2], x[1])))]
    if not kalan: break
    a, t, b = kalan[0]
    for deneme in range(3):
        if subprocess.run([sys.executable, "-u", os.path.join(K, "lm.py"), a, str(t), b]).returncode == 0: break
        print("yeniden deneniyor", a, t, b, flush=True)
    else:
        sys.exit(f"olmadı: {a} {t} {b}")
print("HEPSİ BİTTİ")
