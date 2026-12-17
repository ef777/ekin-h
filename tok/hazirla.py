"""Küçük deneme kümeleri ve test kümeleri. Test metinleri eğitimde geçmez (web_test ayrı parça; wiki/haber doğrulama dosyası)."""
import numpy as np, re, sys
sys.path.insert(0, "..")
from ekin3.veri import UD, bloklar
from ekin3.olc import KLAV
import os
from ekin3.veri import ASC
w = open("web_test.bin", "rb").read().split(b"\0")
print(len(w), "web test belgesi")
open("t_web.bin", "wb").write(b"\0".join(w[:3000]))
d = open("../veri/dogrulama.bin", "rb").read()
open("t_wiki.bin", "wb").write(b"\0".join(x.decode("utf-8", "ignore").encode() for x in d.split(b"\0")))
C = [m for f in ("boun-test", "kenet-test", "imst-test", "pud-test", "gb-test") for m, _ in bloklar(os.path.join(UD, f + ".conllu"))]
open("t_haber.bin", "wb").write(b"\0".join(" ".join(C[i:i + 20]).encode() for i in range(0, len(C), 20)))
t = b"\0".join(w[:3000]).decode()
r = np.random.default_rng(0)
def boz(m):
    k = m[0]
    i = int(r.integers(0, len(k)))
    return k[:i] + KLAV[int(r.integers(0, len(KLAV)))] + k[i + 1:] if r.random() < .15 else k
open("t_bozuk.bin", "wb").write(re.sub(r"[^\W\d_]{4,}", boz, t).translate(ASC).encode())
