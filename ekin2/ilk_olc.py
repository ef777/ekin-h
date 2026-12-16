"""İlk EKİN bölücüsü (v0.1), EKİN-2 ile aynı test ve aynı ölçüyle."""
import sys, json, torch; sys.path.insert(0, "..")
from olcu import *
from ekin.bolucu import Bolucu
B = bolum(); b = Bolucu.yukle("../ekin_bolucu.safetensors", "cpu"); R = {}
for ad in ("test", "dis"):
    C = B[ad]; S = [None] * len(C); sira = sorted(range(len(C)), key=lambda i: len(C[i].metin))
    for j in range(0, len(sira), 32):
        g = sira[j:j+32]
        for i, r in zip(g, b.sinirlar([C[i].metin for i in g])): S[i] = r[0]
    T = []
    for c, s in zip(C, S):
        T.append([min((p - k.bas for p in s if k.bas < p < k.bas + len(k.metin)), default=len(k.metin)) for k in c.kelimeler])
    R[ad] = olc(C, T); satir("ilk EKIN " + ad, R[ad])
json.dump(R, open("ilk_olc.json", "w"))
