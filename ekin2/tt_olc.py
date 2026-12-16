"""TurkishTokenizer (kök sözlüğü + BPE): kelimenin ilk parçası kökün bittiği yerde mi bitiyor"""
import sys, json, numpy as np; sys.path.insert(0, "tt_lib")
from turkish_tokenizer import TurkishTokenizer; import ince as I; from veri import *; from olcu import *
t = TurkishTokenizer(); B = bolum(); H = {}; R = {}
def ilk(w):
    if w not in H:
        p = [t.decode([x]).strip() for x in t.encode(w)]; p = [x for x in p if x and not x.startswith("<")]
        a = kucuk(p[0]) if p else ""
        H[w] = len(w) if len(p) < 2 else len(a) if sum(map(len, p)) == len(w) else (kok_uzunlugu(w, a, "NOUN") or len(a))
    return H[w]
for b in ("test", "dis"):
    for kip in ("temiz", "ascii", "hata1"):
        r = np.random.default_rng(0); d = e = y = yd = 0
        for c in B[b]:
            m, W = I.boz(c, r, kip)
            for k, (a, z, g) in zip(c.kelimeler, W):
                if len(k.metin) < 4: continue
                ok = ilk(m[a:z]) == g - a
                if k.kok < len(k.metin): e += 1; d += ok
                else: y += 1; yd += ok
        R[f"{b}|{kip}"] = dict(ekli=100*d/e, yalin=100*yd/y, n_ekli=e); print(b, kip, R[f"{b}|{kip}"], flush=True)
json.dump(R, open("tt.json", "w"))
