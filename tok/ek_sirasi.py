"""Ek sırası çiftleri: UD test cümlelerinde üç ya da daha çok parçalı kelimenin son iki eki yer değiştirir (evlerimizde -> evlerdeimiz).
Yanlış biçim eğitim metninde hiç geçmemiş olmalı.   python tok/ek_sirasi.py ekin3/ekin3.pt -> lm/ek_sirasi.json"""
import json, os, sys
import numpy as np, torch
K = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(K)); os.chdir(K)
from ekin3 import Ekin3
from ekin3.olc import DOSYA
from ekin3.veri import UD, bloklar, kucuk
torch.xpu.set_per_process_memory_fraction(.5)
e = Ekin3.yukle(os.path.join("..", sys.argv[1]), "xpu")
W = {x.split("\t")[0] for x in open("kelimeler.tsv", encoding="utf-8")}; r, C = np.random.default_rng(0), []
for d in DOSYA["test"] + DOSYA["dis"]:
    for m, T in bloklar(os.path.join(UD, d + ".conllu")):
        if not 25 < len(m) < 300: continue
        Y = e.coz(m, [[(b, b + len(f)) for f, b, _ in T]])[0]
        for t in r.permutation(len(T)):
            f = T[t][0]
            if not f.isalpha() or len(f) < 6: continue
            p = Y[t].parcalar
            if len(p) < 3: continue
            y = "".join(p[:-2] + [p[-1], p[-2]])
            if kucuk(y) == kucuk(f) or kucuk(y) in W: continue
            b = T[t][1]; C.append({"dogru": m, "yanlis": m[:b] + y + m[b + len(f):], "kelime": f, "bozuk": y}); break
    print(d, len(C), flush=True)
C = [C[i] for i in r.permutation(len(C))[:4000]]
json.dump(C, open("lm/ek_sirasi.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0); print(len(C), [(x["kelime"], x["bozuk"]) for x in C[:15]])
