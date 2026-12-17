"""Kelime -> kök uzunluğu tablosu (kok3.tsv). Cümle içinde görülmüş kelimede çoğunluk oyu, ötekilerde EKİN-3'ün tek kelimeye verdiği cevap.
python tok/kok_yap.py ekin3/ekin3.pt"""
import collections
import os
import pickle
import sys
import time
import numpy as np
import torch
K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(K))
from ekin3.ag import ONEK, yukle
from ekin3.veri import girdi, kucuk
torch.xpu.set_per_process_memory_fraction(.6)
m = yukle(sys.argv[1], "xpu")
W = [x.split("\t")[0] for x in open(os.path.join(K, "kelimeler.tsv"), encoding="utf-8")]
W.sort(key=len)
R, t = {}, time.time()
with torch.no_grad(), torch.autocast("xpu", dtype=torch.bfloat16):
    for q in range(0, len(W), 2048):
        P = W[q:q + 2048]
        X, D = girdi(P, [0] * len(P))
        k = m.harfler(torch.from_numpy(X).to("xpu"), torch.from_numpy(D).to("xpu"))[1]["kok"].float().cpu().numpy()
        for w, o in zip(P, k):
            R[w] = 1 + int(o[ONEK + 1:ONEK + 1 + len(w)].argmax())
print(len(W), "kelime", round(time.time() - t), "sn", flush=True)
oy = collections.defaultdict(collections.Counter)
for metin, T, _ in pickle.load(open(os.path.join(K, "..", "v3", "sozde3.pkl"), "rb")):
    for x in T:
        w = x[1]
        w = w.split("'")[0].split("’")[0]
        if w.isalpha() and len(w) >= 3:
            oy[kucuk(w)][min(x[2], len(w))] += 1
d = n = 0
for w, c in oy.items():
    if w in R and sum(c.values()) >= 3:
        n += 1
        y = c.most_common(1)[0][0]
        d += y != R[w]
        R[w] = y
print("cümle içinden oylanan", n, "; tek kelimeye verilen cevaptan farklı %", round(100 * d / n, 1))
open(os.path.join(K, "kok3.tsv"), "w", encoding="utf-8", newline="\n").writelines(f"{w}\t{k}\n" for w, k in R.items())
