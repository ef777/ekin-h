"""Rakip çıktılarından özet: her model ve 'eş derlem' (her test cümlesi kendi derleminin modeliyle)"""
import glob, pickle, sys
from veri3 import yukle3, Soz
from ortak3 import olc3, yaz
B = yukle3()
for ar in ("stanza", "udpipe"):
    R = {m: {k: [[(u, [Soz(*s) for s in S]) for u, S in x] for x in v] for k, v in pickle.load(open(f"rakip3_{ar}_{m}.pkl", "rb")).items()} for m in ("boun", "imst", "kenet")}
    for k in R["boun"]:
        C = B[k.split("|")[0]]
        for m in R: yaz(f"{ar} {m} {k}", olc3(C, R[m][k]))
        if k.startswith("test"): yaz(f"{ar} EŞ DERLEM {k}", olc3(C, [R[c.derlem][k][i] for i, c in enumerate(C)]))
