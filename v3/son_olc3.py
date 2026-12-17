"""EKİN-3 test ve dış test; rakiplerle eşlenik fark.   python son_olc3.py <model.pt>   (ayarlar dev'de sabitlendikten sonra bir kez)"""
import json
import os
import pickle
import sys
import numpy as np
import torch
from veri3 import BURASI, Soz, kucuk, yukle3 as veri_yukle
import olcu
from model3 import yukle3
from ortak3 import cekirdek, coz, eski_bozuk, olc3, suz, yaz

torch.xpu.set_per_process_memory_fraction(.6)
m, B, E, SON = yukle3(sys.argv[1], "xpu"), veri_yukle(), olcu.bolum(), {}
r = np.random.default_rng(0)
RAKIP = {(a, d): pickle.load(open(os.path.join(BURASI, f"rakip3_{a}_{d}.pkl"), "rb")) for a in ("stanza", "udpipe") for d in ("boun", "imst", "kenet")}


def rakip(a, d, k, C):
    ac = lambda v: [[(u, [Soz(*s) for s in S]) for u, S in x] for x in v]
    if d != "eş":
        return ac(RAKIP[a, d][k])
    return ac([RAKIP[a, c.derlem][k][i] for i, c in enumerate(C)])


def satirlar(C, R):
    """her belirteç: cümle, ekli mi, lemma, tür, etiket, çekirdek"""
    S = []
    for i, (c, y) in enumerate(zip(C, R)):
        for t, (_, s) in zip(c.belirtecler, y):
            g, s = t.sozler[0], s[0]
            S.append((i, t.olculur and len(t.metin) >= 4 and t.kok < len(t.metin), kucuk(s.lemma) == g.lemma, s.tur == g.tur,
                      suz(s.ozellik) == suz(g.ozellik), cekirdek(s.ozellik) == cekirdek(g.ozellik)))
    return np.array(S, dtype=int)


def fark(a, b, ad):
    """cümle bazında yeniden örnekleme ile %95 aralık"""
    n, y = a[:, 0].max() + 1, {}
    for isim, sutun, sec in (("ekli lemma", 2, a[:, 1] == 1), ("lemma", 2, a[:, 1] >= 0), ("tür", 3, a[:, 1] >= 0), ("etiket", 4, a[:, 1] >= 0), ("ekli çekirdek", 5, a[:, 1] == 1)):
        t = np.bincount(a[sec, 0], minlength=n)
        d = np.bincount(a[sec, 0], (a[sec, sutun] - b[sec, sutun]).astype(float), n)
        o = [(lambda q: 100 * d[q].sum() / t[q].sum())(r.integers(0, n, n)) for _ in range(1000)]
        y[isim] = [100 * a[sec, sutun].mean(), 100 * b[sec, sutun].mean(), 100 * d.sum() / t.sum(), *np.percentile(o, [2.5, 97.5])]
    SON[ad] = {k: [round(float(x), 2) for x in v] for k, v in y.items()}
    print(f"   {ad:38s}", " | ".join(f"{k} {v[1]:.1f} fark {v[2]:+.2f} [{v[3]:+.2f} {v[4]:+.2f}]" for k, v in y.items()), flush=True)


for b in ("test", "dis"):
    C = B[b]
    for kip in ("temiz", "ascii", "hata1"):
        O = [(c.metin, [(t.bas, t.bas + len(t.metin), t.kok) for t in c.belirtecler]) for c in C] if kip == "temiz" else eski_bozuk(C, E[b], kip)
        R = {"?": coz(m, O)}
        for d in (["eş"] if b == "test" else ["boun", "imst", "kenet"]):
            R[d] = coz(m, O, [c.derlem for c in C] if d == "eş" else d)
        for d, y in R.items():
            SON[f"EKİN-3 {d}|{b}|{kip}"] = olc3(C, y)
            yaz(f"EKİN-3 [{d}] {b} {kip}", SON[f"EKİN-3 {d}|{b}|{kip}"])
        for a in ("stanza", "udpipe"):
            for d in R:
                if d == "?":
                    continue
                for ek in ([""] if kip == "temiz" else ["", "_d"]):
                    fark(satirlar(C, R[d]), satirlar(C, rakip(a, d, f"{b}|{kip}{ek}", C)), f"{a} {d} {b} {kip}{ek}")
json.dump(SON, open(os.path.join(BURASI, "sonuc3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
