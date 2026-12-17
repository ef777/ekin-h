"""Stanza ve UDPipe 2: EKİN-3 ile aynı cümlelerde lemma, tür ve ek etiketleri.   python rakip3.py stanza|udpipe boun|imst|kenet
Cümle bölümü verilir, belirteçleme araca bırakılır. Çıktı: rakip3_<araç>_<model>.pkl = {"test|temiz": [[(kök, [Soz]) ...] ...]}"""
import json
import os
import pickle
import re
import sys
import time
import urllib.parse
import urllib.request
import numpy as np
from veri3 import BURASI, V2, Soz, lemma_duzelt, yukle3
import olcu
from veri import kucuk
from ortak3 import eski_bozuk, olc3, yaz

ARAC, MODEL = sys.argv[1:3]
SURUM = os.environ.get("SURUM", "2.17-251125")
MWT = MODEL in ("boun", "imst")


def udpipe(L):
    d = urllib.parse.urlencode({"model": f"turkish-{MODEL}-ud-{SURUM}", "tokenizer": "presegmented;ranges", "tagger": "", "data": "\n".join(L)}).encode()
    for _ in range(5):
        try:
            y = json.load(urllib.request.urlopen(urllib.request.Request("https://lindat.mff.cuni.cz/services/udpipe/api/process", d), timeout=300))["result"]
            break
        except Exception as h:
            print("yeniden:", h, flush=True)
            time.sleep(10)
    bas, S = np.cumsum([0] + [len(x) + 1 for x in L]), [[] for _ in L]
    R, i = [x.split("\t") for x in y.split("\n") if x and x[0] != "#"], 0
    while i < len(R):
        s, P = R[i], [R[i]]
        if "-" in s[0]:
            a, z = map(int, s[0].split("-"))
            P = R[i + 1:i + 2 + z - a]
            i += len(P)
        i += 1
        a, z = map(int, re.search(r"TokenRange=(\d+):(\d+)", s[9]).groups())
        c = int(np.searchsorted(bas, a, "right")) - 1
        S[c].append((a - bas[c], z - bas[c], [Soz(p[1], lemma_duzelt(p[2], p[3]), p[3], p[5]) for p in P]))
    time.sleep(1)
    return S


def stanza_kur():
    sys.path.insert(0, os.path.join(V2, "stanza_lib"))
    import stanza
    from stanza.pipeline.core import DownloadMethod
    nlp = stanza.Pipeline("tr", dir=os.path.join(V2, "stanza_model"), package=MODEL, processors="tokenize,mwt,pos,lemma" if MWT else "tokenize,pos,lemma",
                          tokenize_no_ssplit=True, use_gpu=False, verbose=False, download_method=DownloadMethod.REUSE_RESOURCES)
    def f(L):
        return [[(t.start_char, t.end_char, [Soz(w.text, lemma_duzelt(w.lemma or "_", w.upos), w.upos, w.feats or "_") for w in t.words])
                 for s in d.sentences for t in s.tokens] for d in nlp.bulk_process([stanza.Document([], text=x) for x in L])]
    return f


def duzeltilmis(b, kip, C, E):
    """Bozuk metin + klasik rakiplere verilen yazım düzeltici (v2/onarilmis.json) -> [(metin, [(bas, son)])]"""
    d = json.load(open(os.path.join(V2, "onarilmis.json"), encoding="utf-8"))
    O = eski_bozuk(C, E[b], kip)
    if kip == "ascii":
        bas = sum(len(E[x]) for x in ("dev", "test", "dis")[:("dev", "test", "dis").index(b)])
        R = [(t, [(a, z) for a, z, _ in Y]) for t, (_, Y) in zip(d["deasciifier"][bas:bas + len(C)], O)]
        assert all(len(t) == len(u) for (t, _), (u, _) in zip(R, O))
        return R
    R = []
    for c, (t, Y) in zip(C, O):
        P, W, son, n = [], [], 0, 0
        for (a, z, _), x in zip(Y, c.belirtecler):
            w = d["zemberek"].get(kucuk(t[a:z]), t[a:z]) if x.olculur else t[a:z]
            P += [t[son:a], w]
            n += a - son
            W.append((n, n + len(w)))
            n, son = n + len(w), z
        R.append(("".join(P) + t[son:], W))
    return R


if __name__ == "__main__":
    B, E = yukle3(), olcu.bolum()
    isle, SON = udpipe if ARAC == "udpipe" else stanza_kur(), {}
    BOS = (0, [Soz("", "", "", "_")])
    for b in ("test", "dis"):
        C = B[b]
        for kip in os.environ.get("KIP", "temiz ascii hata1 ascii_d hata1_d").split():
            YER = [[(t.bas, t.bas + len(t.metin)) for t in c.belirtecler] for c in C]
            if kip.endswith("_d"):
                M, YER = zip(*duzeltilmis(b, kip[:-2], C, E))
                M = list(M)
            else:
                M = [c.metin for c in C] if kip == "temiz" else [t for t, _ in eski_bozuk(C, E[b], kip)]
            Y = [x for q in range(0, len(M), 300) for x in isle(M[q:q + 300])]
            R = []
            for c, y, W in zip(C, Y, YER):
                yer = {(a, z): S for a, z, S in y}
                R.append([(0, yer[w]) if w in yer else BOS for w in W])
            SON[f"{b}|{kip}"] = [[(k, [tuple(s) for s in S]) for k, S in x] for x in R]
            es = [i for i, c in enumerate(C) if c.derlem == MODEL]
            yaz(f"{ARAC} {MODEL} {b} {kip}", olc3(C, R))
            if es:
                yaz("   kendi derlemi", olc3([C[i] for i in es], [R[i] for i in es]))
    yol = os.path.join(BURASI, f"rakip3_{ARAC}_{MODEL}.pkl")
    if "KIP" in os.environ:                                                     # yalnız bazı kipler: eskisine ekle
        SON = pickle.load(open(yol, "rb")) | SON
    pickle.dump(SON, open(yol, "wb"))
