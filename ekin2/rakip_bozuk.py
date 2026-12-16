"""Bozuk yazımda rakip: düzeltici (deasciifier / Zemberek yazım denetimi) -> güçlendirilmiş zeyrek. hazirla | olc"""
import os, sys, json, pickle, numpy as np
import ince as I; from veri import *; from olcu import *
def bozuklar(B):
    for b in ("dev", "test", "dis"):
        for kip in ("ascii", "hata1"):
            r = np.random.default_rng(0); yield b, kip, [I.boz(c, r, kip) for c in B[b]]
def ana():
    B = bolum()
    if sys.argv[1] == "hazirla":
        o = {"aksansiz": [], "hatali_kelimeler": set(), "siklik_dosyasi": os.path.abspath("../veri/kelime_say.tsv")}
        for b, kip, O in bozuklar(B):
            if kip == "ascii": o["aksansiz"] += [t for t, _ in O]
            else: o["hatali_kelimeler"] |= {kucuk(t[a:z]) for t, W in O for a, z, _ in W}
        o["hatali_kelimeler"] = sorted(o["hatali_kelimeler"]); json.dump(o, open("bozuk.json", "w", encoding="utf-8"), ensure_ascii=False); print(len(o["aksansiz"]), len(o["hatali_kelimeler"]))
    else:
        import rakip as R
        W = pickle.load(open("rakip.pkl", "rb"))[1]; d = json.load(open("onarilmis.json", encoding="utf-8")); das = iter(d["deasciifier"]); S = {}; D = []
        for b, kip, O in bozuklar(B):
            C = []
            for c, (t, Y) in zip(B[b], O):
                if kip == "ascii": t2 = next(das); K = [k._replace(metin=t2[a:z]) for k, (a, z, _) in zip(c.kelimeler, Y)]
                else: K = [k._replace(metin=d["zemberek"].get(kucuk(t[a:z]), t[a:z])) for k, (a, z, _) in zip(c.kelimeler, Y)]
                C.append(c._replace(kelimeler=K))
            D.append((b, kip, O, C))
        yeni = zeyrek_coz([k.metin for *_, C in D for c in C for k in c.kelimeler]); R.Z.update(yeni)
        for b, kip, O, C in D:
            T = R.tahmin(W, C); n = ok = 0; Q = []
            for c, (t, Y), c2, p in zip(B[b], O, C, T):
                q = []
                for k, (a, z, _), k2, u in zip(c.kelimeler, Y, c2.kelimeler, p):
                    w, y = kucuk(t[a:z]), kucuk(k2.metin); o = 0
                    while o < min(len(w), len(y)) and w[o] == y[o]: o += 1
                    v = len(w) if u == len(y) else u if u <= o else u + len(w) - len(y); q.append(v); n += 1; ok += y == kucuk(k.metin)
                Q.append(q)
            r = olc(B[b], Q); r["duzeltme"] = 100 * ok / n; S[f"{b}|{kip}"] = r; satir(f"{b} {kip} düzeltici + güçlü zeyrek (düzeltme %{100*ok/n:.1f})", r)
        pickle.dump(S, open("rakip_bozuk.pkl", "wb"))
if __name__ == "__main__": ana()
