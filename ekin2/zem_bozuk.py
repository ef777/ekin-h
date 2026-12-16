"""Düzeltici -> Zemberek cümle çözümleyicisi. yaz (.venv) | coz (.venv_norm) | olc (.venv)"""
import sys, json, pickle, os
def yol(i): return f"zem_bozuk_{i}.pkl"
if __name__ == "__main__":
    if sys.argv[1] == "yaz":
        from rakip_bozuk import bozuklar; from olcu import bolum; from veri import kucuk
        B = bolum(); d = json.load(open("onarilmis.json", encoding="utf-8")); das = iter(d["deasciifier"]); O = {}
        for b, kip, X in bozuklar(B):
            L = []
            for t, W in X:
                if kip == "ascii": L.append((next(das), [(a, z) for a, z, _ in W])); continue
                p, son, K, n = [], 0, [], 0
                for a, z, _ in W:
                    w = t[a:z]; y = d["zemberek"].get(kucuk(w), w)
                    if w[0].isupper(): y = (y[0].replace("i", "İ").upper() if y else y) + y[1:]
                    p += [t[son:a], y]; n += a - son; K.append((n, n + len(y))); n += len(y); son = z
                L.append(("".join(p) + t[son:], K))
            O[f"{b}|{kip}"] = L
        pickle.dump(O, open(yol(1), "wb"))
    elif sys.argv[1] == "coz":
        from multiprocessing import Pool; import zemberek_olc as Z
        O = pickle.load(open(yol(1), "rb"))
        with Pool(8, Z.kur) as p: R = {k: p.map(Z.f, [(m, [(a, m[a:z]) for a, z in K]) for m, K in L], chunksize=20) for k, L in O.items()}
        pickle.dump(R, open(yol(2), "wb"))
    else:
        from rakip_bozuk import bozuklar; from olcu import *; from veri import kucuk; from zemberek_puan_f import ilk; from collections import namedtuple
        B = bolum(); O, R = (pickle.load(open(yol(i), "rb")) for i in (1, 2)); Q = namedtuple("Q", "metin"); S = {}
        for b, kip, X in bozuklar(B):
            T = []
            for (t, W), (m, K), x in zip(X, O[f"{b}|{kip}"], R[f"{b}|{kip}"]):
                q = []
                for j, ((a, z, _), (a2, z2)) in enumerate(zip(W, K)):
                    w, y = kucuk(t[a:z]), kucuk(m[a2:z2]); u = ilk(x[j] if isinstance(x, list) else None, Q(m[a2:z2])); o = 0
                    while o < min(len(w), len(y)) and w[o] == y[o]: o += 1
                    q.append(len(w) if u == len(y) else u if u <= o else u + len(w) - len(y))
                T.append(q)
            r = olc(B[b], T); S[f"{b}|{kip}"] = r; satir(f"{b} {kip} düzeltici + Zemberek cümle", r)
        pickle.dump(S, open(yol(3), "wb"))
