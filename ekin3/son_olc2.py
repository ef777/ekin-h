"""EKİN-3 son sınav: ayarlar dev'de sabitlendikten sonra bir kez.   python -m ekin3.son_olc2 ekin3.pt ekin3a.pt EKİN-3a
1) Düz metinden, resmî CoNLL ölçüsü: Stanza ve UDPipe 2 ile (aynı metin, rakip de kendi derleminin modeliyle)
2) Belirteçler verilmiş hâlde kök, sözlük hâli, etiket; bozuk yazımda rakiplere yazım düzeltici verilir; cümle bazında yeniden örnekleme"""
import json
import os
import pickle
import sys
import numpy as np
import torch
from .coz import Ekin3
from .kokler import Kokler
from .olc import DOSYA, OLCULER, altin, puanla, yaz
from .veri import ANA, BURASI, lemma_duzelt as lemma_ol

sys.path[:0] = [os.path.join(ANA, "v3"), os.path.join(ANA, "ekin2")]
torch.xpu.set_per_process_memory_fraction(.6)
if not os.path.exists(sys.argv[2]): sys.exit("model yok")
AD = sys.argv[3] if len(sys.argv) > 3 else "EKİN-3a"                    # ikinci modelin adı
BOY = {"EKİN-3": Ekin3.yukle(sys.argv[1], "xpu", Kokler(BURASI)), AD: Ekin3.yukle(sys.argv[2], "xpu", Kokler(BURASI))}
SON, RK = {"duz": {}, "kelime": {}, "fark": {}, "duz_fark": {}}, os.path.join(BURASI, "rakip")


def dogrular(c, g):
    """Altın cümle başına doğru sözcük sayıları (tür, sözlük hâli, öge) ve sözcük sayısı; hizalama boşluksuz harf konumuyla"""
    def oku(c):
        R, C, p = {}, [], 0
        for b in c.strip().split("\n\n"):
            no, kalan, I = {"0": 0}, 0, []
            for q in b.split("\n"):
                if not q or q[0] == "#":
                    continue
                q = q.split("\t")
                if "-" in q[0]:
                    a, z = map(int, q[0].split("-"))
                    kalan, k, n = z - a + 1, 0, len(q[1].replace(" ", ""))
                    yer = p
                    p += n
                elif "." not in q[0]:
                    if kalan:
                        y = (yer, n, k, q[1].lower())
                        k, kalan = k + 1, kalan - 1
                    else:
                        y = (p, len(q[1].replace(" ", "")), 0, "")
                        p += y[1]
                    no[q[0]] = y
                    I.append((y, q))
            for y, q in I:
                R[y] = (q[3], lemma_ol(q[2], q[3]), no.get(q[6]), q[7].split(":")[0])
            C.append([y for y, _ in I])
        return R, C
    (G, C), (P, _) = oku(g), oku(c)
    Y = np.zeros((len(C), 4))
    for i, I in enumerate(C):
        for y in I:
            a, b = G[y], P.get(y)
            Y[i] += [b is not None and a[0] == b[0], b is not None and a[1] == b[1], b is not None and a[2:] == b[2:], 1]
    return Y


def duz_fark(A, B, ad):
    q = np.random.default_rng(0)
    A, B = np.concatenate(A), np.concatenate(B)
    I = q.integers(0, len(A), (2000, len(A)))
    SON["duz_fark"][ad] = y = {}
    for j, isim in enumerate(("tür", "sözlük hâli", "cümle ögesi")):
        f, n = A[:, j] - B[:, j], A[:, 3]
        o = 100 * f[I].sum(1) / n[I].sum(1)
        y[isim] = [round(float(v), 2) for v in (100 * f.sum() / n.sum(), *np.percentile(o, [2.5, 97.5]))]
    print(f"   fark {ad:44s}", " | ".join(f"{k} {v[0]:+.2f} [{v[1]:+.2f} {v[2]:+.2f}]" for k, v in y.items()), flush=True)


# ------------------------------------------------------------------ 1) düz metin
for kip in ("temiz", "ascii", "hata1"):
    for grup in ("test", "dis"):
        T, DG = {}, {}
        for d in DOSYA[grup]:
            metin, g = altin(d, kip)
            n = sum(x.split("\t")[0].isdigit() for x in g.split("\n"))
            kendi = [d.split("-")[0]] if grup == "test" else ["boun", "kenet", "imst"]
            for u in kendi:
                ad = "eş" if grup == "test" else u
                for a, e in BOY.items():
                    c = e.conllu(metin, uslup=u)
                    open(os.path.join(RK, f"{'ekin3' if a == 'EKİN-3' else 'ekin3-buyuk'}_{u}_{d}_{kip}.conllu"), "w", encoding="utf-8", newline="\n").write(c)
                    T.setdefault((a, ad), []).append((n, puanla(g, c)))
                    DG.setdefault((a, ad), []).append(dogrular(c, g))
                for a in ("stanza", "udpipe", "stanza-bert"):
                    y = os.path.join(RK, f"{a}_{u}_{d}_{kip}.conllu")
                    if os.path.exists(y):
                        c = open(y, encoding="utf-8").read()
                        T.setdefault((a, ad), []).append((n, puanla(g, c)))
                        DG.setdefault((a, ad), []).append(dogrular(c, g))
                        SON.setdefault("dosya", {})[f"{d}|{kip}|{u}|{a}"] = T[a, ad][-1][1]
                for a in BOY:
                    SON.setdefault("dosya", {})[f"{d}|{kip}|{u}|{a}"] = T[a, ad][-1][1]
                    yaz(f"  {d} {kip} {u} {a}", T[a, ad][-1][1])
        for (a, u), L in sorted(T.items(), key=lambda t: t[0][1]):
            if len(L) < len(DOSYA[grup]):                            # eksik dosyayla ortalama alınmaz
                print(f"{grup} {kip} {u} {a}: eksik dosya, atlandı", flush=True)
                continue
            o = {k: sum(n * x[k] for n, x in L) / sum(n for n, _ in L) for k in OLCULER}
            SON["duz"][f"{grup}|{kip}|{u}|{a}"] = o
            yaz(f"{grup} {kip} {u:5s} {a}", o)
        for (a, u), L in DG.items():
            if a not in BOY and len(L) == len(DOSYA[grup]):
                for b in BOY:
                    duz_fark(DG[b, u], L, f"{grup} {kip} {u} {b} - {a}")

# ------------------------------------------------------------------ 2) belirteçler verilmiş
import olcu  # noqa: E402
from ortak3 import cekirdek, eski_bozuk, olc3, suz, yaz as yaz3  # noqa: E402
from veri3 import Soz, kucuk, yukle3 as veri_yukle  # noqa: E402
B, E, r = veri_yukle(), olcu.bolum(), np.random.default_rng(0)
RAKIP = {(a, d): pickle.load(open(os.path.join(ANA, "v3", f"rakip3_{a}_{d}.pkl"), "rb")) for a in ("stanza", "udpipe") for d in ("boun", "imst", "kenet")}


def ekin(e, O, D):
    """O: [(metin, [(bas, son, _)])], D: her cümlenin üslubu -> rakip3 biçimi"""
    R = [None] * len(O)
    for u in sorted(set(D)):
        I = [i for i in range(len(O)) if D[i] == u]
        ham, C, kay = [], [], 0
        for i in I:
            C.append([(a + kay, z + kay) for a, z, _ in O[i][1]])
            ham.append(O[i][0])
            kay += len(O[i][0]) + 1
        for i, y in zip(I, e.coz("\n".join(ham), C, uslup=u)):
            R[i] = [(len(k.parcalar[0]), [Soz(k.form, k.lemma, k.tur, k.etiket)] + ([Soz(k.ikinci.form, k.ikinci.lemma, k.ikinci.tur, k.ikinci.etiket)] if k.ikinci else [])) for k in y]
    return R


def rakip(a, d, k, C):
    ac = lambda v: [[(u, [Soz(*s) for s in S]) for u, S in x] for x in v]
    return ac(RAKIP[a, d][k]) if d != "eş" else ac([RAKIP[a, c.derlem][k][i] for i, c in enumerate(C)])


def satirlar(C, R):
    S = []
    for i, (c, y) in enumerate(zip(C, R)):
        for t, (k, s) in zip(c.belirtecler, y):
            g, s = t.sozler[0], s[0]
            S.append((i, t.olculur and len(t.metin) >= 4 and t.kok < len(t.metin), kucuk(s.lemma) == g.lemma, s.tur == g.tur,
                      suz(s.ozellik) == suz(g.ozellik), cekirdek(s.ozellik) == cekirdek(g.ozellik), k == t.kok))
    return np.array(S, dtype=int)


def fark(a, b, ad):
    n, y = a[:, 0].max() + 1, {}
    for isim, s, sec in (("ekli kök", 6, a[:, 1] == 1), ("ekli lemma", 2, a[:, 1] == 1), ("lemma", 2, a[:, 1] >= 0), ("tür", 3, a[:, 1] >= 0), ("etiket", 4, a[:, 1] >= 0), ("ekli çekirdek", 5, a[:, 1] == 1)):
        t, d = np.bincount(a[sec, 0], minlength=n), np.bincount(a[sec, 0], (a[sec, s] - b[sec, s]).astype(float), n)
        o = [(lambda q: 100 * d[q].sum() / t[q].sum())(r.integers(0, n, n)) for _ in range(1000)]
        y[isim] = [round(float(x), 2) for x in (100 * a[sec, s].mean(), 100 * b[sec, s].mean(), 100 * d.sum() / t.sum(), *np.percentile(o, [2.5, 97.5]))]
    SON["fark"][ad] = y
    print(f"   {ad:34s}", " | ".join(f"{k} {v[0]:.1f}-{v[1]:.1f} = {v[2]:+.2f} [{v[3]:+.2f} {v[4]:+.2f}]" for k, v in y.items()), flush=True)


for b in ("test", "dis"):
    C = B[b]
    for kip in ("temiz", "ascii", "hata1"):
        O = [(c.metin, [(t.bas, t.bas + len(t.metin), t.kok) for t in c.belirtecler]) for c in C] if kip == "temiz" else eski_bozuk(C, E[b], kip)
        for d in (["eş"] if b == "test" else ["boun", "imst", "kenet"]):
            for boy, e in BOY.items():
                y = ekin(e, O, [c.derlem for c in C] if d == "eş" else [d] * len(C))
                SON["kelime"][f"{boy}|{d}|{b}|{kip}"] = o = olc3(C, y)
                yaz3(f"{boy} [{d}] {b} {kip}", o)
                S = satirlar(C, y)
                for a in ("stanza", "udpipe"):
                    for k in (kip, kip + "_d") if kip != "temiz" else (kip,):
                        if f"{b}|{k}" in RAKIP[a, "boun"]:
                            fark(S, satirlar(C, rakip(a, d, f"{b}|{k}", C)), f"{boy} - {a} {d} {b} {k}")
json.dump(SON, open(os.path.join(BURASI, "son_" + AD[-1] + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
