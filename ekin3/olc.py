"""Resmî CoNLL 2018 ölçüsüyle puanlama (düz metinden; kelime ve cümle bölme hataları da sayılır).
Altın derlem dosyası ile CoNLL-U çıktısı karşılaştırılır; araçların hepsi aynı düz metni görür."""
import io
import json
import os
import re
import sys
import numpy as np
from .veri import ANA, ASC, BURASI, UD, bloklar, kucuk, lemma_duzelt

sys.path.append(os.path.join(ANA, "ekin2", "stanza_lib"))
OLCULER = ["Tokens", "Sentences", "Words", "UPOS", "UFeats", "Lemmas", "UAS", "LAS"]
DOSYA = {"dev": ["boun-dev", "kenet-dev", "imst-dev"], "test": ["boun-test", "kenet-test", "imst-test"], "dis": ["pud-test", "gb-test"]}
KLAV = "abcçdefgğhıijklmnoöprsştuüvyz"


def altin(dosya, kip="temiz", en_cok=None):
    """-> (düz metin, altın CoNLL-U). Cümleler boşlukla, 20 cümlede bir paragrafla ayrılır. Lemma küçük harfe ve mastarsız hâle getirilir.
    kip: temiz | ascii | hata1 (dört harften uzun her kelimede bir harf değişir)"""
    r, M, Y = np.random.default_rng(0), [], []
    for n, (metin, T) in enumerate(bloklar(os.path.join(UD, dosya + ".conllu"))):
        if en_cok and n >= en_cok:
            break
        yeni, son, S, no = [], 0, [], 1
        for j, (form, bas, P) in enumerate(T):
            w = form.translate(ASC) if kip == "ascii" else form
            if kip == "hata1" and len(form) >= 4 and form.isalpha():
                i = int(r.integers(0, len(w)))
                h = KLAV[int(r.integers(0, len(KLAV)))]
                w = w[:i] + h + w[i + 1:]
            yeni += [metin[son:bas], w]
            son = bas + len(form)
            ek = "_" if metin[son:son + 1] in ("", " ") else "SpaceAfter=No"
            if len(P) > 1:
                S.append(f"{P[0][0]}-{P[-1][0]}\t{w}" + "\t_" * 7 + "\t" + ek)
            kay = 0
            for p in P:
                f = w if len(P) == 1 else w[kay:kay + len(p[1])] if "".join(q[1] for q in P) == form else p[1]
                kay += len(p[1])
                S.append("\t".join([p[0], f, lemma_duzelt(p[2], p[3]), p[3], "_", p[5], p[6], p[7], "_", ek if len(P) == 1 else "_"]))
        yeni.append(metin[son:])
        M.append(re.sub(r"\s+", " ", "".join(yeni)).strip() + ("\n\n" if n % 20 == 19 else " "))
        Y.append("\n".join(S) + "\n\n")
    return "".join(M).strip(), "".join(Y)


def lemma_duz(conllu):
    """Rakip ve model çıktılarında lemmayı aynı biçime getirir (küçük harf, mastarsız)"""
    Y = []
    for s in conllu.split("\n"):
        t = s.split("\t")
        if len(t) == 10 and t[2] != "_" and "-" not in t[0]:
            t[2] = lemma_duzelt(t[2], t[3])
        Y.append("\t".join(t) if len(t) == 10 else s)
    return "\n".join(Y)


def puanla(altin_c, cikti_c):
    from udtools import udeval
    oku = lambda c: udeval.load_conllu(io.StringIO(c), "", {})
    e = udeval.evaluate(oku(altin_c), oku(lemma_duz(cikti_c)))
    return {k: 100 * e[k].f1 for k in OLCULER}


def yaz(ad, o):
    print(f"{ad:34s}" + " ".join(f"{k} {o[k]:5.2f}" for k in OLCULER), flush=True)


_DEV = {}


def dev_ozet(e, ad, en_cok=500):
    """dev: her derlemin ilk 500 cümlesi, kendi üslubuyla; + harf hatalı hâli"""
    T = []
    for kip in ("temiz", "hata1"):
        O = []
        for d in DOSYA["dev"]:
            if (d, kip) not in _DEV:
                _DEV[d, kip] = altin(d, kip, en_cok)
            metin, g = _DEV[d, kip]
            O.append(puanla(g, e.conllu(metin, uslup=d.split("-")[0])))
            e.uslup = "boun"
        o = {k: float(np.mean([x[k] for x in O])) for k in OLCULER}
        yaz(f"{ad} dev {kip}", o)
        T.append(o)
    return float(np.mean([T[0][k] for k in ("UPOS", "UFeats", "Lemmas", "LAS")]) + .25 * T[1]["Lemmas"])
