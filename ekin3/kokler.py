"""Bilinen kök ve kelime listesi: model listede olmayan bir şey yazdıysa (bilgisyar), harf olasılıklarına göre en yakın bilinen biçim aranır.
Listeler yalnız eğitim metninden çıkar.   python -m ekin3.kokler  -> kokler.tsv, kelimeler.tsv"""
import math
import os
from .ag import SIL, SOZLUK, TERS


def _oku(yol, en_az):
    R = {}
    for x in open(yol, encoding="utf-8"):
        l, v = x.rstrip("\n").split("\t")
        if int(v) >= en_az:
            R[l] = math.log(int(v))
    return R


class Kokler:
    def __init__(s, klasor, demet=40, harf=5, agirlik=.5, kayip=6.0):
        """demet: arama genişliği; agirlik: sıklığın payı; kayip: modelin kendi yazdığından log olarak en çok bu kadar kötü aday alınır"""
        s.kok = _oku(os.path.join(klasor, "kokler.tsv"), 3)
        s.kelime = _oku(os.path.join(klasor, "kelimeler.tsv"), 1)
        s.demet, s.harf, s.agirlik, s.kayip = demet, harf, agirlik, kayip

    def _ara(s, H1, H2, liste):
        """H1, H2: [harf sayısı, V] log olasılıklar -> listede bulunan en olası biçim"""
        D = [(0.0, "")]
        for h1, h2 in zip(H1, H2):
            e1 = [int(i) for i in (-h1).argpartition(s.harf + 1)[:s.harf + 1] if i]
            e2 = [int(i) for i in (-h2).argpartition(3)[:3]]
            S = [("" if a == SIL else TERS.get(a, "?")) + (TERS.get(b, "?") if b else "") for a in e1 for b in e2]
            P = [float(h1[a] + h2[b]) for a in e1 for b in e2]
            Y = {}
            for p, y in D:
                for q, z in zip(P, S):
                    if p + q > Y.get(y + z, -1e9):
                        Y[y + z] = p + q
            D = sorted(((p, y) for y, p in Y.items()), reverse=True)[:s.demet]
        en = D[0][0]
        A = [(p + s.agirlik * liste[y], y) for p, y in D if y in liste and p > en - s.kayip]
        return max(A)[1] if A else None

    def duzelt(s, l, H1, H2):
        return l if l in s.kok or len(l) < 3 or not l.isalpha() else s._ara(H1, H2, s.kok) or l

    def yazim(s, w, H1, H2, ham):
        """w: modelin önerdiği yazılış, ham: metindeki hâli. Bilinen kelimeye dokunulmaz."""
        if ham in s.kelime and w != ham and s.kelime[ham] > 6 and w not in s.kelime:
            return ham
        return w if w in s.kelime or len(w) < 4 or not w.isalpha() else s._ara(H1, H2, s.kelime) or w


if __name__ == "__main__":
    import collections
    import pickle
    from .veri import ANA, BURASI, egitim_bloklari, lemma_duzelt
    n, w = collections.Counter(), collections.Counter()
    for _, _, T in egitim_bloklari():
        for f, _, P in T:
            if f.isalpha():
                n[lemma_duzelt(P[0][2], P[0][3])] += 3
    for _, T, _ in pickle.load(open(os.path.join(ANA, "v3", "sozde3.pkl"), "rb")):
        for _, _, k, l, _ in T:
            if l:
                n[l] += 1
    for x in open(os.path.join(ANA, "ekin2", "lm", "kelime.tsv"), encoding="utf-8"):        # 420 MB eğitim metninin kelime sayımı
        l, v = x.rstrip("\n").split("\t")
        if int(v) >= 8:
            w[l] = int(v)
    for ad, c in (("kokler.tsv", n), ("kelimeler.tsv", w)):
        L = [(l, v) for l, v in c.most_common() if v >= 3 and l.isalpha() and all(h in SOZLUK for h in l)]
        open(os.path.join(BURASI, ad), "w", encoding="utf-8", newline="\n").writelines(f"{l}\t{v}\n" for l, v in L)
        print(ad, len(L))
