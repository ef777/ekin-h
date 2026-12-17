"""Bilinen kök listesi ve listeye göre düzeltme.
Modelin yazdığı kök listede yoksa (bilgisyar), modelin harf olasılıklarına göre en yakın bilinen kök aranır.
Liste yalnız eğitim etiketlerinden ve 500 bin sözde etiketli cümleden çıkar; dev/test'ten hiçbir şey girmez."""
import collections
import math
import os
import pickle
import sys
from veri3 import BURASI, yukle3
import model as M

SIL, SON = M.BILINMEYEN, -1e9


def liste_kur(yol="kokler.tsv", en_az=3):
    n = collections.Counter()
    for c in yukle3()["egitim"]:
        for t in c.belirtecler:
            if t.kok:
                n[t.sozler[0].lemma] += 3
    for _, T, _ in pickle.load(open(os.path.join(BURASI, "sozde3.pkl"), "rb")):
        for _, _, k, l, _ in T:
            if l:
                n[l] += 1
    L = [(l, v) for l, v in n.most_common() if v >= en_az and l.isalpha()]
    open(os.path.join(BURASI, yol), "w", encoding="utf-8", newline="\n").writelines(f"{l}\t{v}\n" for l, v in L)
    return len(L)


class Kokler:
    def __init__(s, yol=None, agirlik=.3, esik=-2.5):
        """agirlik: sıklığın payı; esik: harf başına, modelin kendi yazdığından en çok bu kadar kötü aday kabul edilir"""
        s.agirlik, s.esik = agirlik, esik
        s.sik = {}
        for x in open(yol or os.path.join(BURASI, "kokler.tsv"), encoding="utf-8"):
            l, v = x.rstrip("\n").split("\t")
            s.sik[l] = math.log(int(v))
        s.silinmis = collections.defaultdict(list)                        # bir harfi eksik hâlleri -> kökler
        for l in s.sik:
            for d in s._eksilt(l):
                s.silinmis[d].append(l)

    @staticmethod
    def _eksilt(l):
        return {l} | {l[:i] + l[i + 1:] for i in range(len(l))}

    def adaylar(s, l):
        """tek harf eksik/fazla/değişik; uzun köklerde iki hata"""
        A = {a for d in s._eksilt(l) for a in s.silinmis.get(d, ())}
        if len(l) >= 7:
            A |= {a for d in s._eksilt(l) for e in s._eksilt(d) for a in s.silinmis.get(e, ())}
        return A

    @staticmethod
    def puan(lem, ekl, kok):
        """kökün modele göre log olasılığı; lem, ekl: [k][harf] log olasılıklar"""
        H = [M.SOZLUK.get(h, 0) for h in kok]
        en = [0.0] + [SON] * len(H)
        for p, e in zip(lem, ekl):
            y = [SON] * (len(H) + 1)
            for j in range(len(H) + 1):
                o = en[j] + p[SIL] + e[0]
                if j:
                    o = max(o, en[j - 1] + p[H[j - 1]] + e[0])
                if j > 1:
                    o = max(o, en[j - 2] + p[H[j - 2]] + e[H[j - 1]])
                y[j] = o
            en = y
        return en[-1]

    def duzelt(s, l, lem, ekl):
        if l in s.sik or len(l) < 3:
            return l
        kendi = s.puan(lem, ekl, l)
        en, sec = SON, l
        for a in s.adaylar(l):
            if len(a) < 2:
                continue
            p = s.puan(lem, ekl, a)
            if p - kendi > s.esik * max(len(l), 4) ** .5 and p + s.agirlik * s.sik[a] > en:
                en, sec = p + s.agirlik * s.sik[a], a
        return sec


if __name__ == "__main__":
    print(liste_kur(), "kök")
    K = Kokler()
    print(len(K.silinmis), K.adaylar("bilgisyar"), K.adaylar("arkadş"))
