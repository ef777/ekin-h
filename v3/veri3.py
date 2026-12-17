"""EKİN-3 verisi: EKİN-2 ile aynı cümleler ve aynı ayrım; fazladan kökün sözlük hâli, kelime türü ve ek etiketleri.

Her belirteç (token) en çok iki sözcük taşır: evdeydi = ev (NOUN, Case=Loc) + i (AUX, Tense=Past).
Kökün sözlük hâli harf harf öğretilir: kökteki her harf için lemmadaki karşılığı (kitab -> kitap: b->p),
silinecekse SIL, hemen arkasına harf gelecekse o harf (burn -> burun: r'den sonra u).
"""
import collections
import functools
import os
import pickle
import re
import sys
import unicodedata

BURASI = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(BURASI, "..", "ekin2")
sys.path[:0] = [V2, os.path.dirname(BURASI)]
from veri import UD, kok_uzunlugu, kucuk, YALNIZ_HARF          # noqa: E402
import olcu                                                     # noqa: E402

Soz = collections.namedtuple("Soz", "form lemma tur ozellik")
Belirtec = collections.namedtuple("Belirtec", "bas metin kok olculur sozler")
Cumle3 = collections.namedtuple("Cumle3", "metin belirtecler derlem")

ANAHTARLAR = ["Number", "Case", "Person", "Polarity", "VerbForm", "Number[psor]", "Person[psor]", "Tense", "Aspect",
              "Mood", "Evident", "PronType", "Definite", "NumType", "Voice", "Degree", "Reflex", "Polite"]
DOSYALAR = {"dev": ["boun-dev", "kenet-dev", "imst-dev"], "test": ["boun-test", "kenet-test", "imst-test"],
            "dis": ["pud-test", "gb-test"],
            "egitim": [f"{d}-train" for d in ("atis", "boun", "framenet", "imst", "kenet", "penn", "tourism")]}
nfc = functools.partial(unicodedata.normalize, "NFC")


def lemma_duzelt(lemma, tur):
    """Küçük harf; birkaç etikette kalan mastar eki atılır (yapmak -> yap)."""
    l = kucuk(nfc(lemma))
    return l[:-3] if tur in ("VERB", "AUX") and len(l) > 4 and re.search("m[ae]k$", l) else l


@functools.lru_cache(1 << 20)
def hizala(kok, lemma):
    """kok'u lemmaya çeviren en ucuz harf düzeni -> (maliyet, [(yeni harf ya da None = sil, arkasına eklenecek harf ya da '')])
    Bir harfin arkasına en çok bir harf eklenebilir; olmuyorsa (None, None)."""
    n, m, SON = len(kok), len(lemma), 10 ** 6
    en = [[SON] * (m + 1) for _ in range(n + 1)]
    iz = [[None] * (m + 1) for _ in range(n + 1)]
    en[0][0] = 0
    for i in range(n):
        for j in range(m + 1):
            c = en[i][j]
            if c >= SON:
                continue
            secenek = [(c + 1, j, None, "")]                                         # sil
            if j < m:
                d = c + (kok[i] != lemma[j])
                secenek.append((d, j + 1, lemma[j], ""))                             # aynı kalır / değişir
                if j + 1 < m:
                    secenek.append((d + 1, j + 2, lemma[j], lemma[j + 1]))           # + arkasına harf
            for d, k, h, ek in secenek:
                if d < en[i + 1][k]:
                    en[i + 1][k], iz[i + 1][k] = d, (j, h, ek)
    if en[n][m] >= SON:
        return None, None
    yol, j = [], m
    for i in range(n, 0, -1):
        j, h, ek = iz[i][j]
        yol.append((h, ek))
    return en[n][m], tuple(reversed(yol))


def kok_tahmini(kelime, lemma):
    """kok_uzunlugu'nun çözemediği kelimeler (bana/ben, diyor/de, mı/mi): lemmaya en ucuz dönen ön parça, yoksa 0."""
    w, en = kucuk(kelime), (99, 0)
    for k in range(1, len(w) + 1):
        c, _ = hizala(w[:k], lemma)
        if c is not None:
            en = min(en, (c, k))
    return en[1] if en[0] <= max(1, 0.34 * len(lemma)) else 0


def oku3(yol):
    derlem = os.path.basename(yol).split("-")[0]
    for blok in open(yol, encoding="utf-8").read().strip().split("\n\n"):
        m = re.search(r"^# text = (.*)$", blok, re.M)
        if not m:
            continue
        metin, konum, B = m.group(1), 0, []
        R = [s.split("\t") for s in blok.split("\n") if s and s[0] != "#"]
        R = [s for s in R if "." not in s[0]]
        i = 0
        while i < len(R):
            s, form = R[i], R[i][1]
            if "-" in s[0]:
                a, z = map(int, s[0].split("-"))
                P = R[i + 1:i + 2 + z - a]
                i += len(P) + 1
            else:
                P = [s]
                i += 1
            a = metin.find(form, konum)
            if a < 0:
                continue
            konum = a + len(form)
            B.append((a, form, [Soz(p[1], lemma_duzelt(p[2], p[3]), p[3], "|".join(sorted(p[5].split("|")))) for p in P]))
        yield metin, B, derlem


def kur():
    """EKİN-2'nin bolumler.pkl'indeki cümleleri aynı sırayla yeniden okur."""
    eski, yeni = olcu.bolum(), {}
    for b, C in eski.items():
        kaynak = (x for d in DOSYALAR[b] for x in oku3(os.path.join(UD, d + ".conllu")))
        yeni[b] = []
        for c in C:
            for metin, B, derlem in kaynak:
                if metin == c.metin and derlem == c.derlem:
                    break
            else:
                raise SystemExit(f"cümle bulunamadı: {b} {c.metin[:60]}")
            altin, T = {k.bas: k for k in c.kelimeler}, []
            for a, form, P in B:
                k = altin.get(a)
                if k and k.metin == form:
                    kok = k.kok
                elif P[0].tur in ("PUNCT", "NUM", "SYM", "X") or not YALNIZ_HARF.match(form):
                    kok = 0
                else:
                    kok = kok_tahmini(form, P[0].lemma)
                T.append(Belirtec(a, form, kok, bool(k and k.metin == form), P))
            yeni[b].append(Cumle3(metin, T, derlem))
            assert sum(t.olculur for t in T) == len(c.kelimeler), metin
    return yeni


def yukle3():
    ham = pickle.load(open(os.path.join(BURASI, "bolumler3.pkl"), "rb"))
    return {b: [Cumle3(m, [Belirtec(a, f, k, o, [Soz(*s) for s in P]) for a, f, k, o, P in T], d) for m, T, d in C] for b, C in ham.items()}


if __name__ == "__main__":
    B = kur()
    for b, C in B.items():
        T = [t for c in C for t in c.belirtecler]
        n = collections.Counter(len(t.sozler) for t in T)
        kotu = [(t.metin, t.metin[:t.kok], t.sozler[0].lemma) for t in T if t.kok and hizala(kucuk(t.metin)[:t.kok], t.sozler[0].lemma)[0] is None]
        print(b, len(C), "cümle", len(T), "belirteç; sözcük sayısı", dict(n), "| köklü", sum(t.kok > 0 for t in T), "hizalanamayan", len(kotu), kotu[:6])
    pickle.dump({b: [(c.metin, [(t.bas, t.metin, t.kok, t.olculur, [tuple(s) for s in t.sozler]) for t in c.belirtecler], c.derlem) for c in C] for b, C in B.items()},
                open(os.path.join(BURASI, "bolumler3.pkl"), "wb"))
    for k, l in (("kitab", "kitap"), ("burn", "burun"), ("hakk", "hak"), ("gid", "git"), ("ban", "ben"), ("bilgisyar", "bilgisayar"), ("ogretmen", "öğretmen")):
        print(k, l, hizala(k, l))
