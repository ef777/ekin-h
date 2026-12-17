"""UD derlemlerini okur, eğitim hedeflerine çevirir, yazımı bozar.

Bir örnek: Ornek(metin, derlem, cumleler, belirtecler); cumleler = her cümlenin belirteç sayısı (art arda dizilmiş cümleler olabilir).
Bir belirteç (Bel): bas, metin, kok (kökün harf sayısı, 0 = bilinmiyor), lemma, sinif [2][K], bas_no (0 = cümle kökü, i+1 = i. belirteç, -100 = yok), bag.
"""
import collections
import functools
import glob
import os
import pickle
import re
import unicodedata
import numpy as np
from .ag import BILINMEYEN, DERLEM, ONEK, SIL, SOZLUK, kodla

BURASI = os.path.dirname(os.path.abspath(__file__))
ANA = os.path.dirname(BURASI)
UD = os.path.join(ANA, "veri", "ud", "egitim")
TR = str.maketrans({"İ": "i", "I": "ı"})
ASC = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU")
YUMUSAMA = {("k", "ğ"), ("k", "g"), ("p", "b"), ("ç", "c"), ("t", "d")}
UNLU = set("aeıioöuüâîû")
ANAHTARLAR = ["Number", "Case", "Person", "Polarity", "VerbForm", "Number[psor]", "Person[psor]", "Tense", "Aspect",
              "Mood", "Evident", "PronType", "Definite", "NumType", "Voice", "Degree", "Reflex", "Polite"]
Ornek = collections.namedtuple("Ornek", "metin derlem cumleler belirtecler")
Bel = collections.namedtuple("Bel", "bas metin kok lemma sinif bas_no bag")


def kucuk(s):
    return s.translate(TR).lower()


def buyut(s):
    return s.replace("i", "İ").replace("ı", "I").upper()


def lemma_duzelt(lemma, tur):
    l = kucuk(unicodedata.normalize("NFC", lemma))
    return l[:-3] if tur in ("VERB", "AUX") and len(l) > 4 and re.search("m[ae]k$", l) else l


# ------------------------------------------------------------------ kök ve lemma hizalama
def kok_uzunlugu(kelime, lemma):
    """Kökün kelimede kaç harf sürdüğü: yumuşama (kulağ|ı), ünlü düşmesi (burn|u), ikizleşme (hakk|ı) doğru sayılır; uymuyorsa 0."""
    s, l, o = kucuk(kelime), lemma, 0
    while o < min(len(s), len(l)) and s[o] == l[o]:
        o += 1
    if o == len(l):
        return o + 1 if o + 1 < len(s) and s[o] == l[-1] and l[-1] in "ksfrbzvp" and s[o + 1] in UNLU else o
    if o == len(l) - 1 and o < len(s) and (l[o], s[o]) in YUMUSAMA:
        return o + 1
    if o == len(l) - 2 and o < len(s) and l[o] in UNLU and (s[o] == l[o + 1] or (l[o + 1], s[o]) in YUMUSAMA):
        return o + 1
    return o if o >= max(2, len(l) - 2) else 0


@functools.lru_cache(1 << 20)
def hizala(a, b):
    """a'yı b'ye çeviren en ucuz harf düzeni -> (maliyet, [(yeni harf | None = sil, arkasına eklenecek harf | '')]); olmuyorsa (None, None).
    Bir harfin arkasına en çok bir harf girer."""
    n, m, SON = len(a), len(b), 10 ** 6
    en, iz = [[SON] * (m + 1) for _ in range(n + 1)], [[None] * (m + 1) for _ in range(n + 1)]
    en[0][0] = 0
    for i in range(n):
        for j in range(m + 1):
            c = en[i][j]
            if c >= SON:
                continue
            S = [(c + 1, j, None, "")]
            if j < m:
                d = c + (a[i] != b[j])
                S.append((d, j + 1, b[j], ""))
                if j + 1 < m:
                    S.append((d + 1, j + 2, b[j], b[j + 1]))
            for d, k, h, ek in S:
                if d < en[i + 1][k]:
                    en[i + 1][k], iz[i + 1][k] = d, (j, h, ek)
    if en[n][m] >= SON:
        return None, None
    yol, j = [], m
    for i in range(n, 0, -1):
        j, h, ek = iz[i][j]
        yol.append((h, ek))
    return en[n][m], tuple(reversed(yol))


def kok_bul(kelime, lemma, tur):
    if tur in ("PUNCT", "NUM", "SYM", "X") or not any(h.isalpha() for h in kelime) or not lemma or lemma == "_":
        return 0
    k = kok_uzunlugu(kelime, lemma)
    if k:
        return k
    w, en = kucuk(kelime), (99, 0)                                   # bana/ben, diyor/de, mı/mi
    for k in range(1, len(w) + 1):
        c, _ = hizala(w[:k], lemma)
        if c is not None:
            en = min(en, (c, k))
    return en[1] if en[0] <= max(1, .34 * len(lemma)) else 0


# ------------------------------------------------------------------ UD okuma
def bloklar(yol):
    """-> (metin, [(form, bas, [sözcük satırı, ...])]) ; satır = CoNLL-U sütunları"""
    for blok in open(yol, encoding="utf-8").read().strip().split("\n\n"):
        m = re.search(r"^# text = (.*)$", blok, re.M)
        if not m:
            continue
        metin, konum, T, i = m.group(1), 0, [], 0
        R = [s.split("\t") for s in blok.split("\n") if s and s[0] != "#"]
        R = [s for s in R if "." not in s[0]]
        while i < len(R):
            s = R[i]
            if "-" in s[0]:
                a, z = map(int, s[0].split("-"))
                P = R[i + 1:i + 2 + z - a]
                i += len(P) + 1
            else:
                P = [s]
                i += 1
            a = metin.find(s[1], konum)
            if a < 0:
                T = None
                break
            konum = a + len(s[1])
            T.append((s[1], a, P))
        if T:
            yield metin, T


def ayir(o):
    return dict(x.split("=", 1) for x in o.split("|") if "=" in x)


def egitim_bloklari():
    """EKİN-2'nin eğitim cümleleri: dev/test/dış testte metni geçen cümleler ve tekrarlar dışarıda."""
    duz = lambda m: re.sub(r"\W+", "", kucuk(m))
    oku = lambda p: [(os.path.basename(y).split("-")[0], *x) for y in sorted(glob.glob(os.path.join(UD, p))) for x in bloklar(y)]
    yasak = {duz(m) for p in ("boun-dev*", "kenet-dev*", "imst-dev*", "boun-test*", "kenet-test*", "imst-test*", "pud-test*", "gb-test*") for _, m, _ in oku(p)}
    gor, R = set(), []
    for d, m, T in oku("*-train.conllu"):
        k = (duz(m), d)
        if k[0] not in yasak and k not in gor:
            gor.add(k)
            R.append((d, m, T))
    return R


def siniflari_kur(R, en_az=5):
    S, G = {k: collections.Counter() for k in ["tur"] + ANAHTARLAR + ["ikinci"]}, collections.Counter()
    for _, _, T in R:
        for _, _, P in T:
            for i, p in enumerate(P[:2]):
                S["tur"][p[3]] += 1
                G[p[7]] += 1
                for k, v in ayir(p[5]).items():
                    if k in S:
                        S[k][v] += 1
                if i:
                    S["ikinci"][f"{len(p[1])} {lemma_duzelt(p[2], p[3])} {p[7]}"] += 1
    return {k: ["_"] + [v for v, n in x.most_common() if n >= en_az] for k, x in S.items()}, [g for g, n in G.most_common() if n >= en_az]


def ornek_yap(d, metin, T, no, bno):
    """UD cümlesi -> Ornek"""
    yer = {int(p[0]): i for i, (_, _, P) in enumerate(T) for p in P}   # sözcük no -> belirteç no
    B = []
    for i, (form, bas, P) in enumerate(T):
        p, SN = P[0], np.full((2, len(no)), -100, np.int16)
        for j, q in enumerate(P[:2]):
            o = ayir(q[5])
            SN[j, 0] = no["tur"].get(q[3], -100)
            for a, k in enumerate(ANAHTARLAR):
                SN[j, 1 + a] = no[k].get(o.get(k, "_"), -100)
        SN[0, -1] = no["ikinci"].get(f"{len(P[1][1])} {lemma_duzelt(P[1][2], P[1][3])} {P[1][7]}", -100) if len(P) > 1 else 0
        dis = next((q for q in P if int(q[6]) == 0 or yer.get(int(q[6])) != i), p)     # belirtecin dışarı bağlanan sözcüğü
        h = int(dis[6])
        lemma = lemma_duzelt(p[2], p[3])
        B.append(Bel(bas, form, kok_bul(form, lemma, p[3]), lemma, SN, 0 if h == 0 else yer[h] + 1 if h in yer else -100, bno.get(dis[7], -100)))
    return Ornek(metin, d, (len(B),), B)


# ------------------------------------------------------------------ yazım bozma (yalnız eğitim)
ALFABE = "abcçdefgğhıijklmnoöprsştuüvyz"
KLAVYE = ["qwertyuıopğü", "asdfghjklşi", "zxcvbnmöç"]
KOMSU = {h: [s[j] for j in (i - 1, i + 1) if 0 <= j < len(s)] + [x[i] for x in KLAVYE if x is not s and i < len(x)]
         for s in KLAVYE for i, h in enumerate(s)}


def harf_hatasi(w, k, r):
    """Kelimede tek hata; k = kök sonu, birlikte kayar"""
    w, i = list(w), int(r.integers(0, len(w)))
    t = r.choice(["rastgele", "komsu", "sil", "ekle", "takas", "uzat", "unlu"], p=[.3, .2, .14, .1, .1, .08, .08])
    if t == "rastgele":
        w[i] = ALFABE[int(r.integers(0, len(ALFABE)))]
    elif t == "komsu":
        a = KOMSU.get(w[i], ALFABE)
        w[i] = a[int(r.integers(0, len(a)))]
    elif t == "ekle":
        w.insert(i, ALFABE[int(r.integers(0, len(ALFABE)))])
        k += i < k
    elif t == "takas" and i + 1 < len(w):
        w[i], w[i + 1] = w[i + 1], w[i]
    elif t == "uzat":                                                # çoook
        n = int(r.integers(1, 4))
        w[i:i] = [w[i]] * n
        k += n * (i < k)
    elif len(w) > 4 and (t == "sil" or t == "unlu" and w[i] in UNLU):
        del w[i]
        k -= i < k
    return "".join(w), max(1, min(k, len(w)))


def boz(c, r, kip):
    """-> (metin, [(bas, son, kök sonu | 0)])"""
    T = [(t.bas, t.bas + len(t.metin), t.kok) for t in c.belirtecler]
    cevir = {"ascii": lambda s: s.translate(ASC), "buyuk": buyut, "kucuk": kucuk}.get(kip)
    if kip == "temiz" or cevir:
        m = cevir(c.metin) if cevir else c.metin
        return (m, T) if len(m) == len(c.metin) else (c.metin, T)
    m = c.metin.translate(ASC) if r.random() < .25 else c.metin
    m = kucuk(m) if r.random() < .4 else m
    m = m if len(m) == len(c.metin) else c.metin
    oran, P, Y, son, uz = (1.0 if kip == "hata1" else .4), [], [], 0, 0
    for a, z, k in T:
        ara, w = m[son:a], m[a:z]
        if len(w) >= 4 and w.isalpha() and r.random() < oran:
            w, k2 = harf_hatasi(w, k, r)
            k = k2 if k else 0
        P += [ara, w]
        uz += len(ara)
        Y.append((uz, uz + len(w), k))
        uz += len(w)
        son = z
    P.append(m[son:])
    return "".join(P), Y


# ------------------------------------------------------------------ tensörler
def harf_hedefi(H, E, i, bas, kaynak, hedef, sinir):
    mal, yol = hizala(kaynak, hedef)
    if mal is None or mal > sinir:
        return
    for u, (h, ek) in enumerate(yol):
        H[i, bas + u] = SIL if h is None else SOZLUK.get(h, -100)
        E[i, bas + u] = SOZLUK.get(ek, -100) if ek else 0


def girdi(M, derlemler):
    """metinler -> X, D"""
    L = (max(map(len, M)) + ONEK + 1 + 15) // 16 * 16
    X = np.zeros((len(M), L), np.int64)
    for i, m in enumerate(M):
        X[i, 0], X[i, 1] = BILINMEYEN, SOZLUK[" "]
        X[i, ONEK:ONEK + len(m)] = kodla(m)
        X[i, ONEK + len(m)] = SOZLUK["\n"]
    return X, np.array(derlemler)


def maskeler(YER, CUM, L, kat=8):
    """YER: [[(bas, son, ...)]], CUM: [[cümle boyları]] -> K [B, W, L], AY [B, W, W]"""
    B, W = len(YER), (max(1, max(map(len, YER))) + kat - 1) // kat * kat
    K, AY = np.zeros((B, W, L), np.float32), np.zeros((B, W, W), np.float32)
    for i, (Y, C) in enumerate(zip(YER, CUM)):
        for j, y in enumerate(Y):
            K[i, j, ONEK + y[0]:ONEK + y[1]] = 1
        a = 0
        for n in C:
            AY[i, a:a + n, a:a + n] = 1
            a += n
        AY[i, range(W), range(W)] = 1
    return K, AY


def hedefler(C, O, derlemler):
    """C: Ornek listesi, O: boz() çıktıları -> eğitim yığını (numpy)"""
    X, D = girdi([m for m, _ in O], derlemler)
    K, AY = maskeler([Y for _, Y in O], [c.cumleler for c in C], X.shape[1])
    B, W, L = K.shape
    tam = lambda: np.full((B, L), -100, np.int64)
    p = {"X": X, "D": D, "K": K, "AY": AY, "KOK": np.zeros((B, L), np.float32), "KV": np.zeros((B, W), np.float32),
         "BOL": np.full((B, L, 2), -1.0, np.float32), "LEM": tam(), "EKLE": tam(), "YAZ": tam(), "YAZE": tam(),
         "SIN": np.full((B, W, 2, C[0].belirtecler[0].sinif.shape[1]), -100, np.int64),
         "BAS": np.full((B, W), -100, np.int64), "BAG": np.full((B, W), -100, np.int64), "BASM": np.zeros((B, W, W + 1), np.float32)}
    for i, (c, (metin, Y)) in enumerate(zip(C, O)):
        p["BOL"][i, ONEK:ONEK + len(metin)] = 0
        son = set(np.cumsum(c.cumleler) - 1)
        for j, (t, (a, z, k)) in enumerate(zip(c.belirtecler, Y)):
            o = ONEK + a
            p["BOL"][i, o, 0] = 1
            if j in son:
                p["BOL"][i, ONEK + z - 1, 1] = 1
            p["SIN"][i, j], p["BAG"][i, j] = t.sinif, t.bag
            if t.bas_no >= 0:
                p["BAS"][i, j], p["BASM"][i, j, t.bas_no] = t.bas_no, 1
            kel = kucuk(metin[a:z])
            if any(h.isalpha() for h in kel):
                harf_hedefi(p["YAZ"], p["YAZE"], i, o, kel, kucuk(t.metin), 6)
            if k:
                p["KV"][i, j], p["KOK"][i, o + k] = 1, 1
                if t.lemma:
                    harf_hedefi(p["LEM"], p["EKLE"], i, o, kucuk(metin[a:a + k]), t.lemma, max(2, .5 * k) + (metin != c.metin) * 3)
    return p


def birlestir(C):
    """Art arda cümleler tek örnek olur (cümle bölmeyi öğretmek için)"""
    metin, B, uz = "", [], []
    for c in C:
        o, n = len(metin) + (1 if metin else 0), len(B)
        metin += (" " if metin else "") + c.metin
        B += [t._replace(bas=t.bas + o, bas_no=t.bas_no + n if t.bas_no > 0 else t.bas_no) for t in c.belirtecler]
        uz += c.cumleler
    return Ornek(metin, C[0].derlem, tuple(uz), B)


def sozde_oku(yol, no, siniflar_eski, kacinci=0, adim=4):
    """v3/etiketle3.py çıktısı (500 bin cümle): bağ etiketi yok, sınıflar yeni numaralara çevrilir"""
    cev = [np.array([no[k].get(v if k != "ikinci" else "\0", -100) for v in x] + [-100]) for k, x in siniflar_eski.items()]
    R = []
    for metin, T, d in pickle.load(open(yol, "rb"))[kacinci::adim]:
        B = []
        for bas, form, k, lemma, s in T:
            S = np.stack([c[np.where(s[:, i] < 0, len(c) - 1, s[:, i])] for i, c in enumerate(cev)], 1).astype(np.int16)
            S[0, -1] = 0 if s[0, -1] == 0 else -100
            B.append(Bel(bas, form, k, lemma, S, -100, -100))
        R.append(Ornek(metin, d, (len(B),), B))
    return R
