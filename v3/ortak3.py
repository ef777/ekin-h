"""Eğitim ve ölçümün ortak parçaları: yazım bozma, tensöre çevirme, çözme, puanlama."""
import collections
import numpy as np
import torch
import torch.nn.functional as F
from veri3 import ANAHTARLAR, Soz, hizala, kucuk
import model as M
from model3 import DERLEM, ONEK, SIL

ASC = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU")
HARFLER = "abcçdefgğhıijklmnoöprsştuüvyz"
KLAVYE = ["qwertyuıopğü", "asdfghjklşi", "zxcvbnmöç"]
KOMSU = {h: [s[j] for j in (i - 1, i + 1) if 0 <= j < len(s)] + [x[i] for x in KLAVYE if x is not s and i < len(x)]
         for s in KLAVYE for i, h in enumerate(s)}
UNLULER = set("aeıioöuü")


def buyut(s):
    return s.replace("i", "İ").replace("ı", "I").upper()


# ------------------------------------------------------------------ yazım bozma (yalnız eğitim)
def harf_hatasi(w, k, r):
    """Kelimede tek bir hata; k = kök sonu, birlikte kayar."""
    w, i = list(w), int(r.integers(0, len(w)))
    t = r.choice(["rastgele", "komsu", "sil", "ekle", "takas", "uzat", "unlu"], p=[.3, .2, .14, .1, .1, .08, .08])
    if t == "rastgele":
        w[i] = HARFLER[int(r.integers(0, len(HARFLER)))]
    elif t == "komsu":
        a = KOMSU.get(w[i], HARFLER)
        w[i] = a[int(r.integers(0, len(a)))]
    elif t == "ekle":
        w.insert(i, HARFLER[int(r.integers(0, len(HARFLER)))])
        k += i < k
    elif t == "takas" and i + 1 < len(w):
        w[i], w[i + 1] = w[i + 1], w[i]
    elif t == "uzat":                                                    # çoook
        n = int(r.integers(1, 4))
        w[i:i] = [w[i]] * n
        k += n * (i < k)
    elif len(w) > 4 and (t == "sil" or t == "unlu" and w[i] in UNLULER):
        del w[i]
        k -= i < k
    return "".join(w), max(1, min(k, len(w)))


def boz(c, r, kip):
    """-> (metin, [(bas, son, kök sonu ya da 0)]) kelime sırası korunur"""
    T = [(t.bas, t.bas + len(t.metin), t.kok) for t in c.belirtecler]
    cevir = {"ascii": lambda s: s.translate(ASC), "buyuk": buyut, "kucuk": kucuk}.get(kip)
    if kip == "temiz" or cevir:
        m = cevir(c.metin) if cevir else c.metin
        return (m, T) if len(m) == len(c.metin) else (c.metin, T)
    m = c.metin.translate(ASC) if r.random() < .25 else c.metin          # gerçek yazıda ikisi birlikte olur
    m = kucuk(m) if r.random() < .4 else m
    if len(m) != len(c.metin):
        m = c.metin
    oran, P, Y, son = (1.0 if kip == "hata1" else .4), [], [], 0
    uz = 0
    for (a, z, k), t in zip(T, c.belirtecler):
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


# ------------------------------------------------------------------ sınıflar
def ayir(o):
    """'Case=Loc|Number=Sing' -> {'Case': 'Loc', ...}"""
    return dict(x.split("=", 1) for x in o.split("|") if "=" in x)


def sinif_listesi(C, en_az=5):
    S = {k: collections.Counter() for k in ["tur"] + ANAHTARLAR + ["ikinci"]}
    for c in C:
        for t in c.belirtecler:
            for i, s in enumerate(t.sozler[:2]):
                S["tur"][s.tur] += 1
                for k, v in ayir(s.ozellik).items():
                    if k in S:
                        S[k][v] += 1
                if i:
                    S["ikinci"][f"{len(s.form)} {s.lemma}"] += 1          # ikinci sözcüğün harf sayısı ve lemması
    return {k: ["_"] + [v for v, n in x.most_common() if n >= en_az] for k, x in S.items()}


def sinif_no(siniflar):
    return {k: {v: i for i, v in enumerate(x)} for k, x in siniflar.items()}


Sozde = collections.namedtuple("Sozde", "lemma sinif")


def hedefler(t, no):
    """belirteç -> [[yuva 1 sınıfları], [yuva 2 sınıfları]]; bilinmeyen değer -100 (öğretilmez)"""
    if not isinstance(t.sozler, list):                                     # sözde etiket: sınıflar hazır
        return t.sozler.sinif
    R = []
    for i in range(2):
        s = t.sozler[i] if i < len(t.sozler) else None
        o = ayir(s.ozellik) if s else {}
        y = [no["tur"].get(s.tur, -100) if s else 0] + [no[k].get(o.get(k, "_"), -100) for k in ANAHTARLAR]
        ik = t.sozler[1] if len(t.sozler) > 1 else None
        y.append(no["ikinci"].get(f"{len(ik.form)} {ik.lemma}", -100) if ik else 0)
        if i and not s:
            y = [-100] * len(y)                                            # ikinci sözcük yoksa yalnız 1. yuvadan öğren
        R.append(y)
    return R


# ------------------------------------------------------------------ tensörler
def paketle(O, derlemler, C=None, no=None, kelime_kat=8):
    """O: [(metin, [(bas, son, kok)])]; C ve no verilirse hedefler de kurulur."""
    L = (max(len(t) for t, _ in O) + ONEK + 1 + 15) // 16 * 16
    W = (max(len(Y) for _, Y in O) + kelime_kat - 1) // kelime_kat * kelime_kat
    B = len(O)
    p = {"X": np.zeros((B, L), np.int64), "D": np.array(derlemler), "K": np.zeros((B, W, L), np.float32)}
    if C:
        p |= {"KOK": np.zeros((B, L), np.float32), "KV": np.zeros((B, W), np.float32),
              "LEM": np.full((B, L), -100), "EKLE": np.full((B, L), -100), "SIN": np.full((B, W, 2, len(no)), -100)}
    for i, (metin, Y) in enumerate(O):
        p["X"][i, 0], p["X"][i, 1] = M.BILINMEYEN, M.SOZLUK[" "]
        p["X"][i, ONEK:ONEK + len(metin)] = M.kodla(metin)
        p["X"][i, ONEK + len(metin)] = M.SOZLUK["\n"]
        for j, (a, z, k) in enumerate(Y):
            p["K"][i, j, ONEK + a:ONEK + z] = 1
            if not C:
                continue
            t = C[i].belirtecler[j]
            p["SIN"][i, j] = hedefler(t, no)
            if not k:
                continue
            p["KV"][i, j] = 1
            p["KOK"][i, ONEK + a + k] = 1
            lemma = t.sozler[0].lemma if isinstance(t.sozler, list) else t.sozler.lemma
            if not lemma:
                continue
            mal, yol = hizala(kucuk(metin[a:a + k]), lemma)
            if mal is not None and mal <= max(2, .5 * k) + (metin != C[i].metin) * 3:
                for u, (h, ek) in enumerate(yol):
                    h, ek = SIL if h is None else M.SOZLUK.get(h, -100), M.SOZLUK.get(ek, -100) if ek else 0
                    p["LEM"][i, ONEK + a + u], p["EKLE"][i, ONEK + a + u] = h, ek
    return p


def kayiplar(cikti, p, boyut):
    """Dizinlemesiz kayıplar. p: GPU tensörleri"""
    kok, _, lem, ekl, sin = cikti
    MK = F.pad(p["K"], (1, 0))[..., :-1]                                   # kök sonu adayları: bas+1 .. son
    lp = kok[:, None].expand(-1, MK.shape[1], -1).masked_fill(MK < .5, -1e4).log_softmax(-1)
    n = p["KV"].sum().clamp(min=1)
    kk = -(lp * MK * p["KOK"][:, None] * p["KV"][..., None]).sum() / n
    kl = F.cross_entropy(lem.flatten(0, 1), p["LEM"].flatten(), ignore_index=-100)
    ke = F.cross_entropy(ekl.flatten(0, 1), p["EKLE"].flatten(), ignore_index=-100)
    ks = []
    for i, s in enumerate(sin.split(boyut, -1)):
        ks.append(F.cross_entropy(s.flatten(0, 2), p["SIN"][..., i].flatten(), ignore_index=-100))
    return kk, kl, ke, ks[0], sum(ks[1:])


# ------------------------------------------------------------------ çözme
def lemma_yaz(kelime, k, harfler, ekler, tur):
    """kök harfleri + modelin harf düzeltmeleri -> sözlük hâli"""
    y = "".join(("" if h == SIL else TERS.get(h, w)) + (TERS.get(e, "") if e else "")
                for w, h, e in zip(kucuk(kelime)[:k], harfler, ekler))
    y = y or kucuk(kelime)[:k]
    return y


TERS = {i: h for h, i in M.SOZLUK.items()}


@torch.no_grad()
def coz(m, O, derlem="?", cihaz="xpu", parti=48, kokler=None):
    """O: [(metin, [(bas, son, ...)])] -> her cümlede [(kök sonu, [Soz, ...])]
    kokler: kokler.Kokler verilirse, modelin yazdığı ama listede olmayan kök en yakın bilinen köke çekilir."""
    ad, R = list(m.siniflar), [None] * len(O)
    D = [derlem] * len(O) if isinstance(derlem, str) else derlem
    sira = sorted(range(len(O)), key=lambda i: len(O[i][0]))
    for q in range(0, len(sira), parti):
        I = sira[q:q + parti]
        p = paketle([O[i] for i in I], [DERLEM.index(D[i]) if D[i] in DERLEM else 0 for i in I])
        with torch.autocast(cihaz, dtype=torch.bfloat16, enabled=cihaz != "cpu"):
            kok, _, lem, ekl, sin = m(*(torch.from_numpy(p[k]).to(cihaz) for k in "XDK"))
        kok = kok.float().cpu().numpy()
        if kokler:
            ll, le = lem.log_softmax(-1).cpu().numpy(), ekl.log_softmax(-1).cpu().numpy()
        lem, ekl = lem[..., 1:].argmax(-1).cpu().numpy() + 1, ekl.argmax(-1).cpu().numpy()      # 0 = dolgu
        sin = np.stack([s.argmax(-1).cpu().numpy() for s in sin.split(m.boyut, -1)], -1)
        for j, i in enumerate(I):
            metin, R[i] = O[i][0], []
            for w, (a, z, *_) in enumerate(O[i][1]):
                o, x = ONEK + a, [dict(zip(ad, ((m.siniflar[k][c]) for k, c in zip(ad, sin[j, w, y])))) for y in range(2)]
                k = 1 + int(kok[j, o + 1:ONEK + z + 1].argmax())
                f = ["|".join(f"{b}={v}" for b, v in sorted(y.items(), key=lambda t: t[0].lower()) if v != "_" and b not in ("tur", "ikinci")) or "_" for y in x]
                kel, S = metin[a:z], []
                if x[0]["ikinci"] != "_":
                    n, l2 = x[0]["ikinci"].split(" ", 1)
                    n = int(n)
                    if 0 < n < len(kel):
                        S = [Soz(kel[-n:], l2, x[1]["tur"], f[1])]
                        kel = kel[:-n]
                k = min(k, len(kel))
                if x[0]["tur"] in ("PUNCT", "NUM", "SYM") or not any(h.isalpha() for h in kel):
                    k, l = len(kel), kucuk(kel)
                else:
                    l = lemma_yaz(kel, k, lem[j, o:o + k], ekl[j, o:o + k], x[0]["tur"])
                    if kokler:
                        l = kokler.duzelt(l, ll[j, o:o + k], le[j, o:o + k])
                R[i].append((k, [Soz(kel, l, x[0]["tur"], f[0])] + S))
    return R


# ------------------------------------------------------------------ puanlama
def suz(o):
    """Yalnız ölçülen etiketler (Abbr, Typo, ExtPos gibi nadir olanlar altında da yok sayılır)"""
    return "|".join(sorted(f"{k}={v}" for k, v in ayir(o).items() if k in ANAHTARLAR)) or "_"


def cekirdek(o):
    """Derlemlerin hemfikir olduğu ekler: hâl (yalın hariç), çoğul, iyelik, olumsuzluk"""
    o = ayir(o)
    return (o.get("Case") if o.get("Case") != "Nom" else None, o.get("Number") == "Plur", o.get("Number[psor]"), o.get("Person[psor]"), o.get("Polarity") == "Neg")


def olc3(C, R, kok_altin=None):
    """Belirteç başına, ilk sözcük üzerinden. 'hepsi' = tür + etiketler + lemma birlikte; 'birlesik' = iki sözcüklü belirteçlerde F1."""
    n = collections.Counter()
    for i, (c, y) in enumerate(zip(C, R)):
        for j, (t, (k, S)) in enumerate(zip(c.belirtecler, y)):
            g, s = t.sozler[0], S[0]
            lem = kucuk(s.lemma) == g.lemma
            et = suz(s.ozellik) == suz(g.ozellik)
            n["n"] += 1
            n["lemma"] += lem
            n["tur"] += s.tur == g.tur
            n["etiket"] += et
            n["hepsi"] += lem and et and s.tur == g.tur
            n["b_altin"] += len(t.sozler) > 1
            n["b_tahmin"] += len(S) > 1
            n["b_ok"] += len(S) > 1 and len(t.sozler) > 1
            if t.olculur and len(t.metin) >= 4 and t.kok < len(t.metin):
                n["ekli"] += 1
                n["ekli_kok"] += k == (kok_altin[i][j] if kok_altin else t.kok)
                n["ekli_lemma"] += lem
                n["ekli_etiket"] += et
                n["ekli_cekirdek"] += cekirdek(s.ozellik) == cekirdek(g.ozellik)
    y = {k: 100 * n[k] / n["n"] for k in ("lemma", "tur", "etiket", "hepsi")}
    y |= {k: 100 * n[k] / max(n["ekli"], 1) for k in ("ekli_kok", "ekli_lemma", "ekli_etiket", "ekli_cekirdek")}
    y["birlesik_F1"] = 200 * n["b_ok"] / max(n["b_altin"] + n["b_tahmin"], 1)
    return y | {"n": n["n"], "n_ekli": n["ekli"]}


def yaz(ad, o):
    print(f"{ad:34s} kök {o['ekli_kok']:5.2f} | ekli lemma {o['ekli_lemma']:5.2f} etiket {o['ekli_etiket']:5.2f} çekirdek {o['ekli_cekirdek']:5.2f} | tümü: lemma {o['lemma']:5.2f} "
          f"tür {o['tur']:5.2f} etiket {o['etiket']:5.2f} hepsi {o['hepsi']:5.2f} | birleşik F1 {o['birlesik_F1']:5.2f}", flush=True)


def eski_bozuk(C, C2, kip):
    """EKİN-2 testindeki aynı bozuk metin (ascii, hata1: harf sayısı değişmez, konumlar korunur)"""
    import ince as I
    r = np.random.default_rng(0)
    return [(I.boz(c2, r, kip)[0], [(t.bas, t.bas + len(t.metin), t.kok) for t in c.belirtecler]) for c, c2 in zip(C, C2)]
