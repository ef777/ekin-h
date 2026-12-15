"""Bilge-9B tokenizer'ı, EKİN bölücüsü ve EKİN'in öğretmeni zeyrek'in kök ayırma kıyası.

    python testler/kiyas.py --cihaz cuda        # cpu, cuda veya xpu; sonuç: rapor/kiyas.json

Hakem: UD Türkçe derlemlerindeki kökler (BOUN, Kenet, IMST; dev+test). EKİN bu etiketlerle eğitilmedi.
Gereken dosyalar README'de yazıyor.
"""
import argparse
import collections
import glob
import json
import logging
import os
import random
import re
import sys
import time

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
import numpy as np
import torch
import zeyrek
from tokenizers import Tokenizer
from ekin.bolucu import Bolucu

KUCUK_HARF = str.maketrans({"İ": "i", "I": "ı"})
AKSANSIZ = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU")
ALFABE = "abcçdefgğhıijklmnoöprsştuüvyz"
YALNIZ_HARF = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüâîûÂÎÛ]+$")
KELIME = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüâîûÂÎÛ]+")
UNSUZ_DEGISIMI = {("k", "ğ"), ("k", "g"), ("p", "b"), ("ç", "c"), ("t", "d")}

Kelime = collections.namedtuple("Kelime", "bas metin kok lemma tur grup")
Cumle = collections.namedtuple("Cumle", "metin kelimeler derlem")


def kucuk(s):
    return s.translate(KUCUK_HARF).lower()


# ------------------------------------------------------------------ altın veri
def kok_uzunlugu(kelime, lemma, tur):
    """Kökün kelime içinde kaç harf sürdüğü; lemma kelimeye uymuyorsa 0."""
    s, l = kucuk(kelime), kucuk(lemma)
    if tur in ("VERB", "AUX") and re.search("m[ae]k$", l) and not s.startswith(l):
        l = l[:-3]
    ortak = 0
    while ortak < min(len(s), len(l)) and s[ortak] == l[ortak]:
        ortak += 1
    if ortak == len(l):
        return ortak
    if ortak == len(l) - 1 and ortak < len(s) and (l[ortak], s[ortak]) in UNSUZ_DEGISIMI:
        return ortak + 1                                     # kulak -> kulağ|ı
    return ortak if ortak >= max(2, len(l) - 2) else 0       # burun -> burn|u


def derlemleri_oku(klasor, sozluk):
    """sozluk: {kelime: saklı mı}. Her kelime 'gorulen', 'sakli' veya 'yok' grubuna girer."""
    cumleler, elenen = [], 0
    for yol in sorted(glob.glob(os.path.join(klasor, "tr_*.conllu"))):
        derlem = os.path.basename(yol)[3:].split("-")[0]
        for blok in open(yol, encoding="utf-8").read().strip().split("\n\n"):
            metin = re.search(r"^# text = (.*)$", blok, re.M).group(1)
            satirlar = [s.split("\t") for s in blok.split("\n") if s and s[0] != "#"]
            konum, birlesik_sonu, kelimeler = 0, 0, []
            for i, s in enumerate(satirlar):
                if "." in s[0]:
                    continue
                if "-" in s[0]:                              # 5-6 gibi birleşik yazılan kelime: kökü ilk parçadan
                    birlesik_sonu = int(s[0].split("-")[1])
                    lemma, tur = satirlar[i + 1][2:4]
                elif int(s[0]) <= birlesik_sonu:
                    continue
                else:
                    lemma, tur = s[2:4]
                bas = metin.find(s[1], konum)
                if bas < 0:
                    continue
                konum = bas + len(s[1])
                if tur in ("PUNCT", "NUM", "SYM", "X") or len(s[1]) < 4 or not YALNIZ_HARF.match(s[1]):
                    continue
                kok = kok_uzunlugu(s[1], lemma, tur)
                if kok < 2:
                    elenen += 1
                    continue
                k = kucuk(s[1])
                grup = "yok" if k not in sozluk else "sakli" if sozluk[k] else "gorulen"
                kelimeler.append(Kelime(bas, s[1], kok, kucuk(lemma), tur, grup))
            if kelimeler:
                cumleler.append(Cumle(metin, kelimeler, derlem))
    return cumleler, elenen


# ------------------------------------------------------------------ bölücüler: metin listesi -> sınır kümeleri
class Zeyrek:
    """Öğretmen. EKİN'in etiketleri hazırlanırken kullanılan kural: en uzun kök, sonra en az parça.
    Çözemediği kelimeyi bölmez."""

    def __init__(self):
        logging.disable(logging.CRITICAL)
        self.cozucu, self.bellek = zeyrek.MorphAnalyzer(), {}

    def cozumler(self, kelime):
        k = kucuk(kelime)
        if k not in self.bellek:
            sonuc = set()
            try:
                for c in self.cozucu._parse(k):
                    parcalar = [m[1] for m in c.morphemes if m[1]]
                    if parcalar and kucuk("".join(parcalar)) == k:
                        sonuc.add(tuple(len(p) for p in parcalar))
            except Exception:
                pass
            self.bellek[k] = sonuc
        return self.bellek[k]

    def ic_sinirlar(self, kelime):
        c = self.cozumler(kelime)
        if not c:
            return set()
        return set(np.cumsum(max(c, key=lambda t: (t[0], -len(t), t)))[:-1].tolist())

    def __call__(self, metinler):
        return [{m.start() + p for m in KELIME.finditer(t) for p in {0} | self.ic_sinirlar(m.group())} for t in metinler]


def sozluk_tokenizer(yol):
    t = Tokenizer.from_file(yol)
    return t, lambda metinler: [{a for a, _ in e.offsets} for e in t.encode_batch(metinler, add_special_tokens=False)]


def ekin_bol(bolucu, metinler, yigin=32):
    """-> (ek sınırları, kelime sınırları)"""
    sira = sorted(range(len(metinler)), key=lambda i: len(metinler[i]))
    sonuc = [None] * len(metinler)
    for j in range(0, len(sira), yigin):
        secim = sira[j:j + yigin]
        for i, r in zip(secim, bolucu.sinirlar([metinler[i] for i in secim])):
            sonuc[i] = r
    return [r[0] for r in sonuc], [r[1] for r in sonuc]


# ------------------------------------------------------------------ ölçüler
def ic(sinirlar, k):
    return sorted(p - k.bas for p in sinirlar if 0 < p - k.bas < len(k.metin))


def olc(cumleler, sinirlar, sec=lambda k, derlem: True):
    n = saglam = bolunen = kirik = parca = ekli = sinir_var = temiz = 0
    cumle_basi = []
    for c, s in zip(cumleler, sinirlar):
        onceki = n, saglam
        for k in c.kelimeler:
            if not sec(k, c.derlem):
                continue
            x = ic(s, k)
            kok_saglam = not any(p < k.kok for p in x)
            n += 1
            saglam += kok_saglam
            bolunen += bool(x)
            kirik += not kok_saglam
            parca += len(x) + 1
            if len(k.metin) > k.kok:
                ekli += 1
                sinir_var += k.kok in x
                temiz += kok_saglam and k.kok in x
        cumle_basi.append((n - onceki[0], saglam - onceki[1]))
    yuzde = lambda a, b: 100 * a / max(b, 1)
    return {"n": n, "kok_saglam": yuzde(saglam, n), "bolunen": yuzde(bolunen, n), "bolunende_kok_kirik": yuzde(kirik, bolunen),
            "ekli_n": ekli, "kok_ek_siniri": yuzde(sinir_var, ekli), "temiz": yuzde(temiz, ekli), "parca_kelime": parca / max(n, 1)}, np.array(cumle_basi)


def rastgele_taban(cumleler, sinirlar, rast):
    """Her kelimeye aynı sayıda sınır, rastgele yerlere."""
    sonuc = []
    for c, s in zip(cumleler, sinirlar):
        y = set()
        for k in c.kelimeler:
            y |= {k.bas + p for p in rast.sample(range(1, len(k.metin)), len(ic(s, k)))}
        sonuc.append(y)
    return olc(cumleler, sonuc)[0]


def tutarlilik(cumleler, sinirlar):
    aile, kelime = collections.defaultdict(dict), collections.defaultdict(collections.Counter)
    for c, s in zip(cumleler, sinirlar):
        for k in c.kelimeler:
            x, w = ic(s, k), kucuk(k.metin)
            kelime[k.metin][tuple(x)] += 1
            aile[k.lemma, k.tur].setdefault(w, w[:x[0]] if x else w)
    aileler = [max(collections.Counter(v.values()).values()) / len(v) for v in aile.values() if len(v) >= 4]
    sik = [c for c in kelime.values() if sum(c.values()) >= 5]
    return {"ayni_kok_ayni_parca": 100 * float(np.mean(aileler)), "kok_aile_n": len(aileler),
            "tutarlilik": 100 * sum(max(c.values()) for c in sik) / sum(sum(c.values()) for c in sik)}


def morfem_siniri_sayimi(cumleler, sinirlar, ogretmen):
    """Kökü kırık sayılan kelimelerin kaçında kök içindeki bütün sınırlar zeyrek'e göre de bir ek sınırı?
    (yorgun|luk: UD kökü 'yorgunluk' sayar, zeyrek yapım ekini ayırır)"""
    kirik = morfem = 0
    for c, s in zip(cumleler, sinirlar):
        for k in c.kelimeler:
            icte = {p for p in ic(s, k) if p < k.kok}
            if icte:
                kirik += 1
                morfem += any(icte <= set(np.cumsum(t)[:-1].tolist()) for t in ogretmen.cozumler(k.metin))
    return {"kirik": kirik, "morfem_siniri": morfem, "yuzde": 100 * morfem / max(kirik, 1)}


def yazim_hatasi(c, rast):
    m = list(c.metin)
    for k in c.kelimeler:
        p = k.bas + rast.randrange(1, len(k.metin))
        m[p] = rast.choice([h for h in ALFABE if h != kucuk(m[p])])
    return "".join(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu", help="cpu, cuda veya xpu")
    ap.add_argument("--agirlik", default=os.path.join(KOK, "ekin_bolucu.safetensors"))
    ap.add_argument("--veri", default=os.path.join(KOK, "veri"))
    ap.add_argument("--cikti", default=os.path.join(KOK, "rapor", "kiyas.json"))
    a = ap.parse_args()
    if a.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.4)       # Windows taşan belleği sessizce RAM'e yazıyor

    ekin = Bolucu.yukle(a.agirlik, a.cihaz)
    ogretmen = Zeyrek()
    bilge_tok, bilge = sozluk_tokenizer(os.path.join(a.veri, "bilge_tokenizer.json"))
    bpe_tok, bpe = sozluk_tokenizer(os.path.join(a.veri, "bpe32k.json"))
    sozluk = {s.split("\t")[0]: s.rstrip("\n").endswith("H") for s in open(os.path.join(KOK, "colab", "ek_sozluk.tsv"), encoding="utf-8")}
    cumleler, elenen = derlemleri_oku(os.path.join(a.veri, "ud"), sozluk)
    metinler = [c.metin for c in cumleler]
    tum = [k for c in cumleler for k in c.kelimeler]
    cozulen = {k.metin for k in tum if ogretmen.cozumler(k.metin)}

    def hepsi(m):
        ek, kelime = ekin_bol(ekin, m)
        return {"Bilge": bilge(m), "BPE32K": bpe(m), "zeyrek": ogretmen(m), "EKIN_ek": ek, "EKIN_kelime": kelime}

    S = hepsi(metinler)
    son = {"say": {"cumle": len(cumleler), "kelime": len(tum), "kok_uymadi": elenen, "grup": collections.Counter(k.grup for k in tum),
                   "yok_zeyrek_cozuyor": sum(k.grup == "yok" and k.metin in cozulen for k in tum),
                   "zeyrek_cozemiyor": sum(k.metin not in cozulen for k in tum)}}
    for ad in ("genel", "db", "sozluk", "zeyrek_cozemedigi", "rastgele", "bozuk", "kirik_morfem"):
        son[ad] = {}
    cumle_basi = {}
    for ad, s in S.items():
        son["genel"][ad], cumle_basi[ad] = olc(cumleler, s)
        son["genel"][ad] |= tutarlilik(cumleler, s)
        son["db"][ad] = {d: olc(cumleler, s, lambda k, db: db == d)[0] for d in ("boun", "kenet", "imst")}
        son["sozluk"][ad] = {g: olc(cumleler, s, lambda k, db: k.grup == g)[0] for g in ("gorulen", "sakli", "yok")}
        son["zeyrek_cozemedigi"][ad] = olc(cumleler, s, lambda k, db: k.metin not in cozulen)[0]
        son["rastgele"][ad] = rastgele_taban(cumleler, s, random.Random(0))
        son["kirik_morfem"][ad] = morfem_siniri_sayimi(cumleler, s, ogretmen)

    # cümle örneklemeli %95 aralık: Bilge'ye göre kök sağlamlığı farkı
    ornek = np.random.default_rng(0).integers(0, len(cumleler), (2000, len(cumleler)))
    oran = lambda ad, i: 100 * cumle_basi[ad][i, 1].sum() / cumle_basi[ad][i, 0].sum()
    for ad in ("EKIN_ek", "EKIN_kelime"):
        fark = [oran(ad, i) - oran("Bilge", i) for i in ornek]
        son["genel"][ad]["fark_bilge_95"] = np.percentile(fark, [2.5, 97.5]).tolist()

    rast = random.Random(0)
    bozuk = {"aksansiz": [m.translate(AKSANSIZ) for m in metinler], "BUYUK": [m.replace("i", "İ").upper() for m in metinler],
             "yazim_hatasi": [yazim_hatasi(c, rast) for c in cumleler]}
    for ad, yeni in bozuk.items():
        uyan = [i for i in range(len(metinler)) if len(yeni[i]) == len(metinler[i])]
        for t, s in hepsi([yeni[i] for i in uyan]).items():
            son["bozuk"].setdefault(ad, {})[t] = olc([cumleler[i] for i in uyan], s)[0]

    kelime_say = sum(len(m.split()) for m in metinler)
    son["token_kelime"] = {"Bilge": sum(len(e.ids) for e in bilge_tok.encode_batch(metinler, add_special_tokens=False)) / kelime_say,
                           "BPE32K": sum(len(e.ids) for e in bpe_tok.encode_batch(metinler, add_special_tokens=False)) / kelime_say,
                           "EKIN_ek": sum(map(len, S["EKIN_ek"])) / kelime_say, "EKIN_kelime": sum(map(len, S["EKIN_kelime"])) / kelime_say}
    # zeyrek'in hızı: bellek boş, metin sırasıyla (tekrar eden kelime bellekten gelir)
    taze, t = Zeyrek(), time.time()
    parca = metinler[:1500]
    t = time.time()
    taze(parca)
    son["zeyrek_hiz_kb_sn"] = sum(len(m.encode()) for m in parca) / 1e3 / (time.time() - t)

    rast = random.Random(0)
    son["hata_ornek"] = {}
    for ad in ("Bilge", "EKIN_ek"):
        h = []
        for c, s in zip(cumleler, S[ad]):
            for k in c.kelimeler:
                x = ic(s, k)
                if any(p < k.kok for p in x):
                    h.append(["|".join(k.metin[i:j] for i, j in zip([0] + x, x + [len(k.metin)])), k.lemma, k.grup])
        son["hata_ornek"][ad] = rast.sample(h, 25)
    json.dump(son, open(a.cikti, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(json.dumps(son["say"], ensure_ascii=False), "| zeyrek", round(son["zeyrek_hiz_kb_sn"], 1), "KB/sn")
    bolumler = {"genel": son["genel"]} | {g: {t: v[g] for t, v in son["sozluk"].items()} for g in ("gorulen", "sakli", "yok")}
    bolumler |= {"zeyrek cozemedigi": son["zeyrek_cozemedigi"]} | son["bozuk"]
    for b, d in bolumler.items():
        for t, v in d.items():
            print(f"{b:18s} {t:12s} n {v['n']:6d} | kok saglam {v['kok_saglam']:5.1f} | temiz {v['temiz']:5.1f} | sinir var {v['kok_ek_siniri']:5.1f} | "
                  f"bolunende kirik {v['bolunende_kok_kirik']:5.1f} | bolunen {v['bolunen']:5.1f} | tutarlilik {v.get('tutarlilik', float('nan')):.1f}")
    print("kirik sayilanda morfem siniri:", son["kirik_morfem"])


if __name__ == "__main__":
    main()
