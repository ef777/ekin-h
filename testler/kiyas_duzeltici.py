"""Bozuk metinde adil rakip: ön düzeltici + zeyrek. EKİN de aynı düzelticilerle ölçülür.

    python testler/kiyas_duzeltici.py hazirla                 # veri/bozuk.json
    python testler/duzelt.py ...                              # ayrı ortamda, bkz. dosya başı
    python testler/kiyas_duzeltici.py olc --cihaz cuda        # rapor/kiyas_duzeltici.json
"""
import argparse
import json
import os
import random

import torch
import kiyas as K

V = os.path.join(K.KOK, "veri")


def veri(klasor):
    sozluk = {s.split("\t")[0]: s.rstrip("\n").endswith("H") for s in open(os.path.join(K.KOK, "colab", "ek_sozluk.tsv"), encoding="utf-8")}
    c, _ = K.derlemleri_oku(os.path.join(klasor, "ud"), sozluk)
    rast = random.Random(0)                                              # kiyas.py ile aynı bozuk metinler
    return c, [x.metin.translate(K.AKSANSIZ) for x in c], [K.yazim_hatasi(x, rast) for x in c]


def kelime_degistir(cumleler, metinler, duzeltme):
    """Ölçülen kelimeleri düzeltilmiş halleriyle değiştirir. -> metinler, her kelimenin (yeni başı, yeni boyu)"""
    yeni, yerler = [], []
    for c, m in zip(cumleler, metinler):
        parca, son, yer, boy = [], 0, [], 0
        for k in c.kelimeler:
            w = m[k.bas:k.bas + len(k.metin)]
            d = duzeltme.get(K.kucuk(w), w)
            parca += [m[son:k.bas], d]
            boy += k.bas - son
            yer.append((boy, len(d)))
            boy += len(d)
            son = k.bas + len(k.metin)
        yeni.append("".join(parca) + m[son:])
        yerler.append(yer)
    return yeni, yerler


def geri_tasi(cumleler, yerler, metinler, yeni, sinirlar):
    """Düzeltilmiş kelimedeki sınırları bozuk kelimedeki yerine taşır (boy farkı ortak önekten sonra düşülür)."""
    sonuc = []
    for c, yer, m, y, s in zip(cumleler, yerler, metinler, yeni, sinirlar):
        z = set()
        for k, (bas, boy) in zip(c.kelimeler, yer):
            a, b = K.kucuk(m[k.bas:k.bas + len(k.metin)]), K.kucuk(y[bas:bas + boy])
            ortak = 0
            while ortak < min(len(a), len(b)) and a[ortak] == b[ortak]:
                ortak += 1
            for p in s:
                q = p - bas
                if 0 < q < boy:
                    z.add(k.bas + (q if q <= ortak else q + len(a) - len(b)))
        sonuc.append(z)
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("is_", choices=["hazirla", "olc"])
    ap.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--agirlik", default=os.path.join(K.KOK, "ekin_bolucu.safetensors"))
    ap.add_argument("--veri", default=V)
    a = ap.parse_args()
    c, aksansiz, hatali = veri(a.veri)
    if a.is_ == "hazirla":
        kel = sorted({K.kucuk(m[k.bas:k.bas + len(k.metin)]) for x, m in zip(c, hatali) for k in x.kelimeler})
        json.dump({"aksansiz": aksansiz, "hatali_kelimeler": kel, "siklik_dosyasi": os.path.join(a.veri, "kelime_say.tsv")},
                  open(os.path.join(a.veri, "bozuk.json"), "w", encoding="utf-8"), ensure_ascii=False)
        print(len(aksansiz), "cümle", len(kel), "farklı hatalı kelime")
        return
    if a.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.4)
    ekin, zeyrek = K.Bolucu.yukle(a.agirlik, a.cihaz), K.Zeyrek()
    ekin_ek = lambda m: K.ekin_bol(ekin, m)[0]
    o = json.load(open(os.path.join(a.veri, "onarilmis.json"), encoding="utf-8"))
    son = {}

    def yaz(ad, s):
        son[ad] = K.olc(c, s)[0]
        print(f"{ad:38s} temiz {son[ad]['temiz']:5.1f} | kok saglam {son[ad]['kok_saglam']:5.1f}", flush=True)

    def dogru_kelime(metinler, yerler=None):
        n = d = 0
        for i, x in enumerate(c):
            for j, k in enumerate(x.kelimeler):
                bas, boy = yerler[i][j] if yerler else (k.bas, len(k.metin))
                n += 1
                d += K.kucuk(metinler[i][bas:bas + boy]) == K.kucuk(k.metin)
        return 100 * d / n

    temiz = [x.metin for x in c]
    for ad, f in (("EKIN", ekin_ek), ("zeyrek", zeyrek)):
        yaz(f"temiz | {ad}", f(temiz))
        yaz(f"aksansiz | {ad}", f(aksansiz))
        yaz(f"aksansiz | deasciifier + {ad}", f(o["deasciifier"]))
        yaz(f"hatali | {ad}", f(hatali))
        for d in ("siklik", "zemberek"):
            y, yer = kelime_degistir(c, hatali, o[d])
            yaz(f"hatali | {d} + {ad}", geri_tasi(c, yer, hatali, y, f(y)))
    assert all(len(x) == len(y) for x, y in zip(aksansiz, o["deasciifier"]))
    son["duzeltici_isabeti"] = {"aksansiz_ham": dogru_kelime(aksansiz), "deasciifier": dogru_kelime(o["deasciifier"])}
    for d in ("siklik", "zemberek"):
        son["duzeltici_isabeti"][d] = dogru_kelime(*kelime_degistir(c, hatali, o[d]))
    print(son["duzeltici_isabeti"])
    json.dump(son, open(os.path.join(K.KOK, "rapor", "kiyas_duzeltici.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
