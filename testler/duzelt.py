"""Bozuk metinleri onarır; kiyas_duzeltici.py kullanır. Ayrı ortam ister (pip install zemberek-python) ve
github.com/emres/turkish-deasciifier deposunun yolunu alır.

    python testler/duzelt.py veri/bozuk.json veri/onarilmis.json <turkish-deasciifier klasörü>
"""
import collections
import json
import logging
import sys
import time
from multiprocessing import Pool

ALFABE = "abcçdefgğhıijklmnoöprsştuüvyzâîû"
Z = None


def kur():
    global Z
    logging.disable(logging.CRITICAL)
    from zemberek import TurkishMorphology
    from zemberek.normalization.turkish_spell_checker import TurkishSpellChecker
    m = TurkishMorphology.create_with_defaults()
    Z = m, TurkishSpellChecker(m)


def zemberek_duzelt(w):
    """Zemberek kelimeyi tanıyorsa dokunmaz; tanımıyorsa ilk önerisini alır."""
    try:
        if any(not a.is_unknown() for a in Z[0].analyze(w).analysis_results):
            return w, w
        oneri = Z[1].suggest_for_word(w)
        return w, oneri[0] if oneri else w
    except Exception:
        return w, w


def siklik_duzeltici(yol):
    """Norvig usulü: listede olmayan kelime için bir harf uzaklıktaki en sık kelime."""
    sayi = {}
    for s in open(yol, encoding="utf-8"):
        k, n = s.rstrip("\n").split("\t")
        sayi[k] = int(n)

    def duzelt(w):
        if sayi.get(w, 0) >= 5:
            return w
        b = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        aday = {a + h + c[1:] for a, c in b if c for h in ALFABE} | {a + c[1:] for a, c in b if c} | {a + h + c for a, c in b for h in ALFABE}
        aday = [a for a in aday if a in sayi]
        return max(aday, key=sayi.get) if aday else w
    return duzelt


if __name__ == "__main__":
    girdi, cikti, deasci = sys.argv[1:4]
    sys.path.insert(0, deasci)
    from turkish.deasciifier import Deasciifier
    d = json.load(open(girdi, encoding="utf-8"))
    t = time.time()
    sonuc = {"deasciifier": [Deasciifier(m).convert_to_turkish() for m in d["aksansiz"]]}
    print("deasciifier", round(time.time() - t), "sn", flush=True)
    s = siklik_duzeltici(d["siklik_dosyasi"])
    sonuc["siklik"] = {w: s(w) for w in d["hatali_kelimeler"]}
    t = time.time()
    with Pool(8, kur) as p:
        sonuc["zemberek"] = dict(p.imap_unordered(zemberek_duzelt, d["hatali_kelimeler"], chunksize=100))
    print("zemberek", len(sonuc["zemberek"]), "kelime", round(time.time() - t), "sn")
    json.dump(sonuc, open(cikti, "w", encoding="utf-8"), ensure_ascii=False)
