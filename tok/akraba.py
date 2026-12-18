"""Akrabalık tablosu: her parça -> en çok 8 özellik numarası (0 = boş). EKİN-3'ün kök tablosundan kurulur.
python tok/akraba.py <kok3.tsv> <tokenizer.ekt|.json> <çıktı.npz> [kip]
kip 1: kök, ek, yazılış, ön | 2: + aksansız kök ve ek | 3: + harf üçlüleri | 4: yalnız yazılış, ön, harf üçlüleri"""
import collections
import re
import sys
import numpy as np
ASC = str.maketrans("ığşçöüâîû", "igscouaiu")
KUCUK = str.maketrans("Iİ", "ıi")
EKB = str.maketrans("aeıiuüdtcçkgğbp", "AAIIIIDDCCKKKPP")                  # ek biçimbirimi: ünlü uyumu, sertleşme, yumuşama
SONB = str.maketrans("bcdgğ", "pçtkk")                                     # kitab- = kitap, ağac- = ağaç
kucuk = lambda s: s.translate(KUCUK).lower()


def kokleri_oku(yol):
    K = {}
    for x in open(yol, encoding="utf-8"):
        w, n = x.rstrip("\n").split("\t")
        K[w] = int(n)
    return K


def ekler(K, en_az=30):
    """kaç ayrı kökün ardında görülmüş: gerçek ek dizileri"""
    c = collections.Counter(w[n:] for w, n in K.items() if 0 < n < len(w))
    return {e: s for e, s in c.items() if s >= en_az}


def ozellik(p, K, E, kip=1):
    """parça metni -> özellik adları"""
    R, S = re.findall(r"[^\W\d_]+", p), []
    if not R:
        return []
    for i, w in enumerate(R[:3]):
        k, ic = kucuk(w), i == 0 and p[0] == w[0]                           # ic: önünde boşluk/işaret yok, kelimenin ortası olabilir
        if ic and w == k and k in E and (k not in K or E[k] > 300 or len(k) < 3):
            S.append("ek:" + k.translate(EKB))
            if kip > 1:
                S.append("düzek:" + k.translate(ASC))
            continue
        n = K.get(k) or len(k)
        kok = k[:n]
        S.append("kök:" + kok[:-1] + kok[-1].translate(SONB))
        if kip > 1:
            S.append("düz:" + (kok[:-1] + kok[-1].translate(SONB)).translate(ASC))
        if n < len(k) and i == len(R[:3]) - 1:
            S.append("ek:" + k[n:].translate(EKB))
            if kip > 1:
                S.append("düzek:" + k[n:].translate(ASC))
    w = R[0]
    S.append("yazılış:" + ("BÜYÜK" if len(w) > 1 and w.isupper() else "İlk" if w[0].isupper() else "küçük"))
    S.append("ön:" + (p[:p.index(w)] or "yok"))
    if kip == 4:                                                            # denetim: EKİN bilgisi yok, yalnız yazılış ve harf üçlüleri
        S = [x for x in S if x[:3] in ("yaz", "ön:")]
    if kip > 2:
        z = "<" + "|".join(map(kucuk, R)).translate(ASC) + ">"
        S += ["3:" + z[i:i + 3] for i in range(len(z) - 2)][:20]
    return S


def kur(P, K, kip=1):
    E = ekler(K)
    O = [ozellik(p, K, E, kip) if "�" not in p else [] for p in P]
    c = collections.Counter(x for o in O for x in o)
    no = {x: i + 1 for i, (x, n) in enumerate(c.most_common()) if n > 1}    # tek parçada geçen özellik bir şey paylaştırmaz
    T = np.zeros((len(P), max(map(len, O))), np.int32)
    for i, o in enumerate(O):
        y = [no[x] for x in o if x in no]
        T[i, :len(y)] = y
    return T, list(no), O


if __name__ == "__main__":
    kok, yol, cikti = sys.argv[1:4]
    if yol.endswith(".json"):
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(yol)
        P = [t.decode([i]) for i in range(t.get_vocab_size())]
    else:
        from ekintok import Tokenizer
        t = Tokenizer(yol)
        P = [t.coz_bayt([i]).decode("utf-8", "replace") for i in range(len(t))]
    T, ad, O = kur(P, kokleri_oku(kok), int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    np.savez_compressed(cikti, tablo=T, ad=np.array(ad))
    print(cikti, T.shape, len(ad), "özellik;", collections.Counter(x.split(":")[0] for x in ad), "| özelliği olan parça %", round(100 * (T[:, 0] > 0).mean(), 1))
    for i in np.random.default_rng(1).integers(256, len(P), 24):
        print("  ", repr(P[i]), O[i])
