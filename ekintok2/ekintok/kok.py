"""Kök modu: tokenizer 2'nin (64k) çıktısını, sık kelimelerde EKİN-3'ün bulduğu kök sınırından yeniden böler.

    from ekintok import KokTokenizer
    t = KokTokenizer()                                # ekin2_64k.ekt + ekin2_64k_kok.npz (ilk seferde iner)
    t.parcala("Kitaplarımızı evlerinden getirdiler.")

Çözümleme, arama, sözlük işleri içindir. Dil modeli eğitmek için önerilmez: aynı küçük modelde bit/baytı %0,4-2,2 kötüleştirdi.
Kayıpsızdır: coz(kodla(metin)) == metin. Yalnız kelime içindeki parça sınırları değişir; sözlük aynıdır.
Tablo, en sık 300 bin kelime türünden 35 bininin yeni bölmesini taşır; ötekiler tokenizer 2'deki gibi kalır."""
import numpy as np
from . import Tokenizer, dosya

UST, KAY = 3, 17                                                    # kelime en çok 3 parça; parça başına 17 bit


def _anahtar(x, bas, n):
    k = n.astype(np.int64) << (KAY * UST)
    for j in range(UST):
        e = n > j
        k[e] |= x[np.minimum(bas[e] + j, len(x) - 1)].astype(np.int64) << (KAY * (UST - 1 - j))
    k[n > UST] = -1
    return k


class KokTokenizer(Tokenizer):
    def __init__(s, ad="64k", tablo=None):
        super().__init__(ad)
        q = np.load(tablo or dosya("64k_kok"))
        s._ak, s._ofs, s._ids = q["anahtar"], q["ofs"], q["ids"]
        B = [s.coz_bayt([i]) for i in range(s.boy)]
        s._bos = np.array([b[:1] in (b" ", b"\n", b"\t", b"\r") for b in B])
        s._harf = np.array([any(h.isalpha() for h in b.decode("utf-8", "ignore")) for b in B])
        s._isr = np.zeros(s.boy, bool)
        s._isr[list(s.isaret)] = True

    def bol(s, x):
        """tokenizer 2 kimlikleri -> kök modu kimlikleri"""
        x = np.asarray(x, np.int64)
        if len(x) == 0:
            return x.astype(np.uint32)
        m, h = s._isr[x], s._harf[x]
        pm, ph = np.r_[False, m[:-1]], np.r_[False, h[:-1]]
        yeni = m | (x == 0) | ~h | ~ph | s._bos[x]                    # kelime grubu: büyük harf işaretinden sonraki harfli parçalar
        yeni &= ~pm | (x == 0)
        yeni[0] = True
        bas = np.flatnonzero(yeni)
        g = np.cumsum(yeni) - 1
        boy = np.diff(np.r_[bas, len(x)])
        gi = m[bas]
        cb, cn = bas + gi, boy - gi
        kel = np.bincount(g, h, len(bas)) > 0
        a = _anahtar(x, cb, cn)
        j = np.clip(np.searchsorted(s._ak, a), 0, len(s._ak) - 1)
        d = np.flatnonzero((s._ak[j] == a) & kel & (cn > 0))
        if len(d) == 0:
            return x.astype(np.uint32)
        R, son = [], 0
        for k in d.tolist():
            R.append(x[son:cb[k]])
            R.append(s._ids[s._ofs[j[k]]:s._ofs[j[k] + 1]].astype(np.int64))
            son = cb[k] + cn[k]
        R.append(x[son:])
        return np.concatenate(R).astype(np.uint32)

    def toplu(s, metinler, cok=True):
        return [s.bol(y) for y in super().toplu(metinler, cok)]
