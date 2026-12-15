"""Bölücüye yol gösteren etiketler. y1: aşama-1 (ek sınırı), y2: aşama-2 (kelime başı). 1=böl, 0=bölme, 255=serbest (kayıp yok)."""
import re
import numpy as np

KELIME = re.compile(rb"(?:[A-Za-z]|[\xc3-\xc5][\x80-\xbf])+")
TR = str.maketrans({"İ": "i", "I": "ı"})
BOSLUK = b" \n\t\r"
KESME = re.compile(rb"'|\xe2\x80\x99")
BOS = 255


class Etiketleyici:
    def __init__(self, yol):
        self.s, self.sakli, self.bellek = {}, set(), {}
        for l in open(yol, encoding="utf-8"):
            w, y, h = l.rstrip("\n").split("\t")
            self.s[w] = tuple(map(int, y.split(",")))
            if h:
                self.sakli.add(w)

    def bak(self, ham):
        """ham kelime baytları -> (ek sınırlarının bayt konumları, kök bayt uzunluğu, saklı mı) | None"""
        r = self.bellek.get(ham, 0)
        if r != 0:
            return r
        r = None
        w = ham.decode("utf-8", "ignore"); k = w.translate(TR).lower()
        y = self.s.get(k)
        if y is not None and len(k) == len(w) and sum(y) == len(w):
            c, kon = 0, []
            for u in y[:-1]:
                c += u; kon.append(len(w[:c].encode()))
            r = (kon, kon[0] if kon else len(ham), k in self.sakli)
        if len(self.bellek) < 3_000_000:
            self.bellek[ham] = r
        return r

    def satir(self, b):
        n = len(b)
        y1, y2 = bytearray([BOS]) * n, bytearray([BOS]) * n
        onceki_bosluk = False
        for i, c in enumerate(b):                       # boşluk ve belge ayırıcı (0)
            if c == 0:
                y1[i] = y2[i] = 1; onceki_bosluk = False
            elif c in BOSLUK:
                y1[i] = y2[i] = 0 if onceki_bosluk else 1; onceki_bosluk = True
            else:
                onceki_bosluk = False
        for m in KESME.finditer(b):
            y1[m.start()] = 1                           # İstanbul|'daki
        for m in KELIME.finditer(b):
            a, s = m.span()
            if a == 0 or s == n:
                continue                                # pencere kenarında yarım kelime
            o = b[a - 1]
            if o in BOSLUK:
                y1[a] = y2[a] = 0                       # sınır boşlukta kondu, ilk harfte tekrar bölme
            elif o == 0:
                y1[a] = y2[a] = 1
            elif o == 39 or o >= 128:
                y1[a] = 0; continue                     # kesmeden sonraki ek: içi serbest
            r = self.bak(m.group())
            if r is None or r[2]:
                continue                                # bilinmeyen ya da saklı kelime: içi serbest
            y1[a + 1:s] = y2[a + 1:s] = bytes(s - a - 1)
            for k in r[0]:
                y1[a + k] = 1; y2[a + k] = BOS          # ek sınırı: aşama-1 böler, aşama-2 serbest
        return y1, y2

    def yigin(self, x):
        """x: uint8 [B,L] -> y1, y2 uint8 [B,L]"""
        R = [self.satir(r.tobytes()) for r in x]
        y1 = np.stack([np.frombuffer(r[0], np.uint8) for r in R]).copy()
        y2 = np.stack([np.frombuffer(r[1], np.uint8) for r in R]).copy()
        devam = (x & 0xC0) == 0x80
        y1[devam] = BOS; y2[devam] = BOS; y1[:, 0] = BOS; y2[:, 0] = BOS
        return y1, y2
