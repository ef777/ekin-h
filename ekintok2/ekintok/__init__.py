"""EKİN tokenizer: Türkçe için kök hizalı, kayıpsız, akrabalık tablolu.

    from ekintok import Tokenizer
    t = Tokenizer("64k")                          # 32k | 64k | 128k (ilk seferde iner) ya da .ekt yolu
    t.kodla("Kitaplarımızı getirdiler.");  t.coz(ids);  t.parcala(metin);  t.toplu([...])

    from ekintok import KokTokenizer               # kök modu (yalnız 64k): sık kelimeler kök sınırından bölünür
"""
import ctypes
import os
import sys
import urllib.request
import numpy as np
__version__ = "2.1.0"
SURUM = "https://github.com/ef777/ekin-h/releases/download/v0.4/"
SURUM_KOK = "https://github.com/ef777/ekin-h/releases/download/v0.5/"      # kök modu tablosu
BOYLAR = ("32k", "64k", "128k")
_AD = {"win32": "ekintok.dll", "darwin": "libekintok.dylib"}.get(sys.platform, "libekintok.so")
_BURASI = os.path.dirname(os.path.abspath(__file__))
_c = None


def _kitaplik():
    global _c
    if _c:
        return _c
    for k in (os.environ.get("EKINTOK", ""), _BURASI, os.path.join(_BURASI, "..", "rust", "target", "release")):
        if k and os.path.exists(os.path.join(k, _AD)):
            break
    else:
        raise FileNotFoundError(f"{_AD} bulunamadı. Bu sistem için derleyin: rust klasöründe 'cargo build --release'")
    c, v, n = ctypes.CDLL(os.path.join(k, _AD)), ctypes.c_void_p, ctypes.c_size_t
    for ad, tur, arg in (("yukle", v, [ctypes.c_char_p, n]), ("birak", None, [v]), ("boy", ctypes.c_uint32, [v]),
                         ("kodla", n, [v, v, v, n, v, v, ctypes.c_uint32]), ("coz", n, [v, v, n, v, n])):
        f = getattr(c, "ekintok_" + ad)
        f.restype, f.argtypes = tur, arg
    _c = c
    return c


def dosya(ad):
    """'64k' -> yerel dosya yolu (gerekirse indirir); yol verilirse olduğu gibi döner"""
    boy, _, uc = ad.partition("_")
    if boy not in BOYLAR:
        return ad
    ad = f"ekin2_{boy}" + {"akraba": "_akraba.npz", "kok": "_kok.npz"}.get(uc, ".ekt")
    k = os.environ.get("EKINTOK_ONBELLEK") or os.path.join(os.path.expanduser("~"), ".cache", "ekintok")
    y = os.path.join(k, ad)
    if not os.path.exists(y):
        os.makedirs(k, exist_ok=True)
        g = f"{y}.{os.getpid()}.yarim"
        urllib.request.urlretrieve((SURUM_KOK if uc == "kok" else SURUM) + ad, g)
        os.replace(g, y)
    return y


class Tokenizer:
    def __init__(s, ad):
        s._c, s.yol = _kitaplik(), dosya(os.fspath(ad))
        y = s.yol.encode()
        s._t = s._c.ekintok_yukle(y, len(y))
        if not s._t:
            raise ValueError(f"tokenizer okunamadı: {s.yol}")
        s.boy = s._c.ekintok_boy(s._t)
        # büyük harf işaretleri: sonraki kelimenin ilk harfi büyük (⇧) / bütün harfleri büyük (⇪); kendi başlarına bayt üretmezler
        s.isaret = {i: a for i, a in ((256, "⇧"), (257, "⇪")) if i < s.boy and s.coz_bayt([i]) == b""}

    def __del__(s):
        if getattr(s, "_t", None):
            s._c.ekintok_birak(s._t)
            s._t = None

    def __len__(s):
        return s.boy

    def __reduce__(s):                                                 # çok süreçli veri yükleyiciler için
        return Tokenizer, (s.yol,)

    def toplu(s, metinler, cok=True):
        """-> her metin için uint32 dizisi; cok: bütün çekirdekler"""
        B = [m if isinstance(m, bytes) else m.encode() for m in metinler]
        sinir = np.cumsum([0] + [len(b) for b in B]).astype(np.uint64)
        ham, boy = b"".join(B), np.zeros(len(B), np.uint64)
        y = np.empty(len(ham), np.uint32)
        n = s._c.ekintok_kodla(s._t, ham, sinir.ctypes.data, len(B), y.ctypes.data, boy.ctypes.data, int(cok))
        if n == ctypes.c_size_t(-1).value:
            raise ValueError("metin geçerli UTF-8 değil")
        return np.split(y[:n].copy(), np.cumsum(boy).astype(np.int64)[:-1]) if B else []

    def kodla(s, metin):
        return s.toplu([metin], cok=False)[0]

    def coz_bayt(s, ids):
        ids = np.ascontiguousarray(ids, np.uint32)
        yer = len(ids) * 16 + 16
        while True:
            y = ctypes.create_string_buffer(yer)
            n = s._c.ekintok_coz(s._t, ids.ctypes.data, len(ids), y, yer)
            if n == ctypes.c_size_t(-1).value:
                raise ValueError("sözlükte olmayan parça numarası")
            if n <= yer:
                return y.raw[:n]
            yer = n

    def coz(s, ids):
        return s.coz_bayt(ids).decode("utf-8", "replace")

    def parcala(s, metin):
        """gösterim için: işaretten sonraki parçalar küçük harfle görünür"""
        return [s.isaret.get(int(i)) or s.coz([i]) for i in s.kodla(metin)]


from .kok import KokTokenizer  # noqa: E402,F401
