"""Rust tokenizer'ın Python arayüzü (bağımlılık: yalnız numpy).

    t = Tokenizer("ekin64k.ekt");  ids = t.kodla("Kitaplarımızı getirdiler.");  t.coz(ids)
"""
import ctypes
import os
import sys
import numpy as np

_AD = {"win32": "ekintok.dll", "darwin": "libekintok.dylib"}.get(sys.platform, "libekintok.so")
_BURASI = os.path.dirname(os.path.abspath(__file__))


def _kitaplik():
    for k in (os.environ.get("EKINTOK", ""), _BURASI, os.path.join(_BURASI, "rust", "target", "release")):
        if k and os.path.exists(os.path.join(k, _AD)):
            break
    else:
        raise FileNotFoundError(f"{_AD} yok; önce rust klasöründe: cargo build --release")
    c, v, n = ctypes.CDLL(os.path.join(k, _AD)), ctypes.c_void_p, ctypes.c_size_t
    for ad, tur, arg in (("yukle", v, [ctypes.c_char_p, n]), ("birak", None, [v]), ("boy", ctypes.c_uint32, [v]),
                         ("kodla", n, [v, v, v, n, v, v, ctypes.c_uint32]), ("coz", n, [v, v, n, v, n])):
        f = getattr(c, "ekintok_" + ad)
        f.restype, f.argtypes = tur, arg
    return c


class Tokenizer:
    def __init__(s, yol):
        s._c, y = _kitaplik(), os.fspath(yol).encode()
        s._t = s._c.ekintok_yukle(y, len(y))
        if not s._t:
            raise ValueError(f"tokenizer okunamadı: {yol}")
        s.boy = s._c.ekintok_boy(s._t)

    def __del__(s):
        if getattr(s, "_t", None):
            s._c.ekintok_birak(s._t)
            s._t = None

    def __len__(s):
        return s.boy

    def toplu(s, metinler, cok=True):
        """-> her metin için uint32 dizisi; bütün çekirdeklerle"""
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
        return [s.coz([i]) for i in s.kodla(metin)]
