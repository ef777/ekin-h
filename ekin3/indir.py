"""Model dosyalarını ilk kullanımda GitHub sürümünden indirir.  Önbellek: ~/.cache/ekin3 (EKIN3_ONBELLEK ile değişir)."""
import os
import sys
import urllib.request

SURUM = os.environ.get("EKIN3_SURUM", "https://github.com/ef777/ekin-h/releases/download/v0.5")
ONBELLEK = os.environ.get("EKIN3_ONBELLEK", os.path.join(os.path.expanduser("~"), ".cache", "ekin3"))


def indir(ad, sessiz=False):
    """ad: sürümdeki dosya adı -> yerel yol. Dosya zaten varsa indirilmez; yarım kalan indirme sürdürülmez, baştan alınır."""
    os.makedirs(ONBELLEK, exist_ok=True)
    yol = os.path.join(ONBELLEK, ad)
    if os.path.exists(yol):
        return yol
    url = f"{SURUM}/{ad}"
    if not sessiz:
        print(f"ekin3: {ad} indiriliyor ({url})", file=sys.stderr, flush=True)
    gecici = yol + ".indiriliyor"
    with urllib.request.urlopen(url) as r, open(gecici, "wb") as f:
        toplam, n = int(r.headers.get("Content-Length") or 0), 0
        while b := r.read(1 << 20):
            f.write(b)
            n += len(b)
            if toplam and not sessiz:
                print(f"\r  {n / 1e6:.0f} / {toplam / 1e6:.0f} MB", end="", file=sys.stderr, flush=True)
    if not sessiz:
        print(file=sys.stderr)
    os.replace(gecici, yol)
    return yol


def cihaz_sec(istek="oto"):
    """oto: cuda > xpu > mps > cpu"""
    if istek != "oto":
        return istek
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        return "xpu"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
