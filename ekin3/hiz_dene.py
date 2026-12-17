"""CPU hızı, aynı metin (BOUN dev, 300 cümle).   python -m ekin3.hiz_dene"""
import os, sys, time
import torch
from .coz import Ekin3
from .kokler import Kokler
from .olc import altin
from .veri import ANA, BURASI
m, g = altin("boun-dev", "temiz", 300)
n = sum(x.split("\t")[0].isdigit() for x in g.split("\n"))
def olc(ad, f):
    f(m[:2000]); t = time.time(); f(m); t = time.time() - t
    print(f"{ad:14s} {n / t:7.0f} sözcük/sn  {len(m.encode()) / t / 1000:6.1f} KB/sn", flush=True)
y = os.path.join(BURASI, "ekin3.pt")
olc("EKİN-3", Ekin3.yukle(y, "cpu", Kokler(BURASI)).conllu)
olc("EKİN-3 büyük", Ekin3.yukle(y, "cpu", Kokler(BURASI), buyuk=os.path.join(BURASI, "buyuk.pt")).conllu)
for a in ("stanza", "stanza-bert"):
    sys.argv[1:] = [a]
    sys.modules.pop("ekin3.rakip", None)
    from importlib import import_module
    r = import_module("ekin3.rakip")
    olc(a, lambda x: r.stanza(x, "boun"))
