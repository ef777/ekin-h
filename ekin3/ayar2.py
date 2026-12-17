"""Büyük boyun payı ve cümle sonu eşiği, yalnız dev üzerinde.   python -m ekin3.ayar2 ekin3/ekin3_o.pt"""
import sys
import torch
from .coz import Ekin3
from .kokler import Kokler
from .olc import DOSYA, altin, puanla, yaz
from .veri import BURASI
torch.xpu.set_per_process_memory_fraction(.6)
V = {(d, k): altin(d, k, 500) for d in DOSYA["dev"] for k in ("temiz", "hata1")}
e = Ekin3.yukle(sys.argv[1], "xpu", Kokler(BURASI))
for es in (.1, .2, .3, .4, .5, .6):
    e.esik = es
    print("eşik", es, " ".join(f"{d} {puanla(V[d, 'temiz'][1], e.conllu(V[d, 'temiz'][0], uslup=d.split('-')[0]))['Sentences']:.2f}" for d in DOSYA["dev"]), flush=True)
e.esik = .5
for yol in ("ogretmen/ogretmen.pt", "ogretmen/buyuk.pt"):
    from .buyuk import Buyuk
    e.buyuk = Buyuk(yol, e.ag, "xpu")
    for e.pay in (.5, .7, .85, 1.0):
        for (d, k), (m, g) in V.items():
            yaz(f"{yol[9:15]} {e.pay} {d} {k}", puanla(g, e.conllu(m, uslup=d.split("-")[0])))
