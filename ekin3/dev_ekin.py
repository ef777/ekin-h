"""Geliştirme metninde resmî ölçü, rakiplerle aynı cümleler.   python -m ekin3.dev_ekin ekin3/ekin3.pt [ogretmen/buyuk.pt]"""
import sys
import torch
from .coz import Ekin3
from .kokler import Kokler
from .olc import DOSYA, altin, puanla, yaz
from .veri import BURASI
torch.xpu.set_per_process_memory_fraction(.6)
e = Ekin3.yukle(sys.argv[1], "xpu", Kokler(BURASI), buyuk=sys.argv[2] if len(sys.argv) > 2 else None)
V = {(d, k): altin(d, k, 500) for d in DOSYA["dev"] for k in ("temiz", "ascii", "hata1")}
for e.esik in (.2, .3, .4, .5):
    print("eşik", e.esik, " ".join(f"{d} {puanla(V[d, 'temiz'][1], e.conllu(V[d, 'temiz'][0], uslup=d.split('-')[0]))['Sentences']:.2f}" for d in DOSYA["dev"]), flush=True)
for e.pay in (.5, .6, .7) if e.buyuk else (0,):
    for (d, k), (m, g) in V.items():
        yaz(f"{e.pay} {k} {d}", puanla(g, e.conllu(m, uslup=d.split("-")[0])))
