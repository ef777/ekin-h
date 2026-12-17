"""Kök ve kelime listesinin ayarı, yalnız dev üzerinde.   python -m ekin3.ayar ekin3/ekin3.pt"""
import sys
import torch
from .coz import Ekin3
from .kokler import Kokler
from .olc import DOSYA, altin, puanla
from .veri import BURASI
torch.xpu.set_per_process_memory_fraction(.6)
e = Ekin3.yukle(sys.argv[1], "xpu")
V = {(d, k): altin(d, k, 500) for d in DOSYA["dev"] for k in ("temiz", "ascii", "hata1")}
B = {d: e.bol(V[d, "temiz"][0]) for d in DOSYA["dev"]}
for ag, ka in ((None, 0), (.3, 4), (.3, 6), (.5, 6), (.5, 9), (.8, 6), (.8, 9), (1.2, 9)):
    e.kokler = None if ag is None else Kokler(BURASI, agirlik=ag, kayip=ka)
    print(ag, ka, " | ".join(f"{k} " + " ".join(f"{puanla(V[d, k][1], e.conllu(V[d, k][0], uslup=d.split('-')[0]))['Lemmas']:.2f}" for d in DOSYA["dev"]) for k in ("temiz", "ascii", "hata1")), flush=True)
