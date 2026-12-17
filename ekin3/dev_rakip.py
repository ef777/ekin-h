"""Rakiplerin geliştirme metnindeki çıktıları.   python -m ekin3.dev_rakip stanza|stanza-bert|udpipe  -> devc/<araç>_<dosya>.conllu"""
import os
from . import rakip                                                   # ARAC'ı komut satırından okur
from .olc import DOSYA, altin, puanla, yaz
from .veri import BURASI
for d in DOSYA["dev"]:
    m, g = altin(d, "temiz", 500)
    y = os.path.join(BURASI, "devc", f"{rakip.ARAC}_{d}.conllu")
    if not os.path.exists(y):
        c = (rakip.udpipe if rakip.ARAC == "udpipe" else rakip.stanza)(m, d.split("-")[0])
        open(y, "w", encoding="utf-8", newline="\n").write(c)
    yaz(f"{rakip.ARAC} {d}", puanla(g, open(y, encoding="utf-8").read()))
