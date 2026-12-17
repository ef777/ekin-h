"""Stanza ve UDPipe 2, düz metinden CoNLL-U.   python -m ekin3.rakip stanza|stanza-bert|udpipe [kip...]  -> rakip/<araç>_<model>_<dosya>_<kip>.conllu + puanlar"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from .olc import DOSYA, altin, puanla, yaz
from .veri import ANA, BURASI

ARAC, SURUM, HEDEF = sys.argv[1], "2.17-251125", os.path.join(BURASI, "rakip")


def udpipe(metin, model):
    Y, P, b = [], [], 0
    for p in metin.split("\n\n") + [None]:
        if P and (p is None or b + len(p) > 60000):
            d = urllib.parse.urlencode({"model": f"turkish-{model}-ud-{SURUM}", "tokenizer": "", "tagger": "", "parser": "", "data": "\n\n".join(P)}).encode()
            for _ in range(6):
                try:
                    Y.append(json.load(urllib.request.urlopen(urllib.request.Request("https://lindat.mff.cuni.cz/services/udpipe/api/process", d), timeout=300))["result"])
                    break
                except Exception as h:
                    print("yeniden:", h, flush=True)
                    time.sleep(10)
            else:
                sys.exit("UDPipe servisi cevap vermiyor")
            P, b = [], 0
            time.sleep(1)
        if p is not None:
            P.append(p)
            b += len(p)
    return "".join(Y)


BORU, BERT = {}, ARAC == "stanza-bert"


def stanza(metin, model):
    sys.path.insert(0, os.path.join(ANA, "ekin2", "stanza_lib"))
    import stanza as st
    if model not in BORU:
        P = {"tokenize": model + "_nocharlm", "pos": model + ("_nocharlm" if model == "boun" else "_charlm"), "lemma": model + "_nocharlm", "depparse": model + ("_nocharlm" if model == "boun" else "_charlm")}
        if BERT:
            P["pos"] = P["depparse"] = model + "_turkish-bert"
        if model != "kenet":
            P["mwt"] = model
        BORU[model] = st.Pipeline("tr", dir=os.path.join(ANA, "ekin2", "stanza_model"), package=None, processors=P, use_gpu=False, verbose=False)
    return "{:C}\n\n".format(BORU[model](metin))


if __name__ == "__main__":
    os.makedirs(HEDEF, exist_ok=True)
    for kip in sys.argv[2:] or ("temiz", "ascii", "hata1"):
        for d in DOSYA["test"] + DOSYA["dis"]:
            metin, g = altin(d, kip)
            for model in [d.split("-")[0]] if d in DOSYA["test"] else ["boun", "imst", "kenet"]:
                y = os.path.join(HEDEF, f"{ARAC}_{model}_{d}_{kip}.conllu")
                if not os.path.exists(y):
                    c = (udpipe if ARAC == "udpipe" else stanza)(metin, model)
                    open(y, "w", encoding="utf-8", newline="\n").write(c)
                yaz(f"{ARAC} {model} {d} {kip}", puanla(g, open(y, encoding="utf-8").read()))
