import os, sys, importlib, collections
from veri3 import yukle3
from ortak3 import olc3
C0 = yukle3()["dev"]
for s in os.environ["SURUMLER"].split():
    for mod in ("boun", "imst", "kenet"):
        os.environ["SURUM"] = s; sys.argv = ["x", "udpipe", mod]; sys.modules.pop("rakip3", None)
        import rakip3
        C = [c for c in C0 if c.derlem == mod][:300]
        try: Y = rakip3.udpipe([c.metin for c in C])
        except Exception as h: print(s, mod, "yok", repr(h)[:80]); continue
        R = [[(0, {(a, z): S for a, z, S in y}.get((t.bas, t.bas + len(t.metin)), [rakip3.Soz("", "", "", "_")])) for t in c.belirtecler] for c, y in zip(C, Y)]
        o = olc3(C, R); print(s, mod, {k: round(o[k], 1) for k in ("lemma", "ekli_lemma", "tur", "etiket", "birlesik_F1")}, flush=True)
