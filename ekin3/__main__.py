"""python -m ekin3 "Kitabını evlerinden getirdiler."      kök, ekler, sözlük hâli, tür, öge
python -m ekin3 --conllu metin.txt > cikti.conllu        Stanza ve UDPipe ile aynı biçim
python -m ekin3 --duzelt "kitapliktaki kitablari okuyormussun"
python -m ekin3 --bol "..."                              yalnız kök|ek|ek"""
import argparse
import os
import sys
from .coz import Ekin3
from .kokler import Kokler
B = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser(prog="ekin3", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("metin", nargs="*", help="metin ya da dosya adı; boşsa standart girdi")
p.add_argument("--model", default=next((y for y in ("ekin3.safetensors", os.path.join(B, "ekin3.safetensors"), os.path.join(B, "ekin3.pt")) if os.path.exists(y)), "ekin3.safetensors"))
p.add_argument("--cihaz", default="cpu")
p.add_argument("--uslup", default="boun", help="hangi derlemin kurallarıyla: boun, kenet, imst ...")
p.add_argument("--hizli", action="store_true", help="metni bir kez okur; CPU'da yaklaşık 1,5 kat hızlı")
p.add_argument("--buyuk", action="store_true", help="büyük boy (ekin3_buyuk.pt modelin yanında olmalı): cümle ögelerinde daha doğru")
g = p.add_mutually_exclusive_group()
for k in ("conllu", "duzelt", "bol"):
    g.add_argument("--" + k, action="store_true")
a = p.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
m = " ".join(a.metin)
m = open(m, encoding="utf-8").read() if m and os.path.isfile(m) else m or sys.stdin.read()


def yani(*A):
    return next((y for k in (os.path.dirname(a.model), B) for ad in A if os.path.exists(y := os.path.join(k, ad))), None)


by = yani("ekin3_buyuk.pt", "buyuk.pt") if a.buyuk else None
if a.buyuk and not by:
    sys.exit("ekin3_buyuk.pt bulunamadı")
e = Ekin3.yukle(a.model, a.cihaz, Kokler(B), a.uslup, yani("ekin3_ozel.pt", "ozel.pt"), by)
if a.conllu:
    sys.stdout.write(e.conllu(m, hizli=a.hizli))
elif a.duzelt:
    print(e.duzelt(m, hizli=a.hizli))
elif a.bol:
    print("\n".join(" ".join("|".join(k.parcalar) for k in c) for c in e(m, hizli=a.hizli)))
else:
    for c in e(m, hizli=a.hizli):
        for i, k in enumerate(c, 1):
            bas = c[k.bas_no - 1].form if k.bas_no else "(kök)"
            print(f"{i:3d} {k.form:18s} {'|'.join(k.parcalar):22s} {k.lemma:14s} {k.tur:6s} {k.bag:12s} <- {bas:14s} {k.etiket}" + (f"  [{k.ad}]" if k.ad != "O" else ""))
        print()
